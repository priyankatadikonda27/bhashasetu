"""Fine-tune IndicTrans2 (English -> Telugu) on everyday conversation with LoRA.

Theory in one paragraph
    IndicTrans2 is trained mostly on written text (news, Wikipedia, government sites), so its
    Telugu can sound formal. We adapt it to conversational Telugu using IN22-Conv: 1,503
    human-translated sentences from real-life dialogues (AI4Bharat). LoRA freezes all 200M
    original weights and learns small low-rank updates (W + B·A, rank 16) inside the attention
    layers: ~1% of the parameters, so it trains in minutes on a laptop, can't "forget" the
    other 11 languages, and saves as a ~5 MB adapter file. We split by conversation (no
    dialogue appears in both train and test), pick the best epoch on the dev set, and report
    chrF++ / BLEU on the unseen test set for the original vs. the fine-tuned model.

Usage (from backend/, venv active):
    python finetune/finetune_telugu.py prepare     # download + split the data      (~1 min)
    python finetune/finetune_telugu.py train       # LoRA training, best epoch kept (~10-20 min)
    python finetune/finetune_telugu.py evaluate    # original vs fine-tuned on test (~3 min)
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA, ADAPTER = HERE / "data", HERE / "adapter-tel_Telu"
BASE = "ai4bharat/indictrans2-en-indic-dist-200M"
SRC, TGT = "eng_Latn", "tel_Telu"
SEED = 42


# ---------------------------------------------------------------- data
def prepare(_args):
    import pandas as pd
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download("ai4bharat/IN22-Conv", "data/train-00000-of-00001.parquet", repo_type="dataset")
    except Exception as e:
        sys.exit(f"Couldn't download IN22-Conv ({type(e).__name__}).\n"
                 "Accept the terms at https://huggingface.co/datasets/ai4bharat/IN22-Conv and run again.")
    df = pd.read_parquet(path)
    src_col = next((c for c in df.columns if SRC in c), None)
    tgt_col = next((c for c in df.columns if TGT in c), None)
    if not (src_col and tgt_col):
        sys.exit(f"Unexpected columns: {list(df.columns)[:20]} - the dataset format may have changed.")

    df = df.rename(columns={src_col: "en", tgt_col: "te"})
    df = df[(df.en.str.strip() != "") & (df.te.str.strip() != "")].drop_duplicates("en")
    group = "doc_id" if "doc_id" in df.columns else None
    docs = sorted(df[group].unique()) if group else list(range(len(df)))
    random.Random(SEED).shuffle(docs)
    n = len(docs)
    split_of = {d: ("test" if i < 0.15 * n else "dev" if i < 0.30 * n else "train") for i, d in enumerate(docs)}
    df["split"] = [split_of[d] for d in (df[group] if group else range(len(df)))]

    DATA.mkdir(exist_ok=True)
    keep = ["en", "te"] + [c for c in ("doc_id", "domain", "topic") if c in df.columns]
    for s in ("train", "dev", "test"):
        df[df.split == s][keep].to_csv(DATA / f"{s}.csv", index=False)
    counts = df.split.value_counts().to_dict()
    print(f"Saved to {DATA}: train {counts.get('train', 0)}, dev {counts.get('dev', 0)}, "
          f"test {counts.get('test', 0)} sentences ({n} {'conversations' if group else 'rows'}, split by conversation)")


def load_split(name):
    import pandas as pd
    f = DATA / f"{name}.csv"
    if not f.exists():
        sys.exit("Run 'python finetune/finetune_telugu.py prepare' first.")
    df = pd.read_csv(f)
    return df.en.tolist(), df.te.tolist()


# ---------------------------------------------------------------- model helpers
def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def load_base():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE, trust_remote_code=True, attn_implementation="eager")
    return tok, model


def processor(inference):
    try:
        from IndicTransToolkit.processor import IndicProcessor
    except ImportError:
        from IndicTransToolkit import IndicProcessor
    return IndicProcessor(inference=inference)


def translate(model, tok, texts, beams=1, batch_size=16):
    """Same pipeline as the app: preprocess -> generate -> postprocess."""
    import torch
    ip, outs = processor(True), []
    model.eval()
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        batch = ip.preprocess_batch(chunk, src_lang=SRC, tgt_lang=TGT)
        enc = tok(batch, truncation=True, padding="longest", max_length=256, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            kw = dict(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                      num_beams=beams, max_length=256, min_length=0)
            try:
                gen = model.generate(**kw, use_cache=True)
            except Exception:
                gen = model.generate(**kw, use_cache=False)
        dec = tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        outs += ip.postprocess_batch(dec, lang=TGT)
    return outs


def scores(hyps, refs):
    from sacrebleu.metrics import BLEU, CHRF
    return {"chrF++": round(CHRF(word_order=2).corpus_score(hyps, [refs]).score, 2),
            "BLEU": round(BLEU().corpus_score(hyps, [refs]).score, 2)}


def encode(tok, ip, en, te):
    import torch
    src = ip.preprocess_batch(en, src_lang=SRC, tgt_lang=TGT, is_target=False)
    tgt = ip.preprocess_batch(te, src_lang=TGT, tgt_lang=SRC, is_target=True)
    enc = tok(src, truncation=True, padding="longest", max_length=256, return_tensors="pt")
    with tok.as_target_tokenizer():
        lab = tok(tgt, truncation=True, padding="longest", max_length=256, return_tensors="pt").input_ids
    lab = torch.where(lab == tok.pad_token_id, torch.full_like(lab, -100), lab)
    return enc.input_ids, enc.attention_mask, lab


# ---------------------------------------------------------------- training
def train(args):
    import torch
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(SEED); random.seed(SEED)
    tr_en, tr_te = load_split("train")
    dv_en, dv_te = load_split("dev")
    tok, model = load_base()
    model.set_label_smoothing(0.1)
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.1, bias="none", task_type="SEQ_2_SEQ_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"]))
    model.print_trainable_parameters()
    model.to(device())

    ip = processor(False)
    pairs = list(zip(tr_en, tr_te))
    steps_per_epoch = math.ceil(len(pairs) / args.batch_size)
    total = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    warm = max(1, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / (total - warm))))

    with model.disable_adapter():
        base_dev = scores(translate(model, tok, dv_en), dv_te)
    print(f"Before training - dev chrF++ {base_dev['chrF++']}  BLEU {base_dev['BLEU']}")
    best, bad, history = base_dev["chrF++"], 0, [{"epoch": 0, **base_dev}]

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(pairs)
        t0, run = time.time(), 0.0
        for i in range(0, len(pairs), args.batch_size):
            en, te = zip(*pairs[i:i + args.batch_size])
            ids, mask, lab = (x.to(model.device) for x in encode(tok, ip, list(en), list(te)))
            loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            run += loss.item()
        dev = scores(translate(model, tok, dv_en), dv_te)
        history.append({"epoch": epoch, "loss": round(run / steps_per_epoch, 4), **dev})
        mark = ""
        if dev["chrF++"] > best + 0.05:
            best, bad, mark = dev["chrF++"], 0, "  <- best, saved"
            model.save_pretrained(ADAPTER)
        else:
            bad += 1
        print(f"Epoch {epoch}/{args.epochs}  loss {run / steps_per_epoch:.3f}  dev chrF++ {dev['chrF++']}  "
              f"BLEU {dev['BLEU']}  ({time.time() - t0:.0f}s){mark}")
        if bad >= args.patience:
            print(f"No improvement for {args.patience} epochs - stopping early.")
            break

    (HERE / "training_log.json").write_text(json.dumps(history, indent=1))
    if not ADAPTER.exists():
        print("The fine-tuned model never beat the original on the dev set, so nothing was saved.\n"
              "That is a valid result: report it. Try '--lr 1e-4' or '--rank 8' once.")
    else:
        print(f"\nAdapter saved to {ADAPTER}  (dev chrF++ {base_dev['chrF++']} -> {best})\n"
              "Next: python finetune/finetune_telugu.py evaluate")


# ---------------------------------------------------------------- evaluation
def evaluate(args):
    import pandas as pd
    from peft import PeftModel

    if not ADAPTER.exists():
        sys.exit("No adapter yet - run 'train' first.")
    en, te = load_split("test")
    tok, base = load_base()
    model = PeftModel.from_pretrained(base, str(ADAPTER)).to(device())
    with model.disable_adapter():
        before = translate(model, tok, en, beams=args.beams)
    after = translate(model, tok, en, beams=args.beams)
    s0, s1 = scores(before, te), scores(after, te)

    out = pd.DataFrame({"english": en, "reference": te, "original": before, "fine_tuned": after})
    out.to_csv(HERE / "test_outputs.csv", index=False)
    changed = out[out.original != out.fine_tuned]

    lines = [
        "# Fine-tuning result: English -> Telugu (everyday conversation)", "",
        f"Base model: `{BASE}` + LoRA (rank {json.loads((ADAPTER / 'adapter_config.json').read_text())['r']})  ",
        f"Data: IN22-Conv, split by conversation - test set of {len(en)} unseen sentences, beam size {args.beams}", "",
        "| Model | chrF++ | BLEU |", "|---|---|---|",
        f"| Original IndicTrans2 | {s0['chrF++']} | {s0['BLEU']} |",
        f"| Fine-tuned (ours) | {s1['chrF++']} | {s1['BLEU']} |",
        f"| Change | {s1['chrF++'] - s0['chrF++']:+.2f} | {s1['BLEU'] - s0['BLEU']:+.2f} |", "",
        f"{len(changed)} of {len(en)} test translations changed. Examples:", "",
    ]
    for _, r in changed.head(8).iterrows():
        lines += [f"- **EN:** {r.english}", f"  - Reference: {r.reference}",
                  f"  - Original: {r.original}", f"  - Fine-tuned: {r.fine_tuned}", ""]
    (HERE / "results.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\n{'Model':<22}{'chrF++':>8}{'BLEU':>8}")
    print(f"{'Original':<22}{s0['chrF++']:>8}{s0['BLEU']:>8}")
    print(f"{'Fine-tuned':<22}{s1['chrF++']:>8}{s1['BLEU']:>8}")
    print(f"{'Change':<22}{s1['chrF++'] - s0['chrF++']:>+8.2f}{s1['BLEU'] - s0['BLEU']:>+8.2f}")
    print(f"\nFull report: {HERE / 'results.md'}\nEvery sentence: {HERE / 'test_outputs.csv'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["prepare", "train", "evaluate"])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--beams", type=int, default=3)
    a = p.parse_args()
    {"prepare": prepare, "train": train, "evaluate": evaluate}[a.step](a)
