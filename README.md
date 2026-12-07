# BhashaSetu

An AI translator for **English and 12 Indian languages** that works with text, voice and photos, and runs entirely on your own computer.

**Languages:** English, Hindi, Telugu, Tamil, Kannada, Malayalam, Marathi, Bengali, Gujarati, Punjabi, Odia, Assamese, Urdu

## Features

| Mode | What it does |
|---|---|
| Text | Translates as you type, with alternative phrasings and a "Check meaning" back-translation |
| Voice | Speak a sentence, see the transcript and translation, and hear it in a clear female or male voice |
| Photo | Reads signboards and menus, and writes the translation over the original text on the photo |

## How it works

```
Text:   input → language detection → IndicTrans2 → translation
Voice:  microphone → Whisper (fine-tuned) → IndicTrans2 → Indic Parler-TTS → speaker
Photo:  image → EasyOCR → IndicTrans2 → text removed and replaced on the image
```

| Component | Model |
|---|---|
| Translation | IndicTrans2 (AI4Bharat), English → Telugu fine-tuned by us with LoRA |
| Speech recognition | Whisper, fine-tuned per Indian language |
| Speech output | Indic Parler-TTS (AI4Bharat), with MMS-TTS as fallback |
| Photo text reading | EasyOCR |

## Setup

Requirements: macOS, Python 3.11, and a free Hugging Face account.

1. On Hugging Face, accept the terms for these models:
   `ai4bharat/indictrans2-en-indic-dist-200M`, `ai4bharat/indictrans2-indic-en-dist-200M`,
   `ai4bharat/indictrans2-indic-indic-dist-320M`, `ai4bharat/indic-parler-tts`
2. Install:
   ```bash
   cd backend
   python3.11 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   hf auth login
   ```
3. Check that everything is ready:
   ```bash
   python doctor.py
   ```

## Run

```bash
./start.sh
```
Opens http://127.0.0.1:8000 in your browser. The first start downloads the models, which takes a few minutes.

For higher accuracy (slower, larger models): `QUALITY=best ./start.sh`

### Share a live demo

Anyone can use the app from a public link while it runs on your computer:
```bash
PUBLIC_DEMO=1 ./start.sh                              # terminal 1 ("My voice" switched off for visitors)
cloudflared tunnel --url http://127.0.0.1:8000        # terminal 2 (install: brew install cloudflared)
```
Share the `https://….trycloudflare.com` link it prints. The link works while both terminals are open.

## Results

**Compared with Google Translate** (English → each language, December 2026):

| Result | Languages |
|---|---|
| Google level | Telugu, Hindi, Tamil, Kannada, Malayalam, Gujarati, Punjabi, Assamese, Urdu |
| Close to Google (81–86%) | Bengali, Marathi, Odia |

Telugu and Hindi, scored against human reference translations: 96–109% of Google's quality.

**Our fine-tuning** (English → Telugu, everyday conversation): IndicTrans2 was trained with LoRA
(1.6% of its weights) on IN22-Conv conversational data, split by conversation so test sentences are never seen in training.

| Model | chrF++ | BLEU |
|---|---|---|
| Original IndicTrans2 | 45.36 | 13.74 |
| Fine-tuned | **46.88** | **16.22** |

**Photo reading** (character error rate on phone photos): Telugu 8.7% → 1.9%, Hindi 8.0% → 3.3% after the accuracy improvements.

To reproduce:
```bash
cd backend && source .venv/bin/activate
python eval/compare_all_languages.py     # vs Google, all 12 languages
python eval/compare_with_google.py       # vs Google, with reference translations
python eval/evaluate_photos.py           # photo reading accuracy
```

To repeat the fine-tuning (accept the terms of `ai4bharat/IN22-Conv` on Hugging Face first):
```bash
python finetune/finetune_telugu.py prepare    # download and split the data
python finetune/finetune_telugu.py train      # LoRA training, about 5 minutes on a MacBook
python finetune/finetune_telugu.py evaluate   # original vs fine-tuned on the test set
```

## Project structure

```
backend/
  app/
    main.py          API server (FastAPI)
    translators/     IndicTrans2 translation
    speech/          speech recognition and speech output
    vision/          photo text reading
    static/          website
  eval/              accuracy tests and Google comparison
  finetune/          LoRA fine-tuning script, trained adapter and results
  tests/             automated tests
  doctor.py          setup health check
start.sh             starts the app
```

## Limitations

- Voice input does not support Odia.
- Photo mode does not support Malayalam, Gujarati, Punjabi or Odia.
- Hindi/Marathi and Bengali/Assamese share a script, so select the language manually for best results.
- Needs a computer with about 8 GB of free memory; free web hosts (Vercel, Netlify, free Hugging Face Spaces) cannot run the models.

## Credits

IndicTrans2, Indic Parler-TTS and the IN22-Conv dataset (AI4Bharat) · Whisper (OpenAI) with fine-tunes by vasista22 · MMS-TTS (Meta) · OpenVoice V2 (MyShell) · EasyOCR (JaidedAI)
