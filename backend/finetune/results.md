# Fine-tuning result: English -> Telugu (everyday conversation)

Base model: `ai4bharat/indictrans2-en-indic-dist-200M` + LoRA (rank 16)  
Data: IN22-Conv, split by conversation - test set of 240 unseen sentences, beam size 3

| Model | chrF++ | BLEU |
|---|---|---|
| Original IndicTrans2 | 45.36 | 13.74 |
| Fine-tuned (ours) | 46.88 | 16.22 |
| Change | +1.52 | +2.48 |

222 of 240 test translations changed. Examples:

- **EN:** Hello, is this Samadhan helpline?
  - Reference: హలో, ఇది సమాధాన్ హెల్ప్ లైనేనా అండి?
  - Original: హలో, ఇదేనా సమాధాన్ హెల్ప్లైన్?
  - Fine-tuned: హలో, ఇదేనా సమాధిన్ హెల్ప్లైన్?

- **EN:** Yes, how can I help you?
  - Reference: అవునండి, నేను మీకు యే విధంగా సహాయపడగలను?
  - Original: అవును, నేను మీకు ఎలా సహాయం చేయగలను?
  - Fine-tuned: అవును, నేను నీకు ఎలా సహాయం చేయగలను?

- **EN:** I'm Harish, and I'm calling on behalf of Swami Vivekanand Educational Institute.
  - Reference: నా పేరు హరీషండీ, స్వామీ వివేకానంద ఎడ్యుకేషనల్ ఇంస్టిట్యూట్ తరపున మాట్లాడుతున్నాను.
  - Original: నేను హరీష్, నేను స్వామి వివేకానంద ఎడ్యుకేషనల్ ఇన్స్టిట్యూట్ తరపున కాల్ చేస్తున్నాను.
  - Fine-tuned: నేను హరీష్, స్వామి వివేకానంద ఎడ్యుకేషనల్ ఇన్స్టిట్యూట్ తరపున కాల్ చేస్తున్నాను.

- **EN:** So that I can inform our students about this programme.
  - Reference: అలా, మా విద్యార్థులకు ఈ ప్రోగ్రామ్ గురించి చెప్పగలుగుతాను.
  - Original: తద్వారా నేను ఈ కార్యక్రమం గురించి మా విద్యార్థులకు తెలియజేయగలను.
  - Fine-tuned: తద్వారా ఈ ప్రోగ్రామ్ గురించి మా విద్యార్థులకు తెలియజేయగలను.

- **EN:** Alright! The Scheme's principal goal is to provide financial help to underprivileged and deserving students from minority populations.
  - Reference: తప్పకుండా! ఈ స్కీమ్ యొక్క ముఖ్య ఉద్దేశం అల్పసంఖ్యాక వర్గాలలోని అర్హులైన నిరుపేద విద్యార్థులకు ఆర్థిక సహాయం అందించడమే .
  - Original: సరే! అల్పసంఖ్యాక జనాభాకు చెందిన నిరుపేదలు, అర్హులైన విద్యార్థులకు ఆర్థిక సహాయం అందించడమే ఈ పథకం ప్రధాన లక్ష్యం.
  - Fine-tuned: సరే! ఈ పథకం ప్రధాన లక్ష్యం మైనారిటీ జనాభాకు చెందిన నిరుపేదలు, అర్హులైన విద్యార్థులకు ఆర్థిక సహాయం అందించడం.

- **EN:** And with this scholarship, they will be able to pursue professional and technical education.
  - Reference: ఈ ఉపకార వేతనంతో, వారు వృత్తిపరమైన ఇంకా సాంకేతిక విద్యని అభ్యసించగలుగుతారు.
  - Original: మరియు ఈ స్కాలర్షిప్తో, వారు వృత్తిపరమైన మరియు సాంకేతిక విద్యను అభ్యసించగలుగుతారు.
  - Fine-tuned: ఇంకా ఈ స్కాలర్షిప్తో, వారు ప్రొఫెషనల్ ఇంకా టెక్నికల్ ఎడ్యుకేషన్ నేర్చుకోగలుగుతారు.

- **EN:** Yes, sir.
  - Reference: సరే, సార్.
  - Original: అవును సార్.
  - Fine-tuned: అవును సర్.

- **EN:** Is it correct that the scholarship is for studies in India, sir?
  - Reference: ఈ స్కాలర్షిప్ భారతదేశంలో చదువుకునేందుకే కదా సార్?
  - Original: స్కాలర్షిప్ భారతదేశంలో చదువుల కోసం అని చెప్పడం సరైనదేనా, సర్?
  - Fine-tuned: స్కాలర్షిప్ ఇండియాలో చదువులకోసం అందించడం నిజమేనా సర్?
