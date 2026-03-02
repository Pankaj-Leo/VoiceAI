# SpeakSafe

**AI-Powered Voice Authentication with Deepfake Detection & Noise Reduction**

SpeakSafe is a secure, modular voice authentication system that combines deepfake detection, speech denoising, and speaker verification into a single pipeline. Built for real-world deployment with short utterances (7–10 seconds).

---

![](VoiceAI.png)

----

## Features

| Module | Technology | Performance |
|--------|------------|-------------|
| **Deepfake Detection** | Random Forest (librosa features) | 97.4% accuracy, 0.98 precision |
| **Noise Reduction** | Wave-U-Net | SDR 9.51 dB, ΔSNR 4.41 dB |
| **Speaker Verification** | ResNet-50 + cosine similarity | 256-dim embeddings |

- **Non-intrusive** — Voice-based, accessible for users with visual impairment
- **Spoof-resistant** — Filters AI-generated / synthetic voices before verification
- **Noise-robust** — Wave-U-Net denoising improves clarity in real environments
- **Short-utterance friendly** — Optimized for 7–10 second samples

---

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│  Raw Audio      │────▶│ Deepfake         │────▶│ Noise Reduction     │
│  (7–10 sec)     │     │ Detection (RF)   │     │ (Wave-U-Net)        │
└─────────────────┘     └──────────────────┘     └──────────┬──────────┘
                                     │                       │
                                     ▼                       ▼
                            ┌────────────────────────────────────────┐
                            │  ResNet-50 Embedding + Cosine Similarity │
                            └────────────────────────────────────────┘
```

---


### Models

Place trained models in `speaksafe-backend-files/models/`:

- `best_random_forest_model.joblib` — Deepfake classifier
- `wavenet_model_5.keras` — Denoising model
- ResNet-50 embedding model (built at runtime)

---

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/register` | POST | Enroll user: upload audio + `user_id` |
| `/verify` | POST | Verify user: upload audio + `user_id` → similarity score |


---

## Tech Stack

- **Backend:** FastAPI, TensorFlow/Keras, scikit-learn, XGBoost, librosa
- **Frontend:** Next.js 15, React 19, Tailwind CSS, Radix UI
- **Storage:** SQLite (embeddings, attempts)

---

**Pankaj Somkuwar** - AI Engineer / AI Product Manager / AI Solutions Architect

- LinkedIn: [Pankaj Somkuwar](https://www.linkedin.com/in/pankaj-somkuwar/)
- GitHub: [@Pankaj-Leo](https://github.com/Pankaj-Leo)
- Website: [Pankaj Somkuwar](https://www.pankajsomkuwarai.com)
- Email: [pankaj.som1610@gmail.com](mailto:pankaj.som1610@gmail.com)


