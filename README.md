# Deaf Connect AI — FastAPI Backend

Production FastAPI inference, sentence-building, and speech API for **Deaf Connect AI**, powering the [Deaf Connect AI Web App](https://deaf-connect-ai-website.vercel.app/).

- **Core Streamlit & Training Repo:** [Deaf-Connect](https://github.com/AhmedAI-Engineer/Deaf-Connect)
- **Live Web App:** [deaf-connect-ai-website.vercel.app](https://deaf-connect-ai-website.vercel.app/)

---

## Project Structure

```text
Deaf-Connect-AI-FastAPI/
├── main.py              # FastAPI backend & endpoints
├── labels.py            # 16 sign class labels
├── requirements.txt     # Python 3.10 dependencies (local, Docker, Render)
├── requirements_hf.txt  # Hugging Face Spaces dependencies
├── Dockerfile           # Container image (Python 3.10 + espeak + ffmpeg, port 7860)
├── render.yaml          # Render Web Service config (Python 3.10.0)
├── build.sh             # Linux build helper (installs espeak + requirements.txt)
├── model/
│   └── sign_model.h5    # Pre-trained Keras sign classification model
└── static/
    └── api-client.js    # Frontend JavaScript API client
```

---

## 1. Local Setup & Run

> **Python Version:** Python **3.10** is recommended to match `requirements.txt` (`tensorflow-cpu==2.12.0`, `numpy==1.23.5`) and `render.yaml`.

```bash
git clone https://github.com/AhmedAI-Engineer/Deaf-Connect-AI-FastAPI.git
cd Deaf-Connect-AI-FastAPI
pip install -r requirements.txt
uvicorn main:app --reload
```

Once running locally, open:
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`

---

## 2. Docker

The included `Dockerfile` uses `python:3.10-slim`, installs `espeak` / `ffmpeg` for TTS/audio support, installs `requirements.txt`, and serves FastAPI on port `7860`:

```bash
docker build -t deaf-connect-api .
docker run -p 7860:7860 deaf-connect-api
```

Visit `http://localhost:7860/health` or `http://localhost:7860/docs`.

---

## 3. Render Deployment

1. Go to [render.com](https://render.com) → **New +** → **Web Service** and connect this GitHub repository (or deploy directly via `render.yaml`).
2. Configure the service settings:
   - **Name:** `deaf-connect-api`
   - **Environment:** `Python 3` (`PYTHON_VERSION=3.10.0`)
   - **Build Command:** `pip install -r requirements.txt` *(or `bash build.sh` on Linux if `espeak` is required for server-side `pyttsx3` TTS)*
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
3. Wait for the build and startup to complete, then verify `https://<your-service>.onrender.com/health`.
4. Point your frontend `static/api-client.js` to your deployed backend URL:
   ```js
   const API_BASE_URL = "https://deaf-connect-api.onrender.com";
   ```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Server status, model load state, input dimension, and label count |
| `GET` | `/labels` | All 16 supported sign labels |
| `GET` | `/sentences` | All 10 curated sentence templates |
| `POST` | `/predict` | 126 (or 63) hand landmark floats → predicted sign label & probabilities |
| `POST` | `/build-sentence` | Word list → natural sentence |
| `POST` | `/speak` | Text → base64 WAV audio (returns HTTP `503` if OS TTS/espeak is unavailable so clients can fall back to browser speech) |
| `POST` | `/transcribe` | Base64 PCM WAV/AIFF/FLAC audio → transcribed text (returns HTTP `400` for invalid/unsupported audio) |

### Quick API Test

```bash
# Health check
curl http://127.0.0.1:8000/health

# Get labels
curl http://127.0.0.1:8000/labels

# Build sentence
curl -X POST http://127.0.0.1:8000/build-sentence \
  -H "Content-Type: application/json" \
  -d '{"words": ["accident", "now", "help"]}'
```

---

## Important Notes

- **Free Render Cold Starts:** Free-tier instances sleep after 15 minutes of inactivity; the first request after sleep may take ~30 seconds.
- **Large Model Files:** `model/sign_model.h5` is tracked with Git LFS (`.gitattributes`).
- **TTS Fallback:** In headless Linux environments without `espeak`, `POST /speak` cleanly returns HTTP `503` so the web client can automatically fall back to browser Web Speech synthesis.
