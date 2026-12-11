"""
Deaf Connect AI — FastAPI Backend
==================================
Endpoints:
  POST /predict        — 126 landmarks → sign label + confidence
  POST /build-sentence — words list → sentence
  POST /speak          — text → base64 audio (TTS)
  POST /transcribe     — base64 audio → text (STT)
  GET  /health         — server status
  GET  /labels         — all supported labels
  GET  /sentences      — all supported sentences
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
import base64, os, tempfile, uvicorn

# ── Load model once at startup ────────────────────────────────────────────────
from tensorflow.keras.models import load_model

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "sign_model.h5")

try:
    ai_model  = load_model(MODEL_PATH)
    MODEL_IN  = ai_model.input_shape[1]
    # Warmup
    ai_model.predict(np.zeros((1, MODEL_IN), dtype=np.float32), verbose=0)
    MODEL_OK  = True
    print(f"✅ Model loaded — input size: {MODEL_IN}")
except Exception as e:
    ai_model  = None
    MODEL_OK  = False
    MODEL_IN  = 126
    print(f"❌ Model load failed: {e}")

# ── Labels ────────────────────────────────────────────────────────────────────
try:
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "labels", os.path.join(BASE_DIR, "labels.py"))
    _lm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_lm)
    LABELS = _lm.labels
except Exception:
    LABELS = ["accident","breathe","can","drink","family","go","help","lonely",
              "mother","now","store","support","we","what","who","wrong"]

# ── Sentence map ──────────────────────────────────────────────────────────────
SENT_MAP = {
    ("accident","now","help")  : "There is an accident, help now!",
    ("breathe","help","now")   : "I can't breathe, help me now!",
    ("can","help","now")       : "Can someone help me now?",
    ("we","drink","now")       : "We want to drink now.",
    ("go","store","now")       : "Let's go to the store now.",
    ("mother","help","now")    : "Mother, please help me now.",
    ("family","support","now") : "I need my family's support now.",
    ("lonely","help","now")    : "I feel lonely, please help me.",
    ("who","can","help")       : "Who can help me?",
    ("what","wrong","now")     : "What is wrong right now?",
}

SENT_LIST = [
    {"id":1,"signs":["accident","now","help"],  "sentence":"There is an accident, help now!",   "category":"Emergency"},
    {"id":2,"signs":["breathe","help","now"],   "sentence":"I can't breathe, help me now!",     "category":"Emergency"},
    {"id":3,"signs":["can","help","now"],       "sentence":"Can someone help me now?",           "category":"Emergency"},
    {"id":4,"signs":["we","drink","now"],       "sentence":"We want to drink now.",              "category":"Daily"},
    {"id":5,"signs":["go","store","now"],       "sentence":"Let's go to the store now.",         "category":"Daily"},
    {"id":6,"signs":["mother","help","now"],    "sentence":"Mother, please help me now.",        "category":"Family"},
    {"id":7,"signs":["family","support","now"], "sentence":"I need my family's support now.",   "category":"Family"},
    {"id":8,"signs":["lonely","help","now"],    "sentence":"I feel lonely, please help me.",    "category":"Feelings"},
    {"id":9,"signs":["who","can","help"],       "sentence":"Who can help me?",                   "category":"Question"},
    {"id":10,"signs":["what","wrong","now"],    "sentence":"What is wrong right now?",           "category":"Question"},
]

def build_sentence(words: list) -> str:
    key = tuple(w.lower() for w in words)
    if key in SENT_MAP: return SENT_MAP[key]
    for ln in [3, 2]:
        for i in range(len(key)-ln+1):
            if key[i:i+ln] in SENT_MAP: return SENT_MAP[key[i:i+ln]]
    s = " ".join(key).capitalize()
    return s + ("?" if key and key[0] in ("who","what","can") else ".")

# ══════════════════════════════════════════════════════════════════════════════
# FASTAPI APP
# ══════════════════════════════════════════════════════════════════════════════
app = FastAPI(
    title       = "Deaf Connect AI API",
    description = "Real-time Sign Language Detection & Communication API",
    version     = "2.0.0",
)

# CORS — allow all origins so frontend can call from anywhere
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ══════════════════════════════════════════════════════════════════════════════
# REQUEST / RESPONSE MODELS
# ══════════════════════════════════════════════════════════════════════════════
class PredictRequest(BaseModel):
    """126 landmark values from frontend MediaPipe"""
    landmarks: List[float]   # length 126 (or 63 for 1-hand model)
    confidence_threshold: float = 0.65

class PredictResponse(BaseModel):
    label: str
    confidence: float
    all_probs: dict          # {label: probability}
    model_ok: bool

class SentenceRequest(BaseModel):
    words: List[str]

class SentenceResponse(BaseModel):
    sentence: str
    words: List[str]
    matched: bool            # True if exact match found

class SpeakRequest(BaseModel):
    text: str
    rate: int = 148
    volume: float = 1.0

class SpeakResponse(BaseModel):
    audio_base64: str        # WAV file as base64 string
    text: str

class TranscribeRequest(BaseModel):
    audio_base64: str        # base64 encoded WAV/AIFF/FLAC from frontend
    language: str = "en-US"

class TranscribeResponse(BaseModel):
    text: str
    success: bool
    error: Optional[str] = None

# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/health")
def health():
    return {
        "status"     : "online",
        "model_ok"   : MODEL_OK,
        "model_input": MODEL_IN,
        "labels"     : len(LABELS),
        "version"    : "2.0.0",
    }

@app.get("/labels")
def get_labels():
    return {"labels": LABELS, "count": len(LABELS)}

@app.get("/sentences")
def get_sentences():
    return {"sentences": SENT_LIST, "count": len(SENT_LIST)}

# ── PREDICT ───────────────────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not MODEL_OK:
        raise HTTPException(status_code=503, detail="Model not loaded. Check server logs.")

    lm = np.array(req.landmarks, dtype=np.float32)

    # Validate length
    if len(lm) not in [63, 126]:
        raise HTTPException(status_code=400,
                            detail=f"landmarks must be 63 or 126 values, got {len(lm)}")

    # Match model input size
    if MODEL_IN == 126 and len(lm) == 63:
        lm = np.concatenate([lm, np.zeros(63, np.float32)])
    elif MODEL_IN == 63 and len(lm) == 126:
        lm = lm[:63]

    features = lm.reshape(1, -1)
    pred     = ai_model.predict(features, verbose=0)[0]
    cls      = int(np.argmax(pred))
    conf     = float(np.max(pred))
    label    = LABELS[cls] if cls < len(LABELS) else "unknown"
    all_prob = {LABELS[i]: float(pred[i]) for i in range(len(LABELS))}

    return PredictResponse(
        label      = label if conf >= req.confidence_threshold else "uncertain",
        confidence = conf,
        all_probs  = all_prob,
        model_ok   = MODEL_OK,
    )

# ── BUILD SENTENCE ────────────────────────────────────────────────────────────
@app.post("/build-sentence", response_model=SentenceResponse)
def sentence_endpoint(req: SentenceRequest):
    if not req.words:
        raise HTTPException(status_code=400, detail="words list is empty")
    sentence = build_sentence(req.words)
    key      = tuple(w.lower() for w in req.words)
    matched  = key in SENT_MAP
    return SentenceResponse(
        sentence = sentence,
        words    = req.words,
        matched  = matched,
    )

# ── TEXT TO SPEECH ────────────────────────────────────────────────────────────
@app.post("/speak", response_model=SpeakResponse)
def speak_endpoint(req: SpeakRequest):
    tmp_path = None
    try:
        import pyttsx3

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", req.rate)
            engine.setProperty("volume", req.volume)
            engine.save_to_file(req.text, tmp_path)
            engine.runAndWait()
            engine.stop()
        except Exception as tts_err:
            raise HTTPException(
                status_code=503,
                detail=f"TTS driver unavailable ({tts_err}). Fall back to browser speech synthesis."
            )

        if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
            raise HTTPException(
                status_code=503,
                detail="TTS engine did not generate audio output. Fall back to browser speech synthesis."
            )

        with open(tmp_path, "rb") as f:
            audio_bytes = f.read()
        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
        return SpeakResponse(audio_base64=audio_b64, text=req.text)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"TTS service unavailable: {str(e)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

# ── SPEECH TO TEXT ────────────────────────────────────────────────────────────
@app.post("/transcribe", response_model=TranscribeResponse)
def transcribe_endpoint(req: TranscribeRequest):
    tmp_path = None
    try:
        import speech_recognition as sr

        try:
            audio_bytes = base64.b64decode(req.audio_base64, validate=True)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid base64-encoded audio payload.")

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        recogniser = sr.Recognizer()
        try:
            with sr.AudioFile(tmp_path) as source:
                data = recogniser.record(source)
        except Exception as audio_err:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported or corrupted audio format. Please provide PCM WAV, AIFF, or FLAC audio ({audio_err})."
            )

        text = recogniser.recognize_google(data, language=req.language)
        return TranscribeResponse(text=text, success=True)
    except sr.UnknownValueError:
        return TranscribeResponse(
            text="", success=False, error="Could not understand speech.")
    except sr.RequestError as e:
        return TranscribeResponse(
            text="", success=False, error=f"Google Speech API error: {e}")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"STT error: {str(e)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

# ══════════════════════════════════════════════════════════════════════════════
# RUN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
