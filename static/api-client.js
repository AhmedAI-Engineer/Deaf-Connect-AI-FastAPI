/**
 * Deaf Connect AI — Frontend API Client
 * =======================================
 * Paste this in your website's JS file.
 * Replace API_BASE_URL with your Render URL after deployment.
 */

// ── CONFIG ────────────────────────────────────────────────────────────────────
const API_BASE_URL = "https://deaf-connect-api.onrender.com";  // Replace after deploy

// ── API FUNCTIONS ─────────────────────────────────────────────────────────────

/**
 * Check if backend is online
 */
async function checkHealth() {
    try {
        const res = await fetch(`${API_BASE_URL}/health`);
        const data = await res.json();
        console.log("Backend status:", data);
        return data;
    } catch (err) {
        console.error("Backend offline:", err);
        return { status: "offline" };
    }
}

/**
 * Send landmarks to backend for sign prediction
 * @param {number[]} landmarks - 126 float values from MediaPipe
 * @param {number} threshold - confidence threshold (default 0.65)
 */
async function predictSign(landmarks, threshold = 0.65) {
    try {
        const res = await fetch(`${API_BASE_URL}/predict`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                landmarks: landmarks,
                confidence_threshold: threshold
            })
        });

        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        // data = { label, confidence, all_probs, model_ok }
        return data;

    } catch (err) {
        console.error("Predict error:", err);
        return { label: "error", confidence: 0, all_probs: {}, model_ok: false };
    }
}

/**
 * Build a sentence from collected words
 * @param {string[]} words - e.g. ["accident", "now", "help"]
 */
async function buildSentence(words) {
    try {
        const res = await fetch(`${API_BASE_URL}/build-sentence`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ words: words })
        });
        const data = await res.json();
        // data = { sentence, words, matched }
        return data;
    } catch (err) {
        console.error("Sentence error:", err);
        return { sentence: words.join(" "), words, matched: false };
    }
}

/**
 * Convert text to speech — returns audio and plays it
 * @param {string} text - sentence to speak
 */
async function speakText(text) {
    try {
        const res = await fetch(`${API_BASE_URL}/speak`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: text, rate: 148, volume: 1.0 })
        });
        const data = await res.json();
        // data = { audio_base64, text }

        // Play the audio
        const audioBytes = atob(data.audio_base64);
        const arrayBuffer = new ArrayBuffer(audioBytes.length);
        const uint8 = new Uint8Array(arrayBuffer);
        for (let i = 0; i < audioBytes.length; i++) {
            uint8[i] = audioBytes.charCodeAt(i);
        }
        const blob = new Blob([arrayBuffer], { type: "audio/wav" });
        const url  = URL.createObjectURL(blob);
        const audio = new Audio(url);
        audio.play();

        return data;
    } catch (err) {
        // Fallback to browser TTS
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.rate = 1.0;
        window.speechSynthesis.speak(utterance);
        console.warn("Backend TTS failed, using browser TTS:", err);
    }
}

/**
 * Transcribe audio blob to text (Voice → Text)
 * @param {Blob} audioBlob - recorded audio from microphone
 */
async function transcribeAudio(audioBlob) {
    try {
        // Convert blob to base64
        const arrayBuffer = await audioBlob.arrayBuffer();
        const uint8 = new Uint8Array(arrayBuffer);
        let binary = "";
        for (let i = 0; i < uint8.length; i++) {
            binary += String.fromCharCode(uint8[i]);
        }
        const base64 = btoa(binary);

        const res = await fetch(`${API_BASE_URL}/transcribe`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ audio_base64: base64, language: "en-US" })
        });
        const data = await res.json();
        // data = { text, success, error }
        return data;
    } catch (err) {
        console.error("Transcribe error:", err);
        return { text: "", success: false, error: err.message };
    }
}

/**
 * Get all supported labels
 */
async function getLabels() {
    const res  = await fetch(`${API_BASE_URL}/labels`);
    const data = await res.json();
    return data.labels;
}

/**
 * Get all supported sentences
 */
async function getSentences() {
    const res  = await fetch(`${API_BASE_URL}/sentences`);
    const data = await res.json();
    return data.sentences;
}

// ── MEDIAPIPE INTEGRATION ─────────────────────────────────────────────────────
/**
 * Extract 126 landmarks from MediaPipe results
 * Call this inside your MediaPipe onResults callback
 * @param {Object} results - MediaPipe Hands results
 * @returns {number[]|null} 126 float values or null if no hands
 */
function extractLandmarks(results) {
    const rightSlot = new Array(63).fill(0);
    const leftSlot  = new Array(63).fill(0);

    if (!results.multiHandLandmarks || results.multiHandLandmarks.length === 0) {
        return null;
    }

    results.multiHandLandmarks.forEach((landmarks, idx) => {
        if (idx >= 2) return;
        const handedness = results.multiHandedness?.[idx]?.label || (idx === 0 ? "Right" : "Left");
        const flat = [];
        landmarks.forEach(lm => {
            flat.push(lm.x, lm.y, lm.z);
        });
        if (handedness === "Right") {
            flat.forEach((v, i) => rightSlot[i] = v);
        } else {
            flat.forEach((v, i) => leftSlot[i] = v);
        }
    });

    return [...rightSlot, ...leftSlot]; // 126 values
}

// ── MAIN DETECTION CLASS ──────────────────────────────────────────────────────
class DeafConnectDetector {
    constructor(options = {}) {
        this.confidenceThreshold = options.confidenceThreshold || 0.65;
        this.stabilityFrames     = options.stabilityFrames     || 6;
        this.cooldownMs          = options.cooldownMs          || 1500;
        this.maxWords            = options.maxWords            || 3;

        this.stableLabel   = "";
        this.stableCount   = 0;
        this.lastWord      = "";
        this.lastTime      = 0;
        this.collectedWords = [];

        this.onWordDetected    = options.onWordDetected    || (() => {});
        this.onSentenceReady   = options.onSentenceReady   || (() => {});
        this.onLabelUpdate     = options.onLabelUpdate     || (() => {});
    }

    async processFrame(results) {
        const landmarks = extractLandmarks(results);

        if (!landmarks) {
            // No hand — reset stability
            this.stableLabel = "";
            this.stableCount = 0;
            this.lastWord    = "";
            this.onLabelUpdate({ label: "", confidence: 0, lockPct: 0 });
            return;
        }

        // Call backend
        const prediction = await predictSign(landmarks, this.confidenceThreshold);
        const { label, confidence } = prediction;

        if (label === "uncertain" || label === "error") {
            this.stableCount = 0;
            this.stableLabel = "";
            this.onLabelUpdate({ label, confidence, lockPct: 0 });
            return;
        }

        // Stability check
        if (label === this.stableLabel) {
            this.stableCount++;
        } else {
            this.stableLabel = label;
            this.stableCount = 1;
        }

        const lockPct = Math.min(this.stableCount / this.stabilityFrames, 1.0);
        this.onLabelUpdate({ label, confidence, lockPct });

        const now = Date.now();
        if (
            this.stableCount >= this.stabilityFrames &&
            label !== this.lastWord &&
            (now - this.lastTime) >= this.cooldownMs
        ) {
            this.lastWord  = label;
            this.lastTime  = now;
            this.stableCount = 0;

            this.collectedWords.push(label);
            this.onWordDetected(label, [...this.collectedWords]);

            if (this.collectedWords.length >= this.maxWords) {
                const result   = await buildSentence(this.collectedWords);
                this.collectedWords = [];
                this.onSentenceReady(result.sentence);
                await speakText(result.sentence);
            }
        }
    }

    clearWords() {
        this.collectedWords = [];
        this.lastWord = "";
    }

    async makeSentenceNow() {
        if (this.collectedWords.length === 0) return null;
        const result = await buildSentence(this.collectedWords);
        this.collectedWords = [];
        await speakText(result.sentence);
        return result.sentence;
    }
}

// ── USAGE EXAMPLE ─────────────────────────────────────────────────────────────
/*

// 1. Initialize detector
const detector = new DeafConnectDetector({
    confidenceThreshold : 0.65,
    stabilityFrames     : 6,
    cooldownMs          : 1500,
    maxWords            : 3,

    onLabelUpdate: ({ label, confidence, lockPct }) => {
        document.getElementById("current-sign").textContent = label.toUpperCase();
        document.getElementById("confidence").textContent   = `${(confidence*100).toFixed(0)}%`;
        document.getElementById("lock-bar").style.width    = `${lockPct*100}%`;
    },

    onWordDetected: (word, allWords) => {
        document.getElementById("word-strip").textContent = allWords.join(" › ");
    },

    onSentenceReady: (sentence) => {
        document.getElementById("sentence-output").textContent = sentence;
        addToConversation(sentence, "sign");
    }
});

// 2. Connect MediaPipe
const hands = new Hands({ locateFile: (f) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${f}` });
hands.setOptions({ maxNumHands: 2, minDetectionConfidence: 0.65, minTrackingConfidence: 0.55 });
hands.onResults((results) => detector.processFrame(results));

// 3. Check health on load
checkHealth().then(h => {
    document.getElementById("status").textContent = h.status === "online" ? "● Online" : "● Offline";
});

*/

export {
    checkHealth, predictSign, buildSentence,
    speakText, transcribeAudio, getLabels,
    getSentences, extractLandmarks, DeafConnectDetector,
    API_BASE_URL
};
