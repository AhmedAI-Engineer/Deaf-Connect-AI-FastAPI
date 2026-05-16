FROM python:3.10-slim

# System dependencies for pyttsx3 TTS on Linux
RUN apt-get update && apt-get install -y \
    espeak \
    espeak-data \
    libespeak-dev \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Working directory
WORKDIR /app

# Copy all files
COPY . .

# Install Python packages
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Hugging Face uses port 7860
EXPOSE 7860

# Start FastAPI
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
