#!/bin/bash
# Render build script — installs system deps + Python packages

echo "Installing system dependencies..."
apt-get update -qq
apt-get install -y espeak espeak-data libespeak-dev ffmpeg -qq

echo "Installing Python packages..."
pip install --upgrade pip
pip install -r requirements.txt

echo "Build complete!"
