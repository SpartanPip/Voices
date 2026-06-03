#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -d .venv ]]; then
  pyenv local 3.11.0
  python -m venv .venv
fi

source .venv/bin/activate
python --version
pip install --upgrade pip

# Install PyTorch first (Intel Mac max is 2.2.2).
pip install torch==2.2.2 torchaudio==2.2.2

# Prebuilt numba stack avoids llvmlite compile failures on Intel Mac.
pip install llvmlite==0.42.0 numba==0.59.1

# Install Chatterbox and its deps without forcing torch 2.6.
pip install chatterbox-tts==0.1.7 --no-deps
pip install \
  "numpy>=1.24.0,<2.0.0" \
  librosa==0.11.0 \
  s3tokenizer \
  transformers==4.46.3 \
  diffusers==0.29.0 \
  conformer==0.3.2 \
  safetensors==0.5.3 \
  spacy-pkuseg \
  pykakasi==2.3.0 \
  gradio==6.8.0 \
  pyloudnorm \
  omegaconf \
  resemble-perth \
  soundfile \
  huggingface_hub

echo "Setup complete. Activate with: source .venv/bin/activate"
