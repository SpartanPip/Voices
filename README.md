# Voices

Local playground for generating natural speech from text with [Chatterbox Turbo](https://github.com/resemble-ai/chatterbox) by Resemble AI.

## Requirements

- macOS (tested on Intel Mac)
- Python 3.11 (via pyenv)
- ~2GB free disk space for model weights
- Hugging Face account/token (for first-time model download)

## Setup

On Intel Mac, PyTorch 2.6 is unavailable, so this repo uses PyTorch 2.2.2 with a compatible install path.

```bash
cd ~/Desktop/Voices
./setup.sh
source .venv/bin/activate
```

Or manually:

```bash
cd ~/Desktop/Voices
pyenv local 3.11.0
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.2.2 torchaudio==2.2.2
pip install llvmlite==0.42.0 numba==0.59.1
pip install chatterbox-tts==0.1.7 --no-deps
pip install "numpy>=1.24.0,<2.0.0" librosa==0.11.0 s3tokenizer transformers==4.46.3 diffusers==0.29.0 conformer==0.3.2 safetensors==0.5.3 spacy-pkuseg pykakasi==2.3.0 gradio==6.8.0 pyloudnorm omegaconf resemble-perth soundfile huggingface_hub
```

### Hugging Face token (first run)

Chatterbox downloads model weights from Hugging Face (~1GB) on first use.

1. Create a token at https://huggingface.co/settings/tokens
2. Either log in once:

```bash
pip install huggingface_hub
huggingface-cli login
```

Or set an environment variable:

```bash
export HF_TOKEN=your_token_here
```

## Generate Speech

Activate the environment:

```bash
cd ~/Desktop/Voices
source .venv/bin/activate
```

### Basic usage (built-in voice)

```bash
python generate.py "Hello, this is a test of Chatterbox Turbo."
```

Output is saved to `outputs/output_YYYYMMDD_HHMMSS.wav`.

### Voice cloning

Place a clear reference clip (>5 seconds) in `voices/`, then:

```bash
python generate.py "Hello world" --voice my_voice.wav
```

### Paralinguistic tags

Turbo supports expressive tags in the text:

```bash
python generate.py "Hi there [chuckle], thanks for calling back about the billing issue."
```

Other tags include `[laugh]`, `[cough]`, and `[sigh]`.

### Interactive mode

```bash
python generate.py
```

### Options

```bash
python generate.py "Your text here" \
  --voice voices/reference.wav \
  --output custom_name.wav \
  --temperature 0.8 \
  --top-p 0.95
```

## Project Structure

```
Voices/
├── generate.py       # CLI for text-to-speech generation
├── requirements.txt  # Python dependencies
├── outputs/          # Generated audio files (gitignored)
└── voices/           # Reference voice clips for cloning
```

## Notes

- **CPU inference**: This setup runs on CPU on Intel Macs. Generation is slower than GPU but fine for testing.
- **First run**: Model download can take several minutes depending on your connection.
- **Reference clips**: For voice cloning, use a clean 5–15 second WAV clip with minimal background noise.
- **Built-in voice**: If you omit `--voice`, the model uses its default bundled voice from Hugging Face.

## Troubleshooting

**Model download fails**

- Confirm `HF_TOKEN` is set or run `huggingface-cli login`
- Check internet connection and retry

**Voice cloning error: "Audio prompt must be longer than 5 seconds"**

- Use a longer reference clip (at least 5 seconds)

**Slow generation**

- Expected on CPU. Let it finish; quality is the priority for this playground.
