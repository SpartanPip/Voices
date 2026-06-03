#!/usr/bin/env python3
"""Generate speech audio from text using Chatterbox Turbo."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import torch
import torchaudio as ta


def patch_torch_load_for_cpu() -> None:
    """Ensure CUDA-saved checkpoints load on CPU-only machines."""
    original_torch_load = torch.load

    def patched_torch_load(f, map_location=None, **kwargs):
        if map_location is None:
            map_location = "cpu"
        return original_torch_load(f, map_location=map_location, **kwargs)

    torch.load = patched_torch_load


patch_torch_load_for_cpu()

from chatterbox.tts_turbo import ChatterboxTurboTTS

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
VOICES_DIR = ROOT / "voices"


def pick_device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    # Chatterbox hits MPS-unsupported ops (e.g. FFT) on Intel Macs.
    return "cpu"


def ensure_hf_token() -> None:
    if os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN"):
        return

    print(
        "Note: Chatterbox downloads model weights from Hugging Face on first run.\n"
        "If download fails, create a token at https://huggingface.co/settings/tokens\n"
        "and set HF_TOKEN in your environment or run: huggingface-cli login\n"
    )


def resolve_voice_path(voice: str | None) -> Path | None:
    if not voice:
        return None

    candidate = Path(voice)
    if candidate.is_file():
        return candidate

    voices_candidate = VOICES_DIR / voice
    if voices_candidate.is_file():
        return voices_candidate

    raise FileNotFoundError(
        f"Voice file not found: {voice}\n"
        f"Place reference clips in {VOICES_DIR} (must be >5 seconds)."
    )


def build_output_path(output: str | None) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if output:
        path = Path(output)
        if not path.is_absolute():
            path = OUTPUT_DIR / path
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return OUTPUT_DIR / f"output_{timestamp}.wav"


def load_model(device: str) -> ChatterboxTurboTTS:
    print(f"Loading Chatterbox Turbo on {device}...")
    print("First run downloads ~1GB of model weights. This can take a few minutes.")
    return ChatterboxTurboTTS.from_pretrained(device=device)


def generate_speech(
    text: str,
    voice: str | None = None,
    output: str | None = None,
    device: str | None = None,
    temperature: float = 0.8,
    top_p: float = 0.95,
    repetition_penalty: float = 1.2,
) -> Path:
    ensure_hf_token()
    device = pick_device(device)
    model = load_model(device)

    voice_path = resolve_voice_path(voice)
    output_path = build_output_path(output)

    print(f"Device: {device}")
    print(f"Text: {text}")
    if voice_path:
        print(f"Voice reference: {voice_path}")
    else:
        print("Voice: built-in default (from downloaded model)")

    print("Generating audio...")
    kwargs = {
        "text": text,
        "temperature": temperature,
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
    }
    if voice_path:
        kwargs["audio_prompt_path"] = str(voice_path)

    wav = model.generate(**kwargs)
    ta.save(str(output_path), wav, model.sr)

    print(f"Saved: {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate natural speech from text with Chatterbox Turbo."
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="Text to synthesize. If omitted, prompts interactively.",
    )
    parser.add_argument(
        "--voice",
        "-v",
        help="Reference voice clip (.wav). Looks in voices/ if not a full path.",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Output filename or path. Defaults to outputs/output_TIMESTAMP.wav",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (default: 0.8)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Top-p sampling (default: 0.95)",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.2,
        help="Repetition penalty (default: 1.2)",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps"],
        help="Force a device. Defaults to cuda if available, otherwise cpu.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    text = args.text

    if not text:
        try:
            text = input("Enter text to synthesize: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCancelled.")
            return 1

    if not text:
        print("Error: text is required.")
        return 1

    try:
        generate_speech(
            text=text,
            voice=args.voice,
            output=args.output,
            device=args.device,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Generation failed: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
