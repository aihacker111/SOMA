"""Multimodal Terminal I/O for SOMA (Vision & Microphone Input; ZERO external TTS!).
All voice output is synthesized natively by the organism's own `DifferentiableVocalTract`.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from soma.env.datasets import render_text_structure_32


def load_image_tensor(path: Path, image_size: int = 32) -> Tuple[Optional[torch.Tensor], str]:
    """Load an image from disk and resize cleanly into a float32 (3, H, W) tensor in [0, 1]."""
    if not path.exists():
        return None, f"Image file not found: {path}"
    try:
        from PIL import Image  # type: ignore

        img = Image.open(path).convert("RGB").resize((image_size, image_size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)))
        return tensor, f"Loaded image '{path.name}' ({image_size}x{image_size} RGB)"
    except ImportError:
        pass

    try:
        import cv2  # type: ignore

        bgr = cv2.imread(str(path))
        if bgr is None:
            return None, f"Could not decode image: {path}"
        rgb = cv2.cvtColor(cv2.resize(bgr, (image_size, image_size)), cv2.COLOR_BGR2RGB)
        arr = rgb.astype(np.float32) / 255.0
        return torch.from_numpy(np.transpose(arr, (2, 0, 1))), f"Loaded image '{path.name}' via OpenCV"
    except ImportError:
        return None, "Install Pillow (`pip install pillow`) or OpenCV to load PNG/JPG images."


def capture_screen_tensor(image_size: int = 32) -> Tuple[Optional[torch.Tensor], str]:
    """Capture current screen directly into a (3, H, W) tensor."""
    if platform.system() == "Darwin" and shutil.which("screencapture") is not None:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            proc = subprocess.run(["screencapture", "-x", str(tmp_path)], capture_output=True, text=True, timeout=6)
            if proc.returncode != 0:
                return None, f"screencapture failed (check macOS Screen Recording permission): {proc.stderr.strip()}"
            tensor, msg = load_image_tensor(tmp_path, image_size=image_size)
            return tensor, (f"Captured screen ({image_size}x{image_size})" if tensor is not None else msg)
        finally:
            tmp_path.unlink(missing_ok=True)

    try:
        from PIL import ImageGrab  # type: ignore

        shot = ImageGrab.grab().convert("RGB").resize((image_size, image_size))
        arr = np.asarray(shot, dtype=np.float32) / 255.0
        return torch.from_numpy(np.transpose(arr, (2, 0, 1))), f"Captured screen ({image_size}x{image_size})"
    except Exception as exc:
        return None, f"Screen capture unavailable: {exc}"


def capture_webcam_tensor(image_size: int = 32) -> Tuple[Optional[torch.Tensor], str]:
    """Capture 1 live frame from the default webcam via OpenCV."""
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return None, "Webcam unavailable (check Camera permission)."
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            return None, "Failed to read frame from webcam."
        rgb = cv2.cvtColor(cv2.resize(frame, (image_size, image_size)), cv2.COLOR_BGR2RGB)
        arr = rgb.astype(np.float32) / 255.0
        return torch.from_numpy(np.transpose(arr, (2, 0, 1))), f"Captured live webcam frame ({image_size}x{image_size})"
    except ImportError:
        return None, "Webcam requires OpenCV (`pip install opencv-python`)."


def default_text_vision_tensor(text: str, image_size: int = 32) -> torch.Tensor:
    return torch.from_numpy(render_text_structure_32(text, accent_channel=1, size=image_size))


def listen_microphone(timeout: int = 6) -> Tuple[Optional[str], str]:
    """Optional microphone speech-to-text input via SpeechRecognition / local Whisper."""
    try:
        import speech_recognition as sr  # type: ignore
    except ImportError:
        return None, "Microphone input not installed. Optional: pip install SpeechRecognition pyaudio"

    rec = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            print("  [Mic] Listening... (speak now)")
            rec.adjust_for_ambient_noise(source, duration=0.4)
            audio = rec.listen(source, timeout=timeout, phrase_time_limit=10)
        try:
            if hasattr(rec, "recognize_whisper"):
                return str(rec.recognize_whisper(audio)).strip(), "Transcribed via local Whisper"
        except Exception:
            pass
        return str(rec.recognize_google(audio)).strip(), "Transcribed via SpeechRecognition"
    except Exception as exc:
        return None, f"Mic error: {exc}"
