"""100% Self-Evolving Differentiable Neural Vocal Tract (ZERO external TTS!).

Instead of calling OS TTS (`say`/`espeak`/`pyttsx3`), the organism controls an acoustic
articulatory vocal tract directly from its neural hidden states:
  - f0        : Fundamental pitch (Hz) of vocal folds (modulated by emotion & prosody)
  - voicing   : Periodic glottal vibration vs. unvoiced breath/aspiration
  - F1, F2, F3: Three vocal-tract Formant resonances (tongue/lip shape -> vowels & consonants)
  - openness  : Spectral brightness / mouth aperture
  - frication : High-frequency turbulent airflow (s, sh, f, t, k sounds)
  - energy    : Syllable amplitude envelope

Everything is differentiable in PyTorch so the organism's Ear (Multi-Resolution STFT)
can listen to its own synthesized waveform and backpropagate acoustic gradients to evolve
from newborn babbling into intelligible speech!
"""

from __future__ import annotations

import math
import platform
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Canonical acoustic articulatory targets (F1, F2, F3 in Hz, voicing, frication) for bootstrapping
# articulatory grounding when evolving without large external audio corpora.
_CHAR_ARTICULATION: Dict[str, Tuple[float, float, float, float, float]] = {
    "a": (730.0, 1090.0, 2440.0, 0.95, 0.05),
    "e": (530.0, 1840.0, 2480.0, 0.95, 0.05),
    "i": (270.0, 2290.0, 3010.0, 0.95, 0.05),
    "o": (570.0, 840.0, 2410.0, 0.95, 0.05),
    "u": (300.0, 870.0, 2240.0, 0.95, 0.05),
    "y": (320.0, 2100.0, 2900.0, 0.90, 0.08),
    "m": (280.0, 1100.0, 2200.0, 0.85, 0.05),
    "n": (300.0, 1550.0, 2500.0, 0.85, 0.05),
    "l": (360.0, 1300.0, 2600.0, 0.85, 0.08),
    "r": (420.0, 1350.0, 1700.0, 0.85, 0.10),
    "w": (310.0, 760.0, 2250.0, 0.85, 0.05),
    "v": (340.0, 1400.0, 2400.0, 0.65, 0.45),
    "z": (320.0, 1650.0, 2650.0, 0.60, 0.65),
    "s": (400.0, 1800.0, 3100.0, 0.05, 0.95),
    "f": (420.0, 1500.0, 2800.0, 0.05, 0.85),
    "h": (500.0, 1500.0, 2500.0, 0.10, 0.70),
    "t": (380.0, 1700.0, 2700.0, 0.10, 0.75),
    "k": (360.0, 1400.0, 2300.0, 0.10, 0.70),
    "p": (350.0, 1100.0, 2200.0, 0.10, 0.65),
    "d": (360.0, 1650.0, 2650.0, 0.55, 0.35),
    "g": (350.0, 1350.0, 2300.0, 0.55, 0.30),
    "b": (340.0, 1050.0, 2200.0, 0.55, 0.30),
}


def text_to_target_controls(
    text: str,
    seq_len: int,
    base_f0: float = 165.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Build clean physical articulatory target controls (seq_len, 8) normalized in [0, 1]
    for self-supervised babbling -> phoneme vocal evolution.
    Channels: [f0_n, voicing, F1_n, F2_n, F3_n, openness, frication, energy]
    """
    clean = text.lower().strip() or "a"
    ctrl = np.zeros((seq_len, 8), dtype=np.float32)
    n = len(clean)
    for t in range(seq_len):
        ch = clean[min(t, n - 1)] if t < n else " "
        # Natural gentle pitch contour (declination + slight rise for '?')
        frac = t / max(seq_len - 1, 1)
        f0_hz = base_f0 * (1.08 - 0.18 * frac + (0.15 * frac if "?" in clean else 0.0))
        f0_n = np.clip((f0_hz - 80.0) / 260.0, 0.0, 1.0)

        if ch in _CHAR_ARTICULATION:
            f1, f2, f3, voice, fric = _CHAR_ARTICULATION[ch]
            ctrl[t, 0] = f0_n
            ctrl[t, 1] = voice
            ctrl[t, 2] = np.clip((f1 - 200.0) / 800.0, 0.0, 1.0)
            ctrl[t, 3] = np.clip((f2 - 600.0) / 2000.0, 0.0, 1.0)
            ctrl[t, 4] = np.clip((f3 - 1500.0) / 2000.0, 0.0, 1.0)
            ctrl[t, 5] = 0.75 if ch in "aeiou" else 0.40
            ctrl[t, 6] = fric
            ctrl[t, 7] = 0.85 if t < n else 0.02
        else:
            # Brief silence / breath pause for spaces & punctuation
            ctrl[t, 0] = f0_n
            ctrl[t, 1] = 0.05
            ctrl[t, 2] = 0.35
            ctrl[t, 3] = 0.45
            ctrl[t, 4] = 0.50
            ctrl[t, 5] = 0.20
            ctrl[t, 6] = 0.05
            ctrl[t, 7] = 0.03
    tensor = torch.from_numpy(ctrl)
    return tensor.to(device) if device is not None else tensor


class DifferentiableVocalTract(nn.Module):
    """
    Neural Vocal Motor Head (~8.8K params) + Differentiable Harmonic-Formant Synthesizer.
    Produces 16 kHz audio waveforms purely from neural states (ZERO external TTS).
    """

    def __init__(
        self,
        d_model: int = 128,
        sample_rate: int = 16000,
        frame_samples: int = 960,  # 60ms per character/phoneme frame
        n_harmonics: int = 24,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.n_harmonics = n_harmonics

        # Compact vocal-motor neural controller (~8,776 params)
        self.motor_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 8),
        )
        # Learnable organism voice timbre fingerprint (evolves unique voice identity per organism!)
        self.timbre_bias = nn.Parameter(torch.zeros(8))
        self.register_buffer("_harmonics", torch.arange(1, n_harmonics + 1, dtype=torch.float32), persistent=False)

    def predict_controls(
        self,
        hidden: torch.Tensor,
        emotion_pitch_shift: float = 0.0,
        emotion_energy_scale: float = 1.0,
    ) -> torch.Tensor:
        """
        Map sequence hidden states (B, T, d_model) -> normalized articulatory controls (B, T, 8) in [0, 1].
        """
        raw = self.motor_head(hidden) + self.timbre_bias.view(1, 1, 8)
        ctrl = torch.sigmoid(raw)
        if emotion_pitch_shift != 0.0 or emotion_energy_scale != 1.0:
            ctrl = ctrl.clone()
            ctrl[..., 0] = torch.clamp(ctrl[..., 0] + emotion_pitch_shift, 0.05, 0.95)
            ctrl[..., 7] = torch.clamp(ctrl[..., 7] * emotion_energy_scale, 0.0, 1.0)
        return ctrl

    def synthesize_waveform(self, controls: torch.Tensor) -> torch.Tensor:
        """
        Differentiable Harmonic + Formant Resonance + Frication synthesis.
        Args:
            controls: (B, T_frames, 8) in [0, 1].
        Returns:
            waveform: (B, T_frames * frame_samples) in [-1, 1].
        """
        bsz, n_frames, _ = controls.shape
        total_samples = n_frames * self.frame_samples
        device = controls.device

        # Smoothly upsample articulatory muscle trajectories from frame rate -> audio sample rate
        ctrl_up = F.interpolate(
            controls.transpose(1, 2),  # (B, 8, T_frames)
            size=total_samples,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)  # (B, S, 8)

        # Decode physical vocal tract parameters (warmer human-centered pitch & formant ranges)
        f0 = 105.0 + 175.0 * ctrl_up[..., 0]            # 105..280 Hz warm natural voice register
        # Subtle organic vocal vibrato (~5.2 Hz, +/- 1.2%) so voice sounds alive instead of robotic
        t_sec = torch.arange(total_samples, device=device, dtype=controls.dtype).view(1, -1) / float(self.sample_rate)
        f0 = f0 * (1.0 + 0.012 * torch.sin(2.0 * math.pi * 5.2 * t_sec))

        voicing = ctrl_up[..., 1]                       # [0, 1]
        f1 = 240.0 + 680.0 * ctrl_up[..., 2]            # 240..920 Hz
        f2 = 700.0 + 1750.0 * ctrl_up[..., 3]           # 700..2450 Hz
        f3 = 1800.0 + 1400.0 * ctrl_up[..., 4]          # 1800..3200 Hz
        openness = 0.25 + 0.65 * ctrl_up[..., 5]        # warm spectral brightness
        frication = ctrl_up[..., 6]                     # turbulent breath strength
        energy = ctrl_up[..., 7]                        # amplitude envelope

        phase_inc = 2.0 * math.pi * f0 / float(self.sample_rate)
        phase = torch.cumsum(phase_inc, dim=1)

        # Warm Rosenberg-like glottal spectral tilt (steep 1/h^2.1 roll-off eliminates metallic/ghostly buzz!)
        h_idx = self._harmonics.to(device).view(1, 1, self.n_harmonics)
        harm_freqs = f0.unsqueeze(-1) * h_idx

        bw1 = 110.0 + 70.0 * openness.unsqueeze(-1)
        bw2 = 160.0 + 95.0 * openness.unsqueeze(-1)
        bw3 = 240.0 + 110.0 * openness.unsqueeze(-1)

        g1 = 1.15 * torch.exp(-0.5 * ((harm_freqs - f1.unsqueeze(-1)) / bw1) ** 2)
        g2 = 0.55 * torch.exp(-0.5 * ((harm_freqs - f2.unsqueeze(-1)) / bw2) ** 2)
        g3 = 0.22 * torch.exp(-0.5 * ((harm_freqs - f3.unsqueeze(-1)) / bw3) ** 2)
        glottal_rolloff = 1.0 / (h_idx ** (2.15 - 0.35 * openness.unsqueeze(-1)))
        nyquist_mask = (harm_freqs < (self.sample_rate * 0.40)).to(controls.dtype)

        amps = (g1 + g2 + g3) * glottal_rolloff * nyquist_mask
        voiced_wave = (amps * torch.sin(phase.unsqueeze(-1) * h_idx)).sum(dim=-1)
        voiced_wave = voiced_wave / (amps.sum(dim=-1).clamp(min=0.8))

        # Soft band-limited breathy fricative (no harsh static hiss)
        white = torch.randn(bsz, total_samples, device=device, dtype=controls.dtype)
        highpass = white - 0.70 * F.pad(white[:, :-1], (1, 0))
        carrier = torch.sin(2.0 * math.pi * torch.cumsum(f2 / float(self.sample_rate), dim=1))
        unvoiced_wave = 0.12 * highpass * (0.5 + 0.5 * carrier)

        raw_audio = energy * (voicing * voiced_wave + frication * unvoiced_wave)

        # Differentiable warmth low-pass smoothing kernel (removes harsh high-frequency ringing)
        lp_kernel = torch.tensor([0.10, 0.20, 0.40, 0.20, 0.10], device=device, dtype=controls.dtype).view(1, 1, 5)
        smooth_audio = F.conv1d(raw_audio.unsqueeze(1), lp_kernel, padding=2).squeeze(1)

        # Gentle 15ms fade-in/out to prevent start/end speaker clicks
        fade_n = min(240, total_samples // 4)
        if fade_n > 1:
            ramp = torch.linspace(0.0, 1.0, fade_n, device=device, dtype=controls.dtype)
            env = torch.ones(total_samples, device=device, dtype=controls.dtype)
            env[:fade_n] = ramp
            env[-fade_n:] = ramp.flip(0)
            smooth_audio = smooth_audio * env.unsqueeze(0)

        return torch.tanh(smooth_audio * 1.25)

    def acoustic_stft_loss(self, pred_wave: torch.Tensor, target_wave: torch.Tensor) -> torch.Tensor:
        """Multi-resolution STFT Log-Magnitude loss: lets the organism's Ear hear & refine its own voice."""
        min_len = min(pred_wave.shape[-1], target_wave.shape[-1])
        p = pred_wave[:, :min_len]
        t = target_wave[:, :min_len]

        loss = torch.zeros((), device=p.device, dtype=p.dtype)
        for n_fft in (256, 512):
            if min_len < n_fft:
                continue
            win = torch.hann_window(n_fft, device=p.device, dtype=p.dtype)
            sp = torch.stft(p, n_fft=n_fft, hop_length=n_fft // 4, window=win, return_complex=True).abs()
            st = torch.stft(t, n_fft=n_fft, hop_length=n_fft // 4, window=win, return_complex=True).abs()
            log_sp = torch.log(sp + 1e-5)
            log_st = torch.log(st + 1e-5)
            loss = loss + F.l1_loss(log_sp, log_st)
        return loss


def save_wav_16k(waveform: torch.Tensor, out_path: Path, sample_rate: int = 16000) -> Path:
    """Save a synthesized (S,) or (1, S) float waveform in [-1, 1] as standard 16-bit PCM WAV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = waveform.detach().cpu().float().squeeze().numpy()
    if arr.ndim == 0:
        arr = np.zeros(sample_rate // 4, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak > 1e-4:
        arr = arr / max(peak, 1.0) * 0.9
    pcm = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out_path


def play_wav_file(wav_path: Path) -> bool:
    """Play a self-synthesized .wav file through local speakers (NO external TTS engine)."""
    sys_name = platform.system()
    if sys_name == "Darwin" and shutil.which("afplay") is not None:
        try:
            subprocess.run(["afplay", str(wav_path)], check=False, timeout=15)
            return True
        except Exception:
            return False
    for player in ("aplay", "paplay", "ffplay"):
        if shutil.which(player) is not None:
            try:
                cmd = [player, "-nodisp", "-autoexit", str(wav_path)] if player == "ffplay" else [player, str(wav_path)]
                subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
                return True
            except Exception:
                return False
    return False


def load_wav_16k(wav_path: Path, max_samples: int = 16000) -> Optional[torch.Tensor]:
    """Load a real 16-bit PCM mono WAV file into a float32 tensor in [-1, 1] for audio imitation training."""
    if not wav_path.exists():
        return None
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        if sw != 2:
            return None
        pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if n_ch > 1:
            pcm = pcm.reshape(-1, n_ch).mean(axis=1)
        if pcm.size == 0:
            return None
        if pcm.size > max_samples:
            pcm = pcm[:max_samples]
        return torch.from_numpy(pcm)
    except Exception:
        return None
