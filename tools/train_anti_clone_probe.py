"""
tools/train_anti_clone_probe.py
Trains a lightweight L2-regularized Domain-Adapted Vocoder Probe on top of
Wav2Vec2-Base Layer-0 7-Layer 1D-CNN acoustic features (512-dim -> mean+std 1024-dim).

Why Layer-0 CNN (instead of Layer-12 Transformer):
- Layer-12 encodes phonetic/speaker identity (prone to speaker overfitting).
- Layer-0 CNN operates directly on raw 16kHz waveforms (20ms stride), isolating
  low-level neural vocoder texture (XTTS-v2 HiFi-GAN / F5-TTS Vocos upsampling artifacts)
  independent of speaker gender or language.

Saves pure NumPy weights (~16 KB) to: models/anti_clone_xtts_probe.npz
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import List, Tuple

import librosa
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

BACKBONE_REPO = "mo-thecreator/Deepfake-audio-detection"
OUT_WEIGHTS = ROOT_DIR / "models" / "anti_clone_xtts_probe.npz"


def extract_cnn_embedding(fe, model, y_16k: np.ndarray) -> np.ndarray:
    """Extract 1024-dim (mean + std pooled) Wav2Vec2 Layer-0 1D-CNN acoustic feature vector."""
    inputs = fe(y_16k, sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        c = model.wav2vec2.feature_extractor(inputs.input_values)[0].cpu().numpy()  # (512, T)
    return np.concatenate([np.mean(c, axis=1), np.std(c, axis=1)], axis=0).astype(np.float32)


def augment_real(y: np.ndarray, sr: int = 16000) -> List[np.ndarray]:
    """Generate realistic mic/gain/noise variants of real speech."""
    rng = np.random.default_rng(42)
    outs = [y, np.clip(y * 0.72, -1.0, 1.0)]
    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-8)
    outs.append(np.clip(y + rng.normal(0, rms * 0.02, size=len(y)).astype(np.float32), -1.0, 1.0))
    return outs


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 6.0, lr: float = 0.12, steps: int = 500) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0) + 1e-6
    Xn = (X - mu) / sigma

    n, d = Xn.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0

    n_pos = max(1.0, float(np.sum(y == 1)))
    n_neg = max(1.0, float(np.sum(y == 0)))
    sample_w = np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))

    for _ in range(steps):
        z = np.clip(Xn @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y) * sample_w
        grad_w = (Xn.T @ err) / n + (l2 / n) * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b

    return w.astype(np.float32), float(b), mu.astype(np.float32), sigma.astype(np.float32)


def main() -> None:
    t0 = time.perf_counter()
    print(f"[TrainCNNProbe] Loading backbone: {BACKBONE_REPO} ...", flush=True)
    fe = AutoFeatureExtractor.from_pretrained(BACKBONE_REPO)
    model = AutoModelForAudioClassification.from_pretrained(BACKBONE_REPO)
    model.eval()

    # Strictly TRUE human microphone recordings only (yaoyao.wav is AI-cloned!)
    real_files = [
        p for p in [
            ROOT_DIR / "data" / "reference.wav",
            ROOT_DIR / "data" / "temp" / "question_auto.wav",
        ]
        if p.exists()
    ]

    # Diverse multi-speaker XTTS-v2 & F5-TTS training set (balanced across speakers)
    ai_train_files = [
        p for p in [
            ROOT_DIR / "output" / "peaky blinders" / "peaky blinders.wav",
            ROOT_DIR / "output" / "peaky blinders" / "test_john_shelby.wav",
            ROOT_DIR / "output" / "peaky blinders" / "test_polly_gray.wav",
            ROOT_DIR / "output" / "peaky blinders" / "verify_alfie_solomons.wav",
            ROOT_DIR / "output" / "peaky blinders" / "verify_john_shelby.wav",
            ROOT_DIR / "output" / "rehearsals" / "godfather_audition_scene_line_002_neutral.wav",
            ROOT_DIR / "output" / "rehearsals" / "peaky_blinders_birmingham_1919_line_002_whisper.wav",
            ROOT_DIR / "output" / "rehearsals" / "shakespeare_sonnet_18_line_002_neutral.wav",
            ROOT_DIR / "output" / "rehearsals" / "shakespeare_sonnet_18_line_004_sorrow.wav",
            ROOT_DIR / "data" / "output_takes" / "direct_take_1790777854.wav",
            ROOT_DIR / "data" / "output_takes" / "e2e_f5_direct.wav",
            ROOT_DIR / "data" / "output_takes" / "e2e_f5_intense.wav",
            ROOT_DIR / "data" / "output_takes" / "take_001.wav",
            ROOT_DIR / "data" / "output.wav",
        ]
        if p.exists()
    ]

    # Strictly unseen holdout AI-cloned files (including yaoyao.wav!)
    ai_holdout_files = [
        p for p in [
            ROOT_DIR / "data" / "voices" / "yaoyao.wav",
            ROOT_DIR / "output" / "peaky blinders" / "tommy.wav",
            ROOT_DIR / "output" / "peaky blinders" / "verify_polly_gray.wav",
            ROOT_DIR / "output" / "tom sonnet18" / "take_014.wav",
            ROOT_DIR / "output" / "direct_take_1791980059.wav",
        ]
        if p.exists()
    ]

    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    for p in real_files:
        y_raw, _ = librosa.load(str(p), sr=16000, mono=True, duration=12.0)
        for aug in augment_real(y_raw, 16000):
            # Full clip + sub-windows
            X_list.append(extract_cnn_embedding(fe, model, aug[: 16000 * 6]))
            y_list.append(0)
            if len(aug) > 16000 * 5:
                X_list.append(extract_cnn_embedding(fe, model, aug[16000 * 2 : 16000 * 8]))
                y_list.append(0)

    for p in ai_train_files:
        y_raw, _ = librosa.load(str(p), sr=16000, mono=True, duration=8.0)
        X_list.append(extract_cnn_embedding(fe, model, y_raw[: 16000 * 6]))
        y_list.append(1)

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.float64)
    print(f"[TrainCNNProbe] Dataset: X={X.shape} (real={int(np.sum(y==0))}, ai={int(np.sum(y==1))})", flush=True)

    w, b, mu, sigma = fit_logistic_l2(X, y, l2=6.0, lr=0.12, steps=500)

    print("\n[TrainCNNProbe] Holdout & Verification Evaluation:", flush=True)
    for p in real_files:
        y_raw, _ = librosa.load(str(p), sr=16000, mono=True, duration=6.0)
        emb = extract_cnn_embedding(fe, model, y_raw)
        prob = 1.0 / (1.0 + np.exp(-float(((emb - mu) / sigma) @ w + b)))
        print(f"  [REAL          ] {p.name:30s} -> CNN Probe AI = {prob*100:6.2f}%", flush=True)

    for p in ai_holdout_files:
        y_raw, _ = librosa.load(str(p), sr=16000, mono=True, duration=6.0)
        emb = extract_cnn_embedding(fe, model, y_raw)
        prob = 1.0 / (1.0 + np.exp(-float(((emb - mu) / sigma) @ w + b)))
        print(f"  [UNSEEN XTTS AI] {p.name:30s} -> CNN Probe AI = {prob*100:6.2f}%", flush=True)

    OUT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(OUT_WEIGHTS),
        w=w,
        b=np.array([b], dtype=np.float32),
        mu=mu,
        sigma=sigma,
        layer=np.array(["wav2vec2_cnn_layer0"]),
        backbone=np.array([BACKBONE_REPO]),
    )
    print(f"\n[TrainCNNProbe] Saved Layer-0 CNN probe to {OUT_WEIGHTS} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
