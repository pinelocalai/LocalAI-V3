from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
DEFAULT_MODEL_NAME = "llama-3.2-3b-instruct-q4_k_m.gguf"
HF_REPO_ID = "hugging-quants/Llama-3.2-3B-Instruct-Q4_K_M-GGUF"


def ensure_gguf_model() -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = MODELS_DIR / DEFAULT_MODEL_NAME

    if target_path.exists() and target_path.stat().st_size > 100_000_000:
        size_gb = target_path.stat().st_size / (1024 ** 3)
        print(f"[OK] Pre-packaged GGUF model detected: {target_path.name} ({size_gb:.2f} GB)")
        return target_path

    existing_ggufs = [
        p for p in MODELS_DIR.glob("*.gguf") if p.stat().st_size > 100_000_000
    ]
    if existing_ggufs:
        chosen = existing_ggufs[0]
        size_gb = chosen.stat().st_size / (1024 ** 3)
        print(f"[OK] Existing GGUF model detected: {chosen.name} ({size_gb:.2f} GB)")
        return chosen

    print(f"[INFO] Downloading {DEFAULT_MODEL_NAME} from Hugging Face ({HF_REPO_ID})...")
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=DEFAULT_MODEL_NAME,
            local_dir=str(MODELS_DIR),
        )
        print(f"[OK] Model downloaded successfully to: {downloaded}")
        return Path(downloaded)
    except Exception as exc:
        print(f"[WARN] Automatic model download failed: {exc}")
        print(
            f"[INFO] Please place a GGUF model file (e.g., {DEFAULT_MODEL_NAME}) into {MODELS_DIR}"
        )
        return target_path


if __name__ == "__main__":
    ensure_gguf_model()
    sys.exit(0)
