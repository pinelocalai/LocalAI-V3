from __future__ import annotations

import importlib.util
import platform
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]


def ok(message: str) -> None:
    print(f"[OK] {message}")


def warn(message: str) -> None:
    print(f"[WARN] {message}")


def missing(message: str) -> None:
    print(f"[MISSING] {message}")


def info(message: str) -> None:
    print(f"[INFO] {message}")


def check_python() -> None:
    print("\n=== Python ===")
    version = sys.version.split()[0]
    info(f"Python version: {version}")
    info(f"Python executable: {sys.executable}")

    major, minor = sys.version_info[:2]

    if major == 3 and minor >= 10:
        ok("Python version is suitable.")
    else:
        warn("Python 3.10 or newer is recommended.")


def check_project_files() -> None:
    print("\n=== Project Files ===")

    required_files = [
        "main.py",
        "mcp_server.py",
        "config.py",
        "requirements.txt",
        "core/model_runtime.py",
        "core/gemma_chat.py",
        "core/agent_runner.py",
        "core/chat_router.py",
        "core/mcp_server.py",
        "core/xtts_fast.py",
        "core/f5_tts_fast.py",
        "core/asr.py",
        "core/rag_store.py",
        "core/security/consent_guard.py",
        "ui/main_window.py",
        "tools/build_rag_index.py",
        "tools/download_models.py",
    ]

    for relative_path in required_files:
        path = ROOT_DIR / relative_path

        if path.exists():
            ok(f"Found {relative_path}")
        else:
            missing(f"Missing {relative_path}")


def check_directories() -> None:
    print("\n=== Directories ===")

    required_dirs = [
        "core",
        "ui",
        "tools",
        "data",
        "data/knowledge",
        "data/voices",
        "data/scripts",
        "models",
    ]

    for relative_path in required_dirs:
        path = ROOT_DIR / relative_path

        if path.exists():
            ok(f"Found {relative_path}/")
        else:
            warn(f"Missing {relative_path}/")


def check_models() -> None:
    print("\n=== Model Files ===")

    models_dir = ROOT_DIR / "models"
    gguf_files = list(models_dir.glob("*.gguf")) if models_dir.exists() else []

    if gguf_files:
        for path in gguf_files:
            size_gb = path.stat().st_size / (1024 ** 3)
            ok(f"Found models/{path.name} ({size_gb:.2f} GB)")
    else:
        missing("No .gguf model found in models/")
        info("Run: python tools/download_models.py to download llama-3.2-3b-instruct-q4_k_m.gguf automatically.")


def check_runtime_data() -> None:
    print("\n=== Runtime Data ===")

    reference_path = ROOT_DIR / "data" / "reference.wav"

    if reference_path.exists():
        ok("Found data/reference.wav")
    else:
        warn("Missing data/reference.wav")
        info("XTTS voice cloning needs a clean reference.wav file.")

    voices_dir = ROOT_DIR / "data" / "voices"
    if voices_dir.exists():
        wavs = list(voices_dir.glob("*.wav"))
        ok(f"Found {len(wavs)} studio character voice preset(s) in data/voices/")

    rag_index_path = ROOT_DIR / "data" / "rag" / "rag_index.pkl"

    if rag_index_path.exists():
        ok("Found data/rag/rag_index.pkl")
    else:
        warn("RAG index not found.")
        info("Run: .\\.venv\\Scripts\\python.exe .\\tools\\build_rag_index.py")

    knowledge_dir = ROOT_DIR / "data" / "knowledge"

    if knowledge_dir.exists():
        files = [p for p in knowledge_dir.rglob("*") if p.is_file()]
        ok(f"Knowledge folder exists with {len(files)} file(s).")
    else:
        warn("Knowledge folder not found.")


def module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def check_dependencies() -> None:
    print("\n=== Python Dependencies ===")

    modules = [
        ("PySide6", "PySide6"),
        ("llama_cpp", "llama-cpp-python"),
        ("torch", "torch"),
        ("TTS", "TTS"),
        ("faster_whisper", "faster-whisper"),
        ("sounddevice", "sounddevice"),
        ("numpy", "numpy"),
        ("sklearn", "scikit-learn"),
    ]

    for module_name, package_name in modules:
        if module_available(module_name):
            ok(f"{package_name} is installed.")
        else:
            missing(f"{package_name} is not installed.")


def check_cuda() -> None:
    print("\n=== CUDA / GPU ===")

    if not module_available("torch"):
        warn("torch is not installed, so CUDA cannot be checked.")
        return

    try:
        import torch

        info(f"torch version: {torch.__version__}")

        if torch.cuda.is_available():
            ok("CUDA is available.")
            device_count = torch.cuda.device_count()
            info(f"CUDA device count: {device_count}")

            for index in range(device_count):
                name = torch.cuda.get_device_name(index)
                props = torch.cuda.get_device_properties(index)
                vram_gb = props.total_memory / (1024 ** 3)
                info(f"GPU {index}: {name} | VRAM: {vram_gb:.2f} GB")

                if vram_gb >= 7.5:
                    ok("This GPU is suitable for Standard 8 GB Edge Mode.")
                elif vram_gb >= 6:
                    warn("This GPU can run Minimum Mode.")
                else:
                    warn("VRAM is limited for concurrent LLM + TTS execution.")
        else:
            warn("CUDA is not available. CPU fallback will be slower.")

    except Exception as exc:
        warn(f"CUDA check failed: {exc}")


def main() -> int:
    print("VoiceStudio-Edge (LocalAI_V3) System Check")
    print("==========================================")
    info(f"Project root: {ROOT_DIR}")
    info(f"Operating system: {platform.platform()}")

    check_python()
    check_project_files()
    check_directories()
    check_models()
    check_runtime_data()
    check_dependencies()
    check_cuda()

    print("\nSystem check completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
