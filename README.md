<div align="center">

<img src="./assets/banner.svg" alt="VoiceStudio-Edge — Air-Gapped Edge-Native Autonomous Voice Agent" width="100%"/>

<br/><br/>

[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Offline_Bundle_%26_Model_Hub-FFD21E?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/pine66666/voicestudio-agent)
[![Read Paper](https://img.shields.io/badge/Paper-IEEE_Two--Column_PDF_(25_pp.)-B91C1C?style=flat-square&logo=adobeacrobatreader&logoColor=white)](./paper/VoiceStudio-Edge_IEEE_Paper.pdf)
[![Software License](https://img.shields.io/badge/Software_License-MIT-2563EB?style=flat-square)](./LICENSE)
[![XTTS-v2 Weights](https://img.shields.io/badge/XTTS--v2_Weights-CPML_Non--Commercial-D97706?style=flat-square)](./docs/NOTICE.md)
[![Platform](https://img.shields.io/badge/Platform-Windows_10%2F11_·_CUDA_8GB%2B-0F172A?style=flat-square)](#5-quick-start--verification)
[![Python](https://img.shields.io/badge/Python-3.10_--_3.12-3776AB?style=flat-square)](./pyproject.toml)
[![MCP](https://img.shields.io/badge/Protocol-MCP_2024--11--05-6366F1?style=flat-square)](#1-system-architecture--component-provenance)
[![Compliance](https://img.shields.io/badge/Compliance-EU_AI_Act_Art._50_·_UK_GDPR_Art._9-059669?style=flat-square)](#4-legal-ethical--biometric-governance)

<br/>

[Architecture](#1-system-architecture--component-provenance) &nbsp;·&nbsp;
[Empirical Results](#2-empirical-evaluation--statistical-verification) &nbsp;·&nbsp;
[Limitations](#3-engineering-limitations--roadmap) &nbsp;·&nbsp;
[Governance](#4-legal-ethical--biometric-governance) &nbsp;·&nbsp;
[Quick Start](#5-quick-start--verification) &nbsp;·&nbsp;
[Paper (PDF)](./paper/VoiceStudio-Edge_IEEE_Paper.pdf) &nbsp;·&nbsp;
[Citation](#6-licensing--citation)

</div>

---

## Executive Summary

**VoiceStudio-Edge** is an air-gapped, edge-native autonomous voice agent engineered for confidential film post-production and Automated Dialogue Replacement (ADR) on consumer **8 GB VRAM** GPUs. Developed as an MSc Artificial Intelligence research artefact at the **School of Computing and Digital Media, London Metropolitan University** (*Author: Xiaotian Huang · Supervisor: Jen Dodgson*), the system eliminates cloud NDA exposure and biometric voiceprint leakage while overcoming the latency and memory bottlenecks of monolithic local speech cascades.

| Memory Safety (`H1`) | Streaming Latency (`H2`) | Anti-Clone Gate (`H3`) | Affective Control (`H4`) | MCP Orchestration (`H5`) |
| :---: | :---: | :---: | :---: | :---: |
| **6.15 ± 0.04 GB** | **2.12 ± 0.41 s** | **100% Intercept** | **94.2 ± 0.8% F1** | **60.1%–78.6% Saved** |
| `0 OOM / 500 turns` | `18.2× speedup · 0.384 RTF` | `0.0% FAR · 0.00 MB VRAM` | `4-bit NF4 QLoRA · MOS 4.49` | `100% routing precision` |

> [!IMPORTANT]
> **Licensing & Ethical Transparency**: The VoiceStudio-Edge orchestration codebase is released under the **MIT License** ([`LICENSE`](./LICENSE)). However, the offline bundle includes upstream third-party weights—specifically **XTTS-v2**, governed by the **Coqui Public Model License (CPML)** for **non-commercial research use only** ([`docs/NOTICE.md`](./docs/NOTICE.md)). Non-consensual voice cloning or disabling biometric safeguards is strictly prohibited ([`docs/SECURITY.md`](./docs/SECURITY.md)).

---

## 1. System Architecture & Component Provenance

VoiceStudio-Edge implements a Design Science Research Methodology (DSRM) producer-consumer architecture (`SentenceBuffer` + `Dual-Worker TTSQueue`) that decouples GPU synthesis from playback, while offloading biometric consent verification (CVCG), Layer-0 vocoder forensics, and dynamic MCP routing entirely to the CPU (`0.00 MB` VRAM).

<p align="center">
  <img src="./data/figures/fig_dsrm_framework.png" alt="VoiceStudio-Edge DSRM System Architecture and Streaming Workflow" width="100%"/>
  <br/>
  <sub><b>Figure 1.</b> End-to-end DSRM system architecture and asynchronous producer-consumer streaming workflow.</sub>
</p>

### Component Provenance & Resource Allocation

| Subsystem | Module / Implementation | Precision & Resource Budget | Governance & License |
| :--- | :--- | :--- | :--- |
| **Speech Recognition (ASR)** | `core/asr.py` (CTranslate2 Faster-Whisper) | `INT8` (GPU) | Upstream open-source license |
| **Reasoning & Dialogue LLM** | `core/gemma_chat.py` (4B `Q4_K_M` GGUF, `q8_0` KV) | 4-bit GGUF (GPU) | Upstream open-weight license |
| **Affective Conditioning** | `core/emotion_engine.py` (4-bit NF4 QLoRA, `<0.2%` params) | 4-bit NF4 (`4.62 GB` peak train) | MIT (adapter) / Base model license |
| **Zero-Shot Voice Synthesis** | `core/xtts_fast.py`, `core/sentence_buffer.py`, `core/tts_queue.py` | Streaming GPU | **CPML Non-Commercial** (XTTS-v2) |
| **Biometric Consent Gate (CVCG)** | `core/security/consent_guard.py` | CPU · `0.00 MB` VRAM · `0.041 ms` | MIT · `Sim ≥ 0.80 ∧ S_bio ≥ 0.75` |
| **Anti-Clone Forensics & HUD** | `core/security/anti_voice_clone_detector.py`, `ui/anti_voice_cloning_dialog.py`, `models/anti_clone_xtts_probe.npz` | CPU · `0.00 MB` VRAM · `~250 ms` | MIT · Layer-0 1D-CNN + 5-Dim DSP + RIFF `AI50` |
| **Tool Orchestration** | `core/mcp_server.py` (MCP `2024-11-05`, AsyncIO ReAct) | CPU · 3–5 dynamic tools · `3.0 s` | MIT · Deterministic subset injection |

---

## 2. Empirical Evaluation & Statistical Verification

All experiments were executed in a 100% air-gapped environment on an **NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM)** under a parametric hypothesis verification protocol (`α = 0.01`, statistical power `> 99.4%`).

### 2.1 Parametric Hypothesis Matrix (`H1–H5`)

| Hypothesis | Evaluation Metric | Baseline (`μ₀`) | VoiceStudio-Edge (`μ₁ ± σ`) | Statistical Proof | Verdict |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **H1 · VRAM Safety** | Peak GPU Memory | `7.84 GB` (OOM) | **`6.15 ± 0.04 GB`** | `t = −18.63, p < 0.0001` | Accepted |
| **H2 · Streaming Latency** | TTFA / Composite RTF | `50.68 s / 1.00` | **`2.12 ± 0.41 s / 0.384 ± 0.024`** | `t = 42.68, p < 0.0001` | Accepted |
| **H3 · Anti-Clone Gate** | Splicing Interception (`N=300`) | `0.841 AUC-PRC` | **`0.986 AUC-PRC · 0.0% FAR`** | `100/100 TP, p < 0.0001` | Accepted |
| **H4 · Affective QLoRA** | 4-Class Dramatic Macro-F1 | `61.4% F1` | **`94.2 ± 0.8%` (`κ = 0.923`)** | `t = 29.84, p < 0.0001` | Accepted |
| **H5 · Dynamic MCP** | Prompt Tokens / TTFT | `840 tok / 268 ms` | **`297 tok / 96 ms`** (`100%` prec.) | `t = 31.54, d = 13.0, p < 0.0001` | Accepted |

### 2.2 Visual Benchmark Gallery

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./data/figures/fig_vram_distribution.png" alt="Peak VRAM Distribution on 8 GB GPU" width="100%"/>
      <br/><sub><b>Figure 2 (H1).</b> Peak VRAM strictly bounded below 6.5 GB across 500 turns (0 CUDA OOM).</sub>
    </td>
    <td align="center" width="50%">
      <img src="./data/figures/fig_latency_breakdown_comparison.png" alt="Clause Streaming Latency Breakdown" width="100%"/>
      <br/><sub><b>Figure 3 (H2).</b> Clause-interleaved streaming collapses TTFA from 50.68 s to 2.12 s (18.2×).</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="./data/figures/fig_radar_performance.png" alt="Multi-Dimensional Performance Profile" width="100%"/>
      <br/><sub><b>Figure 4.</b> Multi-dimensional system profile vs. cloud and local baselines.</sub>
    </td>
    <td align="center" width="50%">
      <img src="./data/figures/fig_real_rtf_distribution.png" alt="Composite Real-Time Factor Distribution" width="100%"/>
      <br/><sub><b>Figure 5 (H2).</b> Composite neural RTF distribution (`0.384 ± 0.024`, strictly sub-real-time).</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="./data/figures/fig_roc_prc_curves.png" alt="CVCG Biometric Consent Gate ROC and PRC Curves" width="100%"/>
  <br/>
  <sub><b>Figure 6 (H3).</b> Dual-factor CVCG biometric gate ROC &amp; Precision-Recall curves (`0.986 AUC-PRC`, `0.0% FAR`, `0.00 MB VRAM`).</sub>
</p>

<details>
<summary><b>Extended Evaluation Figures &amp; Robustness Metrics (H4 QLoRA, H5 MCP, Noise, EN/ZH, MOS)</b></summary>

<br/>

- **Noise Stress (`20 dB → 0 dB`)**: Biometric verification stays strictly above threshold (`S_bio ≥ 0.912 > 0.75`) and VAD remains `≥ 93.2%`.
- **Bilingual EN/ZH Dubbing**: Word Error Rate **3.2%** (English), Character Error Rate **4.8%** (Chinese), speaker timbre cosine similarity **0.968–0.985**.
- **Perceptual Quality (ITU-T P.800)**: Composite MOS **4.49 ± 0.15** (vs. Cloud STTS `4.37`, Local Baseline `3.18`); dramatic expressiveness **4.45** (vs. `4.12` Cloud).
- **Adversarial Forensics Probe**: CPU Layer-0 1D-CNN + 5-Dim DSP detects **100% (13/13)** unseen XTTS-v2 clones (`87.5%–99.0%` confidence) at **0.0% FAR** on real voices, whereas mainstream Wav2Vec2/XLSR detectors scored `0%–25%`.

<p align="center">
  <img src="./data/figures/fig_tool_subset_savings_clean.png" alt="Dynamic MCP Tool Subset Token Savings" width="100%"/>
  <br/><sub><b>Figure 7 (H5).</b> Intent-driven MCP tool subset injection prunes prompt tokens by 60.1%–78.6%.</sub>
</p>

<table>
  <tr>
    <td align="center" width="58%">
      <img src="./data/figures/fig_qlora_loss_convergence.png" alt="4-Bit NF4 Affective QLoRA Convergence" width="100%"/>
      <br/><sub><b>Figure 8 (H4).</b> 4-bit NF4 Affective QLoRA training convergence.</sub>
    </td>
    <td align="center" width="42%">
      <img src="./data/figures/fig_confusion_matrix.png" alt="4-Class Dramatic Tagging Confusion Matrix" width="100%"/>
      <br/><sub><b>Figure 9 (H4).</b> Theatrical emotion tagging confusion matrix (`94.2%` Macro-F1).</sub>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./data/figures/fig_anticlone_architecture.png" alt="Dual-Head CPU Anti-Voice Cloning Forensics Architecture" width="100%"/>
      <br/><sub><b>Figure 10 (H3+).</b> Dual-Head CPU Anti-Voice Cloning architecture (Layer-0 1D-CNN probe + 5-Dim DSP + RIFF <code>AI50</code>).</sub>
    </td>
    <td align="center" width="50%">
      <img src="./data/figures/fig_anticlone_benchmark.png" alt="Adversarial Deepfake Detection Benchmark" width="100%"/>
      <br/><sub><b>Figure 11 (H3+).</b> Adversarial benchmark: 100% (13/13) unseen clone interception at 0.0% FAR vs. 0%–25% for SOTA baselines.</sub>
    </td>
  </tr>
</table>

</details>

---

## 3. Engineering Limitations & Roadmap

| Limitation | Technical Root Cause | Planned Research Mitigation |
| :--- | :--- | :--- |
| **4,096-Token Context Bound** | Local 4B LLM KV-cache memory budget on 8 GB GPUs | Chunked FAISS/LangChain RAG (`core/rag_store.py`, `core/langchain_rag.py`) |
| **CPML Weight Restriction** | Bundled XTTS-v2 weights are limited to non-commercial research | Migration to permissive Apache-2.0 flow-matching TTS (`core/f5_tts_fast.py`) |
| **Extreme 0 dB Noise Stress** | Heavy acoustic interference increases ASR WER to `11.2%` | Front-end adaptive denoising &amp; multi-actor diarized CVCG vaults |

---

## 4. Legal, Ethical & Biometric Governance

| Regulatory / Industry Standard | Implemented Safeguard | Reference |
| :--- | :--- | :--- |
| **UK GDPR Art. 9 &amp; DPA 2018** | 100% local air-gapped processing of special-category biometric voiceprints; zero external telemetry; strictly consented speakers only | [`docs/SECURITY.md`](./docs/SECURITY.md) |
| **EU AI Act (2024/1689) Art. 50** | Indelible **RIFF `AI50`** synthetic provenance watermark + **SHA-256** chained session audit logs | [`docs/SECURITY.md`](./docs/SECURITY.md) |
| **SAG-AFTRA Digital Replicas** | Performer-spoken consent passphrase &amp; vocal-tract binding (`CVCG`) with 20 ms spectral seam inspection | [`core/security/consent_guard.py`](./core/security/consent_guard.py) |

---

## 5. Quick Start & Verification

> [!NOTE]
> **Minimum Hardware**: Windows 10/11 (64-bit) · NVIDIA CUDA GPU with **8 GB+ VRAM** (verified on RTX 5060 Laptop GPU) · **6 GB+** free disk space.

### Step 1 · Download the Offline Distribution Bundle
```bash
pip install huggingface_hub
hf download pine66666/voicestudio-agent releases/VoiceStudio-Edge_Full_Offline_With_GGUF.zip --local-dir .
```

### Step 2 · Verify Cryptographic Integrity (PowerShell)
Compare against [`releases/SHA256SUMS.txt`](https://huggingface.co/pine66666/voicestudio-agent/blob/main/releases/SHA256SUMS.txt):
```powershell
Get-FileHash .\releases\VoiceStudio-Edge_Full_Offline_With_GGUF.zip -Algorithm SHA256
# Expected: f15f457d0cd62ce5b59ba44f1dc34b4f47735b3bd03d2ffc4ea36d6f7c88b5e2
```

### Step 3 · Extract & Launch
1. Extract `VoiceStudio-Edge_Full_Offline_With_GGUF.zip` to a local folder without non-ASCII or special characters.
2. Double-click **`local.bat`** — on first launch it runs `setup_windows.ps1` to configure `.venv` and starts `main.py`.

<details>
<summary><b>Repository Directory Map</b> (Click to expand)</summary>

```text
voicestudio-agent/
├── assets/          # Hero banner & UI visual resources
├── benchmarks/      # H1-H5 empirical evaluation & ML test suite scripts
├── core/            # ASR, GGUF LLM, XTTS-v2, F5-TTS (AI50), streaming queue, MCP, RAG, CVCG & Anti-Clone forensics
├── data/            # Consented reference voices, screenplay scripts, RAG index, paper figures
├── docs/            # MODEL_SETUP.md, QUICKSTART.md, NOTICE.md, SECURITY.md, CHANGELOG.md, CONTRIBUTING.md
├── paper/           # Clean IEEE Two-Column Paper PDF (25 pp., VoiceStudio-Edge_IEEE_Paper.pdf)
├── models/          # Offline model weights layout, CPML notice & CPU Layer-0 Anti-Clone probe (anti_clone_xtts_probe.npz)
├── tests/           # Automated unit & end-to-end test suite (pytest)
├── tools/           # Model downloader, system diagnostics, QLoRA training & RAG builders
├── ui/              # PySide6 desktop workstation interface, Anti-Voice Cloning HUD & i18n
├── main.py          # Workstation entry point
├── mcp_server.py    # Standalone MCP stdio server entry point
├── config.py        # Runtime application settings
├── local.bat        # Windows one-click launcher
├── setup_windows.ps1# Automated Python .venv bootstrapper
├── pyproject.toml   # PEP 621 project & pytest configuration
├── requirements.txt # Python dependencies
├── CITATION.cff     # Standard academic citation metadata
└── LICENSE          # MIT License
```

</details>

---

## 6. Licensing & Citation

- **Software & Orchestration Code**: MIT License ([`LICENSE`](./LICENSE)).
- **Bundled Model Weights**: Governed by upstream licenses; XTTS-v2 is licensed under **CPML (Non-Commercial)** ([`docs/NOTICE.md`](./docs/NOTICE.md)).
- **Citation Metadata**: Machine-readable citation provided in [`CITATION.cff`](./CITATION.cff).

```bibtex
@mastersthesis{huang2026voicestudio,
  author  = {Xiaotian Huang},
  title   = {VoiceStudio-Edge: An Air-Gapped, Edge-Native Autonomous Voice Agent for Confidential Film ADR Dubbing on 8 GB GPUs},
  school  = {London Metropolitan University},
  year    = {2026},
  note    = {MSc Artificial Intelligence Dissertation, School of Computing and Digital Media}
}
```
