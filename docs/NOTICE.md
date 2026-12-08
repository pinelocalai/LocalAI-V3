# Third-Party Notices and Model Provenance

This repository distributes **VoiceStudio-Edge**, an MSc Artificial Intelligence research artefact developed at London Metropolitan University. To maintain full licensing transparency, this document distinguishes between the orchestration software and the bundled third-party model weights.

---

## 1. Original Software & Orchestration Code
- **Component**: VoiceStudio-Edge orchestration pipeline, Producer-Consumer streaming scheduler (`SentenceBuffer` + `Dual-Worker TTSQueue`), CPU-side CVCG biometric gate, Layer-0 1D-CNN forensics probe, RIFF `AI50` watermarking module, and MCP tool-routing layer.
- **License**: **MIT License** (see [`LICENSE`](./LICENSE)).
- **Copyright**: Copyright (c) 2026 Xiaotian Huang.

---

## 2. Bundled Upstream Models & Weights

The offline distribution archive (`VoiceStudio-Edge_Full_Offline_With_GGUF.zip`) bundles quantized and pre-trained third-party weights. Each upstream component remains governed by its respective original license:

| Component | Format / Precision | Upstream License / Constraint | Notes |
| :--- | :--- | :--- | :--- |
| **XTTS-v2 (Coqui TTS)** | Neural TTS Weights | **Coqui Public Model License (CPML)** | **Non-commercial research use only** unless separately licensed from the rights holder. |
| **4B Dialogue LLM** | `Q4` GGUF (`q8_0` KV cache) | Upstream open-weight model license | Subject to the base model's original distribution terms. |
| **Affective QLoRA Adapter** | 4-bit NF4 Adapter (< 0.2% weights) | MIT (adapter weights) / Base model license | Trained for 4-class theatrical prosody conditioning. |
| **Speech Recognition (ASR)** | `INT8` Quantized Weights | Upstream open-source ASR license | Used strictly locally for air-gapped transcription. |

---

## 3. Compliance Responsibility
Users downloading or redistributing `VoiceStudio-Edge_Full_Offline_With_GGUF.zip` are solely responsible for complying with the **CPML** non-commercial restriction on XTTS-v2 and all applicable upstream model licenses. For commercial deployment, migrating the vocoder subsystem to a permissive Apache-2.0 flow-matching TTS model (e.g., F5-TTS) is recommended.
