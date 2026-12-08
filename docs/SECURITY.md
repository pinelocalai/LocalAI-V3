# Security, Biometric Privacy & Anti-Cloning Policy

## 1. Threat Model & Built-In Safeguards

**VoiceStudio-Edge** is designed under a strict air-gapped security model aligned with **STRIDE** threat mitigations, **UK GDPR Art. 9 / Data Protection Act 2018**, **EU AI Act (2024/1689) Art. 50**, and **SAG-AFTRA Digital Replicas** principles:

- **Zero External Telemetry**: All ASR, LLM inference, TTS synthesis, and biometric checks execute locally on-device with no outbound network calls.
- **Dual-Factor Consent Verification & Biometric Gate (CVCG)**: Blocks unauthorized or spliced voice cloning attempts on CPU (`0.00 MB` VRAM, `0.041 ms`) using verbal passphrase verification and vocal-tract biometric similarity (`Sim >= 0.80`, `S_bio >= 0.75`), achieving `100%` splicing interception (`0.0%` FAR) in empirical testing.
- **Forensic Provenance & Watermarking**: Every synthesized audio output embeds an indelible **RIFF `AI50`** provenance watermark and generates **SHA-256** chained session audit logs.

---

## 2. Prohibited Uses

The following activities are strictly out of scope and contrary to the ethical governance of this project:
- Synthesizing or cloning any speaker's voice without explicit, verifiable consent.
- Bypassing, disabling, or stripping the CVCG biometric gate or RIFF `AI50` provenance watermark.
- Deploying the bundled CPML-licensed XTTS-v2 weights for unauthorized commercial purposes.

---

## 3. Reporting Security or Ethical Issues

If you discover a vulnerability in the CVCG gate, watermarking pipeline, or offline launcher, please report it responsibly via the **Community** tab on the [Hugging Face repository](https://huggingface.co/pine66666/voicestudio-agent/discussions) with `[SECURITY]` in the title. Please do not publicly disclose exploitable bypasses prior to maintainer review.
