---
paths:
  - "stt.py"
  - "tts.py"
  - "voiceprint.py"
  - "onnx_gpu.py"
  - "requirements.txt"
  - "constraints.txt"
---

# Speech models and the GPU

## Files

- `stt.py`: Parakeet TDT 0.6B v3 through onnx-asr, on CUDA, its preprocessor too (AD-123)
- `tts.py`: Phonon 40M French (Gradium), voice Noémie, on the CPU (AD-103): 48 kHz mono FLAC through ffmpeg (the Voice PE decodes no WAV), streamed to the satellite while it is made (`/tts/stream/`, AD-104), a file for the web app. The model, gated on Hugging Face, downloads once into its cache
- `voiceprint.py`: 3D-Speaker's CAM++ (28 MB, Apache-2.0, downloaded once into Hugging Face's cache), on the CPU, ~35 ms for 4 s: a recording's voice as a vector, its Kaldi filterbank made in NumPy; two recordings' vectors alike under 0.4 are two people (AD-134), told only from 0.5 s of speech (AD-141). Without the model, no voice is told and nothing else changes
- `onnx_gpu.py`: ONNX Runtime on the GPU shared with Ollama: one thread for the STT's runs, CUDA arenas that give their memory back after each run (AD-053), the CPU when CUDA fails (AD-055)
- `requirements.txt` / `constraints.txt`: The dependencies, the STT's `onnxruntime-gpu` and CUDA 13 libraries included, never the CPU `onnxruntime` (AD-122); the versions charras runs

## Design

- **GPU memory**: the server shares charras's top 16 GB card with Ollama, which keeps ~10.7 GB of it (`LLAMA_ARG_SWA_FULL=1`; the registry's 12B with its MTP draft, its projector on the CPU by `LLAMA_ARG_NO_MMPROJ_OFFLOAD=1`, AD-098; other GPU jobs go to the bottom card, home-infra `charras/SETUP.md` §23). The STT runs on one thread (`onnx_gpu.run`), and the arenas of Parakeet's encoder and of its preprocessor, on CUDA too (AD-123), shrink after each run: the voice server stays at ~3.1 GB; the TTS takes none of it, on the CPU (AD-103). Left to grow, the arenas (Kokoro's then too) reached 7.2 GB and the card ran out (AD-053). A Parakeet that finds no room at startup loads on the CPU (5× slower) with an ERROR in the log and `degraded` in `/health`, and the server tries CUDA again every minute between requests (AD-055).
