"""Whose voice a recording is, as CAM++'s speaker embedding (AD-134): a follow-up in another voice than its
conversation's request may be the room talking, which the model is told."""

import logging
from typing import Optional

import numpy as np

import onnx_gpu

logger = logging.getLogger(__name__)

# 3D-Speaker's CAM++ (Apache-2.0), Chinese and English, as sherpa-onnx exported it: 28 MB, ~35 ms for 4 s on the CPU
_REPO, _REVISION = "csukuangfj/speaker-embedding-models", "7829dca2f727a909e19d85983779c16db91a8f98"
_FILE = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
RATE = 16000
# Kaldi's fbank, as the model was trained on: 25 ms frames every 10 ms, 80 mel bins from 20 Hz
_FRAME, _SHIFT, _FFT, _BINS, _LOW = 400, 160, 512, 80, 20.0
_SHORTEST = RATE // 2  # under half a second, no voice to tell
# Seconds of speech under which no voice is told: the same person's 0.2 s fell under SAME 7 times in 10 (AD-141)
LEAST_SPEECH = 0.5
# How alike two recordings' voices are (`alike`): from this up, the same person's
SAME = 0.4


def _mel(hz):
    return 1127.0 * np.log(1.0 + np.asarray(hz) / 700.0)


def _mel_filters() -> np.ndarray:
    """Kaldi's triangles, even in mel between 20 Hz and Nyquist: (FFT bins, mel bins)."""
    edges = np.linspace(_mel(_LOW), _mel(RATE / 2), _BINS + 2)
    mels = _mel(np.arange(_FFT // 2 + 1) * RATE / _FFT)[:, None]
    left, center, right = edges[:-2], edges[1:-1], edges[2:]
    return np.maximum(0.0, np.minimum((mels - left) / (center - left), (right - mels) / (right - center)))


_FILTERS = _mel_filters()
_WINDOW = np.hanning(_FRAME) ** 0.85  # Kaldi's « povey »
_FLOOR = np.finfo(np.float32).eps


def fbank(samples: np.ndarray) -> np.ndarray:
    """Kaldi's log mel filterbank of 16 kHz samples, its mean over time taken off: (frames, 80)."""
    count = 1 + (len(samples) - _FRAME) // _SHIFT
    index = np.arange(_FRAME)[None, :] + _SHIFT * np.arange(count)[:, None]
    frames = samples[index].astype(np.float64)
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 1 - 0.97
    power = np.abs(np.fft.rfft(frames * _WINDOW, _FFT)) ** 2
    features = np.log(np.maximum(power @ _FILTERS, _FLOOR))
    return (features - features.mean(axis=0)).astype(np.float32)


def alike(a: np.ndarray, b: np.ndarray) -> float:
    """How alike two voiceprints are: 1 the same recording, around 0 two people."""
    return round(float(a @ b), 2)


class Voiceprints:
    """CAM++ on the CPU. Without its model (no network at the first start), no voice is told and nothing else
    changes."""

    def __init__(self):
        self.session = None

    def load(self) -> None:
        import onnxruntime
        from huggingface_hub import hf_hub_download

        try:
            path = hf_hub_download(_REPO, _FILE, revision=_REVISION)
            kwargs = onnx_gpu.session_kwargs(gpu=False)
            kwargs["sess_options"].intra_op_num_threads = 2
            self.session = onnxruntime.InferenceSession(path, **kwargs)
            logger.info("Voiceprint model loaded (CAM++, CPU)")
        except Exception as e:
            logger.error(f"Voiceprint model not loaded, voices are not told apart: {e}")

    def embed(self, audio: bytes) -> Optional[np.ndarray]:
        """A recording's voiceprint (16 kHz mono PCM16), a unit vector; None when too short or without the model."""
        samples = np.frombuffer(audio[: len(audio) // 2 * 2], np.int16).astype(np.float32) / 32768
        if self.session is None or len(samples) < _SHORTEST:
            return None
        (embedding,) = self.session.run(None, {"x": fbank(samples)[None]})
        return embedding[0] / np.linalg.norm(embedding[0])
