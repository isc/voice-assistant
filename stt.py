"""Speech-to-Text using Parakeet TDT 0.6B v3 (multilingual, 25 EU languages incl. French), via onnx-asr on CUDA."""

import logging
from typing import Optional

import numpy as np

import onnx_gpu

logger = logging.getLogger(__name__)


class ParakeetSTT:
    """Parakeet TDT 0.6B v3 STT engine."""

    MODEL = "nemo-parakeet-tdt-0.6b-v3"

    def __init__(self):
        self.model = None

    async def init(self):
        """Load the Parakeet model."""
        logger.info("Loading Parakeet STT model...")
        # load's test run makes CUDA handles for its thread: the models' one
        self.model = await onnx_gpu.run(onnx_gpu.load, self._build, self._run_once, "STT")
        logger.info(f"Parakeet STT model loaded ({self.device})")

    def _build(self, gpu: bool):
        import onnx_asr

        model = onnx_asr.load_model(
            self.MODEL,
            asr_config=onnx_gpu.session_kwargs(gpu),
            # On CUDA, onnx-asr's preprocessor made of convolutions (≥ 0.12): the STT twice as fast as with
            # NumPy's (AD-123), which stays the CPU's
            preprocessor_config={
                **onnx_gpu.session_kwargs(gpu),
                "use_numpy_preprocessors": not gpu,
                "use_conv_preprocessors": gpu,
            },
            resampler_config={"providers": [onnx_gpu.CPU]},  # never used: we pass 16 kHz
        )
        # The encoder's activations follow the recording's length (onnx-asr has no run options), and so
        # do the preprocessor's
        onnx_gpu.shrinking(model.asr._encoder)
        if gpu:
            onnx_gpu.shrinking(model.asr._preprocessor._preprocessor)
        return model

    @staticmethod
    def _run_once(model):
        model.recognize(np.zeros(16000, np.float32))  # a second of silence

    @property
    def device(self) -> str:
        return onnx_gpu.device(self.model.asr._encoder)

    async def retry_gpu(self):
        """Back on CUDA if it works now."""
        self.model = await onnx_gpu.run(onnx_gpu.retry, self._build, self._run_once, "STT") or self.model

    def _transcribe_sync(self, audio_bytes: bytes) -> str:
        # The samples themselves: no temporary WAV of the family's voice in /tmp, no disk write per request
        return self.model.recognize(np.frombuffer(audio_bytes, np.int16).astype(np.float32) / 32768)

    async def transcribe(self, audio_bytes: bytes) -> Optional[str]:
        """Transcribe raw 16kHz 16-bit PCM audio to text.

        Errors are raised, not turned into « nothing heard »: the pipeline logs them with the
        recording, where a CUDA failure used to look like silence."""
        logger.info(f"STT Parakeet: {len(audio_bytes)} bytes...")
        transcript = (await onnx_gpu.run(self._transcribe_sync, audio_bytes)).strip()
        logger.info(f'Transcript: "{transcript}"')
        return transcript or None
