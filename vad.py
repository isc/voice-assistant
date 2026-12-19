"""End of speech in a request being recorded, by Silero VAD: the satellite's and the web app's."""

import array
import logging
import re
from typing import Awaitable, Callable, Optional

import numpy as np
from silero_vad_lite import SileroVAD

logger = logging.getLogger(__name__)

SECOND = 16000 * 2  # bytes of a second at 16 kHz, int16
FRAME_BYTES = 512 * 2  # 32 ms
# How long a request is listened to: for speech to start after a wake word or a tap, after a reply
# (the follow-up), and in all
WAIT_FOR_SPEECH = 8.0  # a false wake kept the mic open 30 s, recording the room
WAIT_FOR_FOLLOW_UP = 5.0
MAX_SECONDS = 30.0
_SPEECH = 0.5  # a frame scored above it is speech
# A burst is speech from its 4th frame (128 ms): a click or a breath scored 1 to 3 and was answered, the
# shortest request heard (« Stop. ») 6 (AD-092)
_MIN_SPEECH_FRAMES = 4
_SILENCE_FRAMES = 31  # ~1 s of silence after speech ends the request
# ~3 s when what was said so far stops mid-sentence: a pause to find a name (AD-116)
_UNFINISHED_SILENCE_FRAMES = 94
# A follow-up's first half-second is not read for speech: the reply's echo (AD-026). Speech whose first frame comes
# within ~0.1 s after it (Silero's state starts fresh) was under way in it: the request starts there (AD-141)
FOLLOW_UP_SKIP = SECOND // 2
_UNDER_WAY = 3 * FRAME_BYTES
# Words no French sentence ends on. 5 of the 299 transcripts of 2026-10-11 to 2026-11-23 end on one or on « … », all
# five cut so: « J'ai pas envie de », « Et donc tu vois, il y a un L à la... », « Aucune avant. Mais... », « Je
# t'explique où il s'agit de », « Alors après peut-être que c'était à cause du ». Not « un » nor « une » (« tu en
# veux une ? »), nor « son » (« monte le son »), nor « sur », which Parakeet could write for « sûr »
_DANGLING = frozenset({
    "de", "d'", "du", "des", "à", "au", "aux", "le", "la", "les", "l'", "et", "ou", "mais", "que", "qu'", "parce",
    "ce", "cet", "cette", "ces", "mon", "ma", "mes", "ton", "ta", "tes", "sa", "ses", "notre", "votre", "nos", "vos",
})  # fmt: skip
# A satellite's microphone stuck low (AD-113): a recording after a wake word whose loudest half-seconds stay under
# this level, the VAD hearing speech in it once amplified so, is a request the VAD missed for its level alone.
# 2026-11-20 at 12:53 and 12:54 in Paris, two requests at 54 and 88 that Parakeet wrote right; every request
# heard since 2026-10-11 at 431 or more, the room after a false wake at 345 or more
_QUIET_LEVEL = 200
# A phone's request, which a tap starts (AD-143): 2026-12-18 at 22:00, « Ferme le volet de ma chambre. » at 399, which
# Parakeet wrote right and the VAD heard only amplified. Every other request from the app heard as it came at 504 or
# more, none at 40 to 1000 found silent
APP_QUIET_LEVEL = 1000
_QUIET_GAIN = 10


def level(recording: bytes) -> int:
    """How loud a 16 kHz 16-bit mono recording is: the 90th percentile of its half-seconds' RMS, the first
    left out (the satellite's wake sound, which its own microphone hears)."""
    samples = np.frombuffer(recording, np.int16)[8000:].astype(np.float32)
    halves = samples[: len(samples) // 8000 * 8000].reshape(-1, 8000)
    return round(float(np.percentile(np.sqrt((halves**2).mean(axis=1)), 90))) if len(halves) else 0


def quiet_speech(recording: bytes, below: int = _QUIET_LEVEL) -> Optional[int]:
    """The level of a recording the VAD found silent, when it is speech after all: under `below`, quieter than any
    request heard, and speech to the VAD amplified (AD-113). None otherwise."""
    if (loudness := level(recording)) >= below:
        return None
    amplified = np.clip(np.frombuffer(recording, np.int16).astype(np.int32) * _QUIET_GAIN, -32768, 32767)
    speech = SpeechEnd()
    speech.read(amplified.astype(np.int16).tobytes())
    return loudness if speech.heard else None


Transcribed = tuple[Optional[str], float]  # a transcript, and the seconds Parakeet took


def unfinished(transcript: Optional[str]) -> bool:
    """Whether a request stops mid-sentence: on « de », « à la… »."""
    text = (transcript or "").rstrip()
    words = re.findall(r"[\w'-]+", text.lower())
    return text.endswith(("...", "…")) or bool(words) and words[-1] in _DANGLING


class SpeechEnd:
    """Reads a 16 kHz 16-bit mono recording as it grows: has someone spoken, and stopped?"""

    def __init__(self, skip: int = 0):
        # Silero's state carries from one window to the next, and has no reset: kept from the
        # previous request, it scored a clear request 0.26 instead of 0.99 (red LED)
        self.vad = SileroVAD(16000)
        self.skip = skip  # bytes at the recording's start not read
        self.offset = skip  # bytes of the recording read
        self.began: Optional[int] = None  # where the burst's first speech frame is
        self.speech_frames = 0  # in the burst
        self.silent_frames = 0  # in a row, since the burst's last speech frame
        self.silence = _SILENCE_FRAMES  # silent frames that end it
        self.ended = False
        self.transcribed: Optional[Transcribed] = None  # at the end of speech, the request finished (AD-116)
        self._cut: Optional[Transcribed] = None  # what was said, stopping mid-sentence, until more is said

    def request(self, recording: bytes | bytearray) -> bytes:
        """The recording as the request: without the part not read (`skip`), unless speech heard was under way in it
        (AD-141)."""
        under_way = self.heard and self.began < self.skip + _UNDER_WAY
        return bytes(recording[0 if under_way else self.skip :])

    @property
    def heard(self) -> bool:
        """Speech: a burst of at least _MIN_SPEECH_FRAMES."""
        return self.speech_frames >= _MIN_SPEECH_FRAMES

    @property
    def spoken(self) -> float:
        """Seconds of speech read in the burst."""
        return self.speech_frames * FRAME_BYTES / SECOND

    def read(self, recording: bytes | bytearray) -> bool:
        """Read the recording's new frames; True once speech has ended.

        Frames are cut from the whole recording, not from each chunk: the satellite's chunks have no
        fixed size since ESPHome 2026.6, and a chunk's leftover would be lost."""
        while not self.ended and self.offset + FRAME_BYTES <= len(recording):
            frame = array.array("h", recording[self.offset : self.offset + FRAME_BYTES])
            self.offset += FRAME_BYTES
            try:
                is_speech = self.vad.process(array.array("f", [s / 32768.0 for s in frame])) > _SPEECH
            except Exception as e:
                logger.debug(f"VAD error: {e}")
                continue
            if is_speech:
                if not self.speech_frames:
                    self.began = self.offset - FRAME_BYTES
                self.silent_frames, self.silence, self._cut = 0, _SILENCE_FRAMES, None
                self.speech_frames += 1
                if self.speech_frames == _MIN_SPEECH_FRAMES:
                    logger.info("Speech detected")
            elif self.speech_frames:
                self.silent_frames += 1
                if self.silent_frames >= self.silence:
                    if self.heard:
                        logger.info(f"Silence detected after speech ({self.silent_frames} frames)")
                        self.ended = True
                    else:  # too short to be speech: forgotten, and the wait for speech goes on
                        logger.info(f"Too short for speech ({self.speech_frames} frames)")
                        self.speech_frames = self.silent_frames = 0
        return self.ended

    async def finished(
        self, recording: bytes | bytearray, transcribe: Callable[[bytes], Awaitable[Optional[Transcribed]]]
    ) -> bool:
        """At the end of speech, whether the request is: its transcript (`transcribe`, None if that failed) does not
        stop mid-sentence, or this pause has been listened through already; then kept in `transcribed`. Otherwise
        read on, ~3 s of silence ending it (AD-116). A pause nobody spoke after is not transcribed again."""
        transcribed = self._cut or await transcribe(self.request(recording))
        if transcribed and unfinished(transcribed[0]) and self.silence != _UNFINISHED_SILENCE_FRAMES:
            logger.info(f'Unfinished, listening on: "{transcribed[0]}"')
            self.silence, self.ended, self._cut = _UNFINISHED_SILENCE_FRAMES, False, transcribed
            return False
        self.transcribed = transcribed
        return True
