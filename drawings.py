"""Pictures made up on request (« dessine-moi un dragon »): Z-Image-Turbo by stable-diffusion.cpp's `sd-cli`, on this
machine, on another card than the LLM's (AD-145)."""

import asyncio
import logging
import os
import re
import secrets
import time
from pathlib import Path
from typing import NamedTuple, Optional

from ha_client import fold

logger = logging.getLogger(__name__)

# stable-diffusion.cpp's bin/, lib/ and models/ (home-infra, charras/SETUP.md §12)
SD_DIR = Path(os.environ.get("SD_DIR", "/opt/sd"))
# The card that draws, by its UUID; without one, nothing is drawn: the LLM's has no room
DRAWING_GPU = os.environ.get("DRAWING_GPU", "")

# The Nest Hub Max's screen
WIDTH, HEIGHT = 1280, 800
# sd-cli's peak is 7.1 GB, on a card that other jobs share (songs, speech-to-text)
_NEEDS_MIB = 7500
# ~10 s, 20 with the model read from a cold disk or the card shared
_TIMEOUT = 90
# Those begun and not finished, one drawn at a time: beyond, the wait is no longer « une quinzaine de secondes »
_MAX_BEGUN = 3
_KEPT_DAYS = 90

# What a style adds to the description
STYLES = {
    # « Children's picture book » drew children beside the fox, « no text » a line of Chinese one time in ten
    "dessin": "soft gouache illustration, warm cheerful colors, rich full scene with a detailed background",
    "photo": "realistic photograph, natural light, sharp details",
    "coloriage": "coloring page, thick clean black outlines, pure white background, no shading, no gray, line art",
    "autre": "",  # said in the description: « façon manga »
}  # fmt: skip
# The style a request says, in that order: « un dessin à colorier », « dessine un chat qui prend une photo ». Read here:
# a parameter for it, gemma left out or not as the other tools' wording changed (AD-145)
_STYLE_SAID = (
    ("coloriage", r"\bcolori(?:ages?|er)\b"),
    ("autre", r"\b(?:styles?|facon|mangas?|aquarelles?|pixels?|pixel art|bd|bande dessinee|peinture a l'huile)\b"),
    ("dessin", r"\bdessin"),
    ("photo", r"\bphotos?\b"),
)
# The model is told to refuse these; it is children who ask
_NOT_FOR_CHILDREN = re.compile(
    r"\b(?:nudes?|nudity|naked|topless|undressed|nsfw|erotic\w*|porn\w*|sex|sexy|sexual\w*|lingerie|gore|gory"
    r"|corpses?|decapitat\w*|dismember\w*)\b",
    re.IGNORECASE,
)


# « Dessine-moi… », « un coloriage de… », « génère une photo de… »; « une photo de Zoé » is show_photos', « crée un
# rappel » the calendar's
_ASKS_A_DRAWING = re.compile(
    r"\b(?:re)?dessin|\bcolori(?:age|er)|\bpein(?:s|dre)\b|\billustration"
    r"|\b(?:gener|invent|imagin|cree|fabriqu)\w*\b.*\b(?:image|photo|portrait|tableau)|\bfai[st]\b.*\b(?:image|portrait)"
)


def asks_a_drawing(request: str) -> bool:
    """Whether a request may ask for a picture made up, whose tool is offered for it alone: in every prompt, it moved
    the answers to requests that have nothing to do with it, « ferme les volets » (AD-148)."""
    return bool(_ASKS_A_DRAWING.search(fold(request)))


def style_said(request: str) -> Optional[str]:
    """The style a request asks for, None when it says none: « ajoute-lui un chapeau »."""
    said = fold(request)
    return next((style for style, words in _STYLE_SAID if re.search(words, said)), None)


class Drawing(NamedTuple):
    name: str  # its file's
    asked: str  # its description, as the model wrote it
    style: str
    seed: int
    in_app: bool = True  # shown in the web app alone, not on a screen


class Painter:
    """sd-cli, a process for each picture: nothing stays on the card, which has other uses."""

    def __init__(self, directory: Path = SD_DIR, gpu: str = DRAWING_GPU):
        self.directory = directory
        self.gpu = gpu
        self.begun: dict[Path, asyncio.Task] = {}  # by the file each writes, until it is finished
        self._one_at_a_time = asyncio.Lock()

    @property
    def ready(self) -> bool:
        return bool(self.gpu) and (self.directory / "bin/sd-cli").is_file()

    async def refusal(self) -> Optional[str]:
        """Why nothing more can be drawn now, as a tool's result; None when it can."""
        # While one is drawn, the room it takes is what the next will have
        if not self.begun and (free := await self._free_mib()) is not None and free < _NEEDS_MIB:
            logger.warning(f"Not drawn: {free} MiB free on the card, {_NEEDS_MIB} needed")
            return "Rien n'a été fait : la carte graphique qui dessine est occupée, redemande dans quelques minutes"
        # Last, nothing awaited between this count and the next picture begun: a round's calls run together
        if len(self.begun) >= _MAX_BEGUN:
            return f"Rien n'a été fait : déjà {len(self.begun)} dessins en cours, redemande dans une minute"
        return None

    async def _free_mib(self) -> Optional[int]:
        """The card's free memory; None when nvidia-smi does not say, sd-cli then finding out."""
        try:
            smi = await asyncio.create_subprocess_exec(
                "nvidia-smi", f"--id={self.gpu}", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )  # fmt: skip
            return int((await smi.communicate())[0])
        except (OSError, ValueError):
            return None

    def paint(self, prompt: str, seed: int, path: Path) -> None:
        """`prompt`'s picture begun, written to `path` whole or not at all."""
        self.begun[path] = task = asyncio.create_task(self._paint(prompt, seed, path))
        task.add_done_callback(lambda _: self.begun.pop(path, None))

    async def _paint(self, prompt: str, seed: int, path: Path) -> None:
        try:
            async with self._one_at_a_time:
                await self._run(prompt, seed, path)
        except (OSError, RuntimeError) as e:
            logger.error(f"Drawing {path.name} failed: {e}")

    async def _run(self, prompt: str, seed: int, path: Path) -> None:
        models, partial = self.directory / "models", path.with_suffix(".partial.jpg")
        t0 = time.monotonic()
        process = await asyncio.create_subprocess_exec(
            self.directory / "bin/sd-cli",
            "--diffusion-model", models / "z_image_turbo-Q8_0.gguf", "--vae", models / "ae.sft",
            "--llm", models / "Qwen3-4B-Instruct-2507-Q8_0.gguf", "-p", prompt,
            "--cfg-scale", "1.0", "--steps", "8", "-W", str(WIDTH), "-H", str(HEIGHT), "-s", str(seed),
            "--diffusion-fa", "--linear-type", "dit=i8", "--offload-to-cpu", "-o", partial,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": self.gpu, "LD_LIBRARY_PATH": str(self.directory / "lib")},
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )  # fmt: skip
        try:
            async with asyncio.timeout(_TIMEOUT):
                output, _ = await process.communicate()
            if process.returncode or not partial.is_file():
                raise RuntimeError(f"sd-cli ({process.returncode}): {output.decode(errors='replace').strip()[-500:]}")
            partial.replace(path)
        except TimeoutError:
            raise RuntimeError(f"sd-cli: nothing after {_TIMEOUT} s") from None
        finally:  # timed out, or the server stopping
            if process.returncode is None:
                process.kill()
            partial.unlink(missing_ok=True)
        logger.info(f"Drawn in {time.monotonic() - t0:.1f} s: {path.name}")


class Drawings:
    """A household's drawings, kept 90 days in its own folder. A drawing's name is all it takes to see it, on the
    screen's side: not to be guessed."""

    def __init__(self, directory: Path, painter: Painter):
        self.directory = directory
        self.painter = painter

    async def begin(self, description: str, request: str, last: Optional[Drawing]) -> Drawing | str:
        """The picture the model describes for a request, begun; or why it is not, as a tool's result. In the style and
        from the seed of the conversation's `last`, so that « ajoute-lui un chapeau » is much the same picture; from
        another seed when it is asked again as it was: « un autre »."""
        if not description:
            return "Rien n'a été fait : que faut-il dessiner ?"
        if _NOT_FOR_CHILDREN.search(description):
            logger.warning(f"Not drawn, not for children: {description!r}")
            return "Rien n'a été fait : ce n'est pas un dessin pour des enfants"
        if refusal := await self.painter.refusal():
            return refusal
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._purge()
        prompt = re.sub(r"[<>]", "", description)[:800].rstrip(". ")  # « <lora:…> » is sd-cli's syntax
        style = style_said(request) or (last.style if last else "dessin")
        if STYLES[style]:
            prompt += f". {STYLES[style]}"
        name = f"{secrets.token_hex(16)}.jpg"
        seed = last.seed if last and last.asked != description else secrets.randbelow(2**31)
        logger.info(f"Drawing {name}: {prompt!r}, seed {seed}")
        self.painter.paint(prompt, seed, self.directory / name)
        return Drawing(name, description, style, seed)

    async def finished(self, name: str) -> Optional[Path]:
        """The picture, waited for while it is drawn; None when there is none."""
        if task := self.painter.begun.get(self.directory / name):
            await asyncio.wait([task])
        return self.path(name)

    def path(self, name: str) -> Optional[Path]:
        return path if (path := self.directory / name).is_file() else None

    def _purge(self) -> None:
        for path in self.directory.glob("*.jpg"):
            if time.time() - path.stat().st_mtime > _KEPT_DAYS * 86400:
                path.unlink(missing_ok=True)
