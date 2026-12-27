"""memeshuggah command line: meme text in, a sung djent clip out.

    python -m memeshuggah.cli generate "No God! Please No! Noooooooo!"
    python -m memeshuggah.cli generate "stonks" -o outputs/

Generation goes through the local acemusic service (`make memeshuggah`). The style text is the caption,
and the meme is sung as lyrics. ACE Music: https://acemusic.ai
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import soundfile as sf
import torch

from .backends.ace_music import DEFAULT_CAPTION as ACE_STYLE, DEFAULT_URL as ACE_URL

BACKENDS = {
    # 20 s: Whisper heard the meme in 3 of 3 such clips, only fragments in about half of the 10 s ones, and both
    # cost the same (the DiT always renders a 30.72 s window)
    "ace_music": {"model": ACE_URL, "guidance": None, "steps": None, "style": ACE_STYLE, "seconds": 20.0},
}


def slug(s: str, n: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s[:n] or "meme"


def build_prompt(meme: str, style: str = ACE_STYLE) -> str:
    """'<caption>. Lyrics: <meme>'."""
    return f"{style}. Lyrics: {meme.strip()}"


def save_wav(path: Path, audio: torch.Tensor, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = audio.detach().cpu().numpy()
    if x.ndim == 2:
        x = x.T  # (T, C)
    sf.write(str(path), x, sr, subtype="PCM_16")


def resolve_backend_args(a: argparse.Namespace) -> None:
    """Fill the per-backend defaults for the options left unset."""
    d = BACKENDS[a.backend]
    a.model = a.model or d["model"]
    a.guidance = d["guidance"] if a.guidance is None else a.guidance
    a.steps = d["steps"] if getattr(a, "steps", None) is None else a.steps
    a.style = a.style or d["style"]
    a.seconds = a.seconds or d["seconds"]


def load_backend(a: argparse.Namespace):
    from .backends import ace_music as mod
    return mod.load(a.model, adapter=a.adapter, device=a.device)


def generate_kwargs(a: argparse.Namespace) -> dict:
    return {"steps": a.steps}


def cmd_generate(a: argparse.Namespace) -> None:
    resolve_backend_args(a)
    be = load_backend(a)
    texts = [build_prompt(m, a.style) if not a.raw_prompt else m for m in a.memes]
    audio = be.generate(texts, seconds=a.seconds, guidance_scale=a.guidance, seed=a.seed, **generate_kwargs(a))
    for meme, text, wav in zip(a.memes, texts, audio):
        out = Path(a.out) / f"{slug(meme)}.wav"
        save_wav(out, wav, be.sample_rate)
        print(f"wrote {out}  ({wav.shape[-1] / be.sample_rate:.1f}s, {wav.shape[0]}ch @ {be.sample_rate} Hz)  prompt={text!r}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="memeshuggah", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="meme text -> a sung clip")
    g.add_argument("memes", nargs="+", help="meme text(s)")
    g.add_argument("-o", "--out", default="outputs", help="output directory")
    g.add_argument("--style", default=None, help="caption describing the sound (default: the djent caption)")
    g.add_argument("--backend", choices=sorted(BACKENDS), default="ace_music")
    g.add_argument("--model", default=None, help="acemusic service URL (default: http://127.0.0.1:23765)")
    g.add_argument("--adapter", default=None, help="unused; the service loads the LoRA adapter at start-up")
    g.add_argument("--device", default=None, help="unused; generation runs in the acemusic service")
    g.add_argument("--seconds", type=float, default=None, help="clip length (default: 20)")
    g.add_argument("--guidance", type=float, default=None, help="CFG scale (default: the service's own)")
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--steps", type=int, default=None, help="DiT steps (default: the service's own)")
    g.add_argument("--raw-prompt", action="store_true", help="use the text as-is, without the style template")
    g.set_defaults(fn=cmd_generate)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
