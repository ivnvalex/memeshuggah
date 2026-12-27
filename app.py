#!/usr/bin/env python
"""Gradio demo: type a meme, get a sung djent clip.

    python app.py
"""
from __future__ import annotations

import argparse
import functools

import gradio as gr
import numpy as np

from memeshuggah.backends import ace_music
from memeshuggah.cli import BACKENDS, build_prompt


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None, help="acemusic service URL (default: the local service)")
    p.add_argument("--device", default=None)
    p.add_argument("--port", type=int, default=7860)
    return p.parse_args()


@functools.lru_cache(maxsize=1)
def backend(model: str, device: str | None):
    return ace_music.load(model, device=device)


def run(meme: str, seconds: float, seed: int, style: str, args):
    meme = (meme or "").strip() or "No God! Please No! Noooooooo!"
    seed = None if seed < 0 else int(seed)
    be = backend(args.model or BACKENDS["ace_music"]["model"], args.device)
    prompt = build_prompt(meme, style)
    audio = be.generate([prompt], seconds=seconds, guidance_scale=None, seed=seed)[0]
    info = f"prompt: {prompt!r}  [{audio.shape[0]}ch @ {be.sample_rate} Hz]"
    x = audio.numpy().astype(np.float32).T  # (T, C) for gradio
    return (be.sample_rate, x), info


def main() -> None:
    args = parse()
    defaults = BACKENDS["ace_music"]
    with gr.Blocks(title="memeshuggah") as demo:
        gr.Markdown("# memeshuggah\nmeme text in, djent-flavoured audio out  ·  "
                    "[ACE Music](https://acemusic.ai)  ·  "
                    "not affiliated with or endorsed by the band Meshuggah")
        with gr.Row():
            meme = gr.Textbox(label="meme", value="No God! Please No! Noooooooo!", scale=4)
            seconds = gr.Slider(2, 20, value=defaults["seconds"], step=1, label="seconds")
            seed = gr.Number(value=-1, precision=0, label="seed (-1 = random)")
        style = gr.Textbox(label="caption", value=defaults["style"])
        btn = gr.Button("riff it", variant="primary")
        out = gr.Audio(label="output", type="numpy")
        info = gr.Textbox(label="details", lines=2)
        btn.click(lambda *a: run(*a, args), [meme, seconds, seed, style], [out, info])
    demo.launch(server_port=args.port)


if __name__ == "__main__":
    main()
