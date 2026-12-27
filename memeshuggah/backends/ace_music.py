"""ACE Music V1 Flash backend: meme text -> a sung 48 kHz stereo clip from a running `acemusic` service.

Flash (https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) is a looped Qwen3.5-2B language model that writes a
plan and music tokens, a 2B DiT and a convolutional decoder. It runs in its own program and uv-managed Python
environment (MLX on Apple silicon), so this backend is an HTTP client of that service, not a model loader:

    make model-ace     # Apple-silicon weight set -> checkpoints/hf/ace-music-v1-flash (10 GB, sha256-verified)
    make ace-setup     # the service's Python environment (needs the `acemusic` program, see README)
    make memeshuggah   # starts the service with the memeshuggah adapter; the base model is not used

The model reads a caption and lyrics separately. The prompt template '<style>. Lyrics: <meme>' is split back
into those two fields, so the style becomes the caption and the meme is sung; text without 'Lyrics:' is an
instrumental caption. Two plan fields are pinned, because the music and the DiT follow the plan, not the request:
  * plan_caption = the caption. Left to itself the plan rewrote the djent description into generic prog metal
    (tapping arpeggios, a shred solo, a clean breakdown) and dropped the vocals;
  * language = "en" when there are lyrics. With no vocal language in the plan, Whisper-small found no meme words
    in any of 12 ten-second clips; with it, it found them in most.

The product uses only the memeshuggah adapter, loaded by the service at start-up. The base model is not offered.
The caption still describes the sound and does not name a band: the weights' Acceptable Use Policy forbids
imitating the voice or name of a real artist, and the prompting guide asks for a description of the sound.

Weights: ACE Music v1 Flash Community License, ACE Music (https://acemusic.ai).
"""
from __future__ import annotations

import contextlib
import io
import json
import time
import urllib.error
import urllib.request

import soundfile as sf
import torch
import torchaudio.functional as AF

DEFAULT_URL = "http://127.0.0.1:23765"
DEFAULT_ADAPTER = "checkpoints/flash-lora-rft/epoch-2"
DEFAULT_CAPTION = (
    "Djent and polyrhythmic progressive metal. Down-tuned 8-string guitars play palm-muted, syncopated chugs in "
    "odd-length groupings over a steady 4/4 drum backbone, the kick drum doubling the guitar rhythm. Harsh, "
    "rhythmic shouted male vocals. Dense, mechanical, heavily compressed modern metal production"
)
SECTION_TAG = "[Verse - Harsh Shouted Male Vocals, Palm-Muted 8-String Guitars, Double Kick]"
# Flash ends songs before the requested length (13.4-20 s of 20 s in 8 sample clips, the rest silence), so it is
# asked for 40% more and cropped: asked for 28 s, 6 and 7 of the 8 ran past the 20 s crop in two runs.
HEADROOM = 1.4
MAX_SECONDS = 600.0
SAMPLE_RATE = 48000
DONE = ("complete", "stopped", "failed")


class ServiceError(RuntimeError):
    pass


def split_prompt(text: str) -> tuple[str, str]:
    """'<caption>. Lyrics: <lines>' -> (caption, lines); text without 'Lyrics:' is all caption."""
    caption, sep, lyrics = text.partition(". Lyrics:")
    if not sep:
        return text.strip(), ""
    return caption.strip(), lyrics.strip()


def format_lyrics(lyrics: str) -> str:
    """One sung line per meme panel (' / ' separates them) under a section tag; empty stays instrumental."""
    lines = [ln.strip() for part in lyrics.splitlines() for ln in part.split(" / ") if ln.strip()]
    if not lines:
        return ""
    if lines[0].startswith("["):
        return "\n".join(lines)
    return "\n".join([SECTION_TAG, *lines])


def request_body(text: str, seconds: float, guidance_scale: float | None = None, seed: int | None = None,
                 steps: int | None = None, language: str | None = "en") -> dict:
    """The /api/sessions request for one prompt: caption and lyrics split, plan fields pinned, HEADROOM x length."""
    if seconds > MAX_SECONDS:
        raise ValueError(f"seconds={seconds} > Flash maximum {MAX_SECONDS:.0f}")
    caption, lyrics = split_prompt(text)
    caption, lyrics = caption or DEFAULT_CAPTION, format_lyrics(lyrics)
    body = {"caption": caption, "plan_caption": caption[:2048], "lyrics": lyrics,
            "duration": round(min(seconds * HEADROOM, MAX_SECONDS), 2)}
    if lyrics and language:
        body["language"] = language
    if seed is not None:
        body["seed"] = int(seed)
    if guidance_scale is not None:
        body["cfg_scale"] = float(guidance_scale)
    if steps is not None:
        body["steps"] = int(steps)
    return body


class AceMusicBackend:
    sample_rate = SAMPLE_RATE

    def __init__(self, url: str = DEFAULT_URL, timeout: float = 1800.0, poll: float = 1.0):
        self.url, self.timeout, self.poll = url.rstrip("/"), timeout, poll
        try:
            identity = self._call("/api/identity")
        except urllib.error.URLError as e:
            raise RuntimeError(f"no acemusic service at {self.url} ({e.reason}); start it with `make memeshuggah` "
                               "(acemusic service start --models checkpoints/hf/ace-music-v1-flash)") from e
        if identity.get("service") != "acemusic":
            raise RuntimeError(f"{self.url} is not an acemusic service: {identity}")
        self.version = identity.get("version")
        self._wait_ready()
        lora = self._call("/api/info").get("lora")
        if not lora:
            raise RuntimeError("the Flash service is running without the memeshuggah adapter; "
                               "restart it with `make memeshuggah`")
        self.lora = lora

    def _call(self, path: str, body: dict | None = None, raw: bool = False):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as reply:
                payload = reply.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            try:
                detail = json.loads(detail).get("error", detail)
            except ValueError:
                pass
            raise ServiceError(f"{path}: HTTP {e.code}: {detail}") from e
        return payload if raw else json.loads(payload)

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.timeout
        while True:
            readiness = self._call("/api/info").get("readiness")
            if readiness == "ready":
                return
            if readiness == "failed":
                failed = [m for m in self._call("/api/startup").get("models", []) if m.get("status") == "failed"]
                raise ServiceError(f"acemusic models failed to load: {failed}")
            if readiness == "cold":
                self._call("/api/model/wake", {})
            if time.monotonic() > deadline:
                raise TimeoutError(f"acemusic models still {readiness!r} after {self.timeout:.0f}s")
            time.sleep(self.poll)

    def _last_error(self, sid: str) -> str:
        since, message = 0, "no error event"
        while True:
            page = self._call(f"/api/sessions/{sid}/events?since={since}")
            for ev in page["events"]:
                since = ev["seq"]
                if ev["event"] == "error":
                    message = ev.get("message", message)
            if not page["events"]:
                return message

    def _wait(self, sid: str) -> None:
        deadline = time.monotonic() + self.timeout
        while (status := self._call(f"/api/sessions/{sid}")["status"]) not in DONE:
            if time.monotonic() > deadline:
                raise TimeoutError(f"song {sid} still {status!r} after {self.timeout:.0f}s")
            time.sleep(self.poll)
        if status != "complete":
            raise ServiceError(f"song {sid} {status}: {self._last_error(sid)}")

    def _audio(self, sid: str) -> torch.Tensor:
        wav, sr = sf.read(io.BytesIO(self._call(f"/api/sessions/{sid}/wav", raw=True)), dtype="float32", always_2d=True)
        x = torch.from_numpy(wav.T.copy())  # (C, T)
        return AF.resample(x, sr, self.sample_rate) if sr != self.sample_rate else x

    def generate(self, texts: list[str], seconds: float = 8.0, guidance_scale: float | None = None,
                 seed: int | None = None, steps: int | None = None, language: str | None = "en",
                 **_ignored) -> torch.Tensor:
        """Text -> (B, 2, round(seconds*48000)) float32, loudness-matched to -16 LUFS by the service.

        One song per text, submitted one at a time: the service renders one song at a time anyway, and acemusic
        0.3.1 cannot take a song back out of its queue (stop only ends the running one), so an interrupted batch
        must not leave queued songs behind. Each song is requested HEADROOM times longer and cropped to `seconds`;
        one that still ends early is zero-padded. guidance_scale and steps go to the DiT (cfg_scale, steps) only
        when given; the service defaults are the evaluated recipe. language is the vocal language written into the
        plan (None lets the model choose).
        """
        return torch.stack([self.render(text, seconds, guidance_scale=guidance_scale, seed=seed, steps=steps,
                                        language=language)[1] for text in texts])

    def render(self, text: str, seconds: float = 8.0, **kw) -> tuple[str, torch.Tensor]:
        """One song: (session id, (2, round(seconds*48000)) audio); the service keeps the song under that id."""
        n = int(round(seconds * self.sample_rate))
        sid = self._call("/api/sessions", request_body(text, seconds, **kw))["id"]
        try:
            self._wait(sid)
        except BaseException:
            with contextlib.suppress(ServiceError, urllib.error.URLError):
                self._call(f"/api/sessions/{sid}/stop", {})
            raise
        x = self._audio(sid)[..., :n]
        return sid, torch.nn.functional.pad(x, (0, n - x.shape[-1]))

    def continue_audio(self, audio: torch.Tensor, texts: list[str], seconds: float = 8.0, **kw) -> torch.Tensor:
        raise NotImplementedError(
            "the acemusic service takes no audio to continue: its covers follow a SheetSage2 transcription of a "
            "song's melody and chords, not its sound. Use --backend musicgen for `hybrid`."
        )


def load(model_path: str = DEFAULT_URL, adapter: str | None = None, device: str | None = None,
         dtype: torch.dtype | None = None) -> AceMusicBackend:
    """model_path is the service URL; the service picks its own device and precision."""
    if adapter:
        raise ValueError("the acemusic service merges its LoRA at start-up (`acemusic service start --lora PATH`); "
                         "--adapter does not apply to ace_music")
    if not model_path.startswith(("http://", "https://")):
        raise ValueError(f"ace_music --model is the acemusic service URL (default {DEFAULT_URL}), got {model_path!r}")
    return AceMusicBackend(model_path)
