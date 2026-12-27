"""ace_music backend against a fake acemusic service: request fields, prompt split, exact output length, errors."""
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
import soundfile as sf

from memeshuggah.backends import ace_music
from memeshuggah.cli import BACKENDS, build_prompt, generate_kwargs, resolve_backend_args


class FakeService(BaseHTTPRequestHandler):
    songs: dict
    posted: list
    stopped: list
    song_seconds = 9.5  # the model may end a little before the requested duration
    fail = False
    hang = False
    lora = True

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0].split("/")
        if self.path == "/api/identity":
            return self._send(200, {"service": "acemusic", "version": "test"})
        if self.path == "/api/info":
            info = {"readiness": "ready"}
            if self.lora:
                info["lora"] = {"name": "epoch-2", "scale": 1.0}
            return self._send(200, info)
        sid = path[3] if len(path) > 3 else None
        if sid not in self.songs:
            return self._send(404, {"error": "unknown session or range"})
        if len(path) == 4:
            status = "running" if self.hang else "failed" if self.fail else "complete"
            return self._send(200, {"id": sid, "status": status})
        if path[4] == "events":
            since = int(self.path.split("since=")[1])
            events = [{"seq": 1, "event": "status", "status": "running"},
                      {"seq": 2, "event": "error", "message": "DiT worker ran out of memory"}]
            return self._send(200, {"events": [e for e in events if e["seq"] > since], "status": "failed"})
        if path[4] == "wav":
            t = np.arange(int(self.song_seconds * 48000)) / 48000
            buf = io.BytesIO()
            sf.write(buf, np.stack([np.sin(2 * np.pi * 110 * t), np.zeros_like(t)], 1) * 0.5, 48000, format="WAV")
            return self._send(200, buf.getvalue(), "audio/wav")
        return self._send(404, {"error": "?"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/api/sessions":
            sid = f"{len(self.songs):032x}"
            self.songs[sid] = body
            self.posted.append(body)
            return self._send(200, {"id": sid, "status": "running"})
        if self.path.endswith("/stop"):
            self.stopped.append(self.path.split("/")[3])
            return self._send(200, {"status": "stopped"})
        return self._send(400, {"error": "?"})


@pytest.fixture
def service():
    handler = type("Handler", (FakeService,), {"songs": {}, "posted": [], "stopped": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield handler, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_prompt_splits_into_caption_and_sung_lines():
    caption, lyrics = ace_music.split_prompt(build_prompt("nobody: / me at 3am: writing a riff in 23/16", "Djent"))
    assert caption == "Djent"
    assert ace_music.format_lyrics(lyrics) == f"{ace_music.SECTION_TAG}\nnobody:\nme at 3am: writing a riff in 23/16"
    assert ace_music.split_prompt("instrumental djent riff") == ("instrumental djent riff", "")
    assert ace_music.format_lyrics("") == ""
    assert ace_music.format_lyrics("[Chorus]\nstonks") == "[Chorus]\nstonks"


def test_generate_sends_fields_and_returns_exact_length(service):
    handler, url = service
    be = ace_music.AceMusicBackend(url, poll=0.01)
    audio = be.generate([build_prompt("stonks", "Djent"), "plain caption"], seconds=10, seed=7)
    assert audio.shape == (2, 2, 480000)
    assert audio[0, :, 9 * 48000:9 * 48000 + 10].abs().sum() > 0 and audio[0, :, -100:].abs().sum() == 0  # padded
    assert handler.posted[0] == {"caption": "Djent", "plan_caption": "Djent", "lyrics": f"{ace_music.SECTION_TAG}\nstonks",
                                 "duration": 14.0, "language": "en", "seed": 7}  # asked for HEADROOM x, cropped
    assert handler.posted[1]["lyrics"] == "" and "language" not in handler.posted[1]  # instrumental
    assert "cfg_scale" not in handler.posted[1]
    handler.song_seconds = 12.0
    audio = be.generate(["x. Lyrics: y"], seconds=4, guidance_scale=2.0, steps=8)
    assert audio.shape == (1, 2, 192000)
    assert handler.posted[-1]["cfg_scale"] == 2.0 and handler.posted[-1]["steps"] == 8
    be.generate(["x. Lyrics: y"], seconds=500)
    assert handler.posted[-1]["duration"] == 600.0
    with pytest.raises(ValueError, match="maximum"):
        be.generate(["x"], seconds=601)


def test_failed_song_reports_the_service_error(service):
    handler, url = service
    handler.fail = True
    be = ace_music.AceMusicBackend(url, poll=0.01)
    with pytest.raises(ace_music.ServiceError, match="ran out of memory"):
        be.generate(["x. Lyrics: y"], seconds=2)


def test_interrupted_batch_stops_the_running_song_and_submits_no_more(service):
    handler, url = service
    handler.hang = True
    be = ace_music.AceMusicBackend(url, poll=0.01)
    be.timeout = 0.1
    with pytest.raises(TimeoutError):
        be.generate(["a. Lyrics: b", "c. Lyrics: d", "e. Lyrics: f"], seconds=2)
    assert len(handler.posted) == 1 and handler.stopped == list(handler.songs)


def test_service_without_the_adapter_is_refused(service):
    handler, url = service
    handler.lora = False
    with pytest.raises(RuntimeError, match="without the memeshuggah adapter"):
        ace_music.AceMusicBackend(url, poll=0.01)


def test_load_rejects_adapter_paths_and_missing_service():
    with pytest.raises(ValueError, match="--lora"):
        ace_music.load(adapter="checkpoints/example-adapter")
    with pytest.raises(ValueError, match="service URL"):
        ace_music.load("checkpoints/hf/ace-music-v1-flash")
    with pytest.raises(RuntimeError, match="make memeshuggah"):
        ace_music.load("http://127.0.0.1:9")


def test_cli_defaults():
    import argparse

    a = argparse.Namespace(backend="ace_music", model=None, guidance=None, steps=None, style=None, seconds=None)
    resolve_backend_args(a)
    assert a.model == ace_music.DEFAULT_URL and a.guidance is None and a.style == ace_music.DEFAULT_CAPTION
    assert generate_kwargs(a) == {"steps": None} and a.seconds == 20.0
    assert list(BACKENDS) == ["ace_music"]
