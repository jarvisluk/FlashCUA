"""Local Apple Silicon inference via oMLX (OpenAI-compatible /v1/chat/completions).

Streams RIL actions from a local oMLX server (e.g., Qwen4-35B-A3B-oQ4e-mtp) while
reusing FlashCUA's native macOS Live.app, QUIC/HEVC transport, and streaming RIL loop.
Needs numpy, Pillow, and aiohttp — no PyTorch or tokenizer required.
"""

import asyncio
import base64
import contextlib
import io
import json
import math
import os
import signal
import sys
from pathlib import Path

import aiohttp
from PIL import Image

import session
import wire
from session import now
from . import Delta
from .rgb import RGBFrames

retry_warmup = False

DEFAULTS = {
    "full_keep": 8,
    "ahead": False,
    "shrink_ahead": False,
    "prime": False,
    "effort": "off",
    "settle_ms": 40,
    "dump": False,
}

MAX_IMAGE_TOKENS = 24576
KEEP_SCREENSHOTS = 16
JPEG_QUALITY = 85

RIL_REMINDER = (
    "\n\nRespond ONLY with a single RIL command enclosed in « and » "
    "(for example «click!511,413» or «type!\"hello\"» or «done!»), "
    "with no extra prose or explanation."
)


class OmlxError(RuntimeError):
    """oMLX refused a request, broke off a stream, or could not be reached."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def image_tokens(w, h):
    return (w // 32) * (h // 32)


def _discover_api_key():
    env_key = os.environ.get("OMLX_API_KEY", "").strip()
    if env_key:
        return env_key
    for path in (
        Path.home() / ".omlx" / "settings.json",
        Path.home() / ".config" / "omlx" / "settings.json",
    ):
        if path.is_file():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                data = json.loads(path.read_text())
                key = data.get("api_key") or (data.get("auth") or {}).get("api_key")
                if key:
                    return str(key).strip()
    return ""


def _frame_data_url(frame):
    """Encode an RGB Frame as a JPEG data URL once and cache it on the Frame."""
    cached = getattr(frame, "_jpeg_url", None)
    if cached is not None:
        return cached
    if frame.raw is None:
        return None
    im = Image.frombytes("RGB", (frame.w, frame.h), bytes(frame.raw))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=JPEG_QUALITY)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    frame._jpeg_url = url
    return url


class PieceTokenizer:
    """Lightweight placeholder tokenizer; oMLX handles tokenization server-side."""

    def encode(self, text, add_special_tokens=False):
        return [text] if text else []

    def decode(self, pieces):
        return "".join(map(str, pieces))


class Answer:
    """One streamed assistant reply stored in Context.turns."""

    def __init__(self, thinking):
        self.thinking = thinking
        self.text = ""
        self.finished = False
        self.cached_tokens = 0
        self.prompt_tokens = 0
        self.answer_tokens = 0

    def __str__(self):
        return self.text + "</think>" if self.thinking else self.text

    def add(self, event):
        if usage := event.get("usage"):
            details = usage.get("prompt_tokens_details") or {}
            self.cached_tokens = int(details.get("cached_tokens") or 0)
            self.prompt_tokens = int(usage.get("prompt_tokens") or 0)
            self.answer_tokens = int(usage.get("completion_tokens") or 0)

        choices = event.get("choices") or []
        if not choices:
            return ""
        choice = choices[0]
        delta = choice.get("delta") or {}
        new = delta.get("reasoning_content") or delta.get("reasoning") or ""
        content = delta.get("content") or ""
        if content and self.thinking:
            new += "</think>"
            self.thinking = False
        new += content
        self.text += new
        if choice.get("finish_reason"):
            self.finished = True
        return new


def estimate(pieces):
    return sum(len(str(piece)) // 3 + 1 for piece in pieces)


def _reply_text(pieces):
    text = "".join(str(p) for p in pieces if str(p) != "<|im_end|>")
    return text.strip() or "«noop!»"


class Context(session.Context):
    """Builds OpenAI-compatible chat messages from FlashCUA's turn history."""

    def start(self, system, words=False, format="qwen4", role="tool", effort="off"):
        self.system_text = system.rstrip() + RIL_REMINDER
        # Pass words=True so self.lead == "" (model outputs full RIL; program() wraps bare events).
        super().start(system, True, format, role, effort)
        self._last_messages = []

    def length(self):
        return estimate(self.head) + sum(map(self.turn_length, range(len(self.turns))))

    def turn_length(self, i):
        tokens = estimate(self.turns[i].reply) + 60
        picture = self.pic(i)
        if picture is not None and i >= self.cut:
            tokens += image_tokens(picture.w, picture.h)
        return tokens

    def prompt(self, upto, cut, frame=None, say="", stamp="", tail=True, small_all=False):
        ids, at, seen = super().prompt(upto, cut, frame, say, stamp, tail=tail, small_all=small_all)
        self._last_messages = self._build_messages(upto, cut, frame, say, stamp, tail, small_all)
        return ids, at, seen

    def _build_messages(self, upto, cut, frame, say, stamp, tail, small_all):
        msgs = [{"role": "system", "content": self.system_text}]

        def user_msg(picture, shown, say_text, stamp_text):
            parts = []
            if picture is not None:
                if shown:
                    url = _frame_data_url(picture)
                    if url:
                        parts.append({"type": "image_url", "image_url": {"url": url}})
                else:
                    parts.append({"type": "text", "text": "[earlier screenshot omitted]"})
            text_bits = [b for b in (stamp_text.strip(), say_text.strip()) if b]
            if text_bits:
                parts.append({"type": "text", "text": "\n".join(text_bits)})
            if not parts:
                parts.append({"type": "text", "text": "Continue."})
            return {"role": "user", "content": parts}

        for i, turn in enumerate(self.turns[:upto]):
            msgs.append(user_msg(self.pic(i, small_all), i >= cut, turn.say, turn.stamp))
            msgs.append({"role": "assistant", "content": _reply_text(turn.reply)})

        if tail:
            msgs.append(user_msg(frame, True, say, stamp))
        return msgs


class Engine:
    """Persistent HTTP client for a local oMLX OpenAI-compatible server."""

    def __init__(self, url, model="", key=""):
        self.url = url.rstrip("/")
        self.model = model
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.context = 32768

    async def __aenter__(self):
        connector = aiohttp.TCPConnector(keepalive_timeout=30)
        self.http = aiohttp.ClientSession(connector=connector, headers=self.headers)
        return self

    async def __aexit__(self, *error):
        await self.http.close()

    async def check(self):
        try:
            async with self.http.get(self.url + "/v1/models") as response:
                await self._raise_for_status(response)
                data = (await response.json()).get("data") or []
        except (aiohttp.ClientError, TimeoutError) as error:
            raise OmlxError(f"no oMLX server at {self.url}: {error}") from None

        models = {m["id"]: m for m in data if "id" in m}
        if not models:
            raise OmlxError(f"{self.url} returned no models")
        if not self.model:
            # Prefer a Qwen4 model if available, otherwise pick the first served model.
            qwen4 = next((mid for mid in models if "qwen4" in mid.lower()), None)
            self.model = qwen4 or next(iter(models))
        elif self.model not in models:
            raise OmlxError(f"{self.url} serves {', '.join(models)}, not {self.model}")

        info = models[self.model]
        self.context = int(info.get("max_model_len") or info.get("context_length") or 32768)
        print(f"oMLX connected: {self.url} model={self.model} context={self.context}", flush=True)

    async def generate(self, messages, max_tokens, sampling, thinking):
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": min(max_tokens, 64) if not thinking else max_tokens,
            "temperature": 0.0 if not thinking else sampling.get("temperature", 0.6),
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": bool(thinking)},
        }
        trace = self.last_request = {"begin": now()}
        response = await self.http.post(self.url + "/v1/chat/completions", json=body)
        await self._raise_for_status(response)
        trace["headers"] = now()

        answer = Answer(thinking)
        history = [answer]
        try:
            async for event in self._events(response):
                trace.setdefault("stream", now())
                text = answer.add(event)
                if not text and not answer.finished:
                    continue
                trace.setdefault("first", now())
                trace["last"] = now()
                yield Delta(
                    text=text,
                    token_ids=history,
                    finished=answer.finished,
                    num_cached_tokens=answer.cached_tokens,
                    prompt_tokens=answer.prompt_tokens,
                    answer_tokens=answer.answer_tokens,
                )
                history = []
                if answer.finished:
                    return
            # Some servers emit [DONE] after final usage chunk without another finish_reason.
            if not answer.finished and answer.text:
                answer.finished = True
                yield Delta(
                    text="",
                    token_ids=history,
                    finished=True,
                    num_cached_tokens=answer.cached_tokens,
                    prompt_tokens=answer.prompt_tokens,
                    answer_tokens=answer.answer_tokens,
                )
        finally:
            response.close()
            trace["closed"] = now()

    @staticmethod
    async def _raise_for_status(response):
        if response.status != 200:
            said = await response.text()
            raise OmlxError(f"oMLX answered {response.status}: {said[:300]}", response.status)

    @staticmethod
    async def _events(response):
        async for raw_line in response.content:
            line = raw_line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == b"[DONE]":
                continue
            event = json.loads(payload)
            if "error" in event:
                err = event["error"]
                msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                raise OmlxError(f"oMLX: {msg}")
            yield event


@contextlib.asynccontextmanager
async def client(argv=()):
    if sys.platform != "win32":
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    url = os.environ.get("OMLX_URL", "http://127.0.0.1:8001")
    model = os.environ.get("OMLX_MODEL", "")
    key = _discover_api_key()
    try:
        async with Engine(url, model, key) as engine:
            await engine.check()
            yield engine
    except OmlxError as error:
        sys.exit(str(error))
    except asyncio.CancelledError:
        sys.exit()


class Frames(RGBFrames):
    model = "qwen4"
    tokenizer = PieceTokenizer()

    def tokens(self, w, h):
        return ()


def bind(engine, options, previous=None):
    return Session, Frames(engine)


class Session(session.Session):
    optional_audio = True
    timestamp_logs = True
    context_type = Context

    def __init__(self, engine, link, frames, o):
        super().__init__(engine, link, frames, {**DEFAULTS, **o})

    @classmethod
    async def warm(cls, engine, frames, sizes, options, quiet, *, match_options=False):
        """Run a lightweight 1-frame warm-up to pre-load weights and vision encoder."""
        import numpy as np

        w, h = sizes[0] if sizes else (1280, 736)
        s = cls(engine, quiet, frames, {**(options if match_options else {}), "max_tokens": 24, "sizes": [[w, h]]})
        s._say(0, 0, "Click the center of the screen.")
        base = np.full((h, w, 3), 32, np.uint8)
        body = wire.whole(bytearray(base.tobytes()))
        task = asyncio.create_task(s.run())
        try:
            s._pixels(now(), wire.frame(0, 0, wire.NONE, w, h, 0, body))
            for _ in range(120):
                if any("first" in x for x in s.log):
                    break
                await asyncio.sleep(0.1)
        finally:
            s.closed = True
            s.wake.set()
            await task
        turns = [x for x in s.log if "first" in x]
        times = ", ".join(f"{x['first'] - (x['got'] or x['p']):.0f}" for x in turns)
        print(f"oMLX warm-up {w}x{h}: {len(turns)} turn(s), first token: {times or 'n/a'} ms", flush=True)

    def _settings(self):
        super()._settings()
        self.link.send(wire.LOG, wire.ctrl(units=self.units, after_input_ms=self.settle))
        self.history_room = max(8192, self.engine.context - int(self.o.get("max_tokens", 256)) - 2500)
        self.full = min(self.full, self.history_room)

    def _control(self, t, m, **options):
        super()._control(t, m, **options)
        if "did" in m:
            self.need_at = now()

    def fresh(self, f):
        if not super().fresh(f):
            return False
        done = self.done_at.get(self.need)
        return not self.after or done is None or f.t >= done + self.settle - 1

    def _request(self, ids, at, max_tokens):
        return self.engine.generate(
            self.ctx._last_messages,
            max_tokens,
            self.sample,
            thinking=self.ctx.effort != "off",
        )

    async def _prefetch(self):
        pass

    def _cut(self):
        cut = self.ctx.cut
        while self.ctx.shown(cut) > self.keep[0]:
            cut += 1
        return cut

    async def turn(self, f):
        if f is not None and "keep" not in self.o:
            self.keep = KEEP_SCREENSHOTS, self._most_screenshots(f)
        await super().turn(f)
        self._drop_pixels()

    def _most_screenshots(self, f):
        small = image_tokens(*(self.small or (f.w, f.h)))
        full = image_tokens(f.w, f.h) * (self.full_keep + 1)
        return max(KEEP_SCREENSHOTS + 2, (MAX_IMAGE_TOKENS - full) // max(1, small) - self.full_keep)

    def _drop_pixels(self):
        c = self.ctx
        for i, turn in enumerate(c.turns):
            collapsed = i < c.cut
            became_small = turn.small is not None and i < c.full_from
            if turn.frame is not None and (collapsed or became_small):
                turn.frame.raw = None
                turn.frame._jpeg_url = None
            if turn.small is not None and collapsed:
                turn.small.raw = None
                turn.small._jpeg_url = None
