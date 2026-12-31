"""Lightweight WebRTC-VAD + Keep-Alive HTTP bridge to a Qwen3-ASR-ANE server.

Implements the same Unix domain socket protocol as live/ears.py:
  In:  [u32 length][f64 last_sample_time_ms][16 kHz mono int16 PCM]; length 0 = new session.
  Out: JSON lines: {"sentence": text, "last": last_sound_ms, "end": end_ms}

Uses WebRTC VAD (mode 3, aggressive speech-only filtering) gated by a
frozen-during-speech room noise floor (capped <= -45 dB) so ambient noise
and consecutive sentences never cause threshold drift or runaway buffers.
A single persistent aiohttp ClientSession with idle /health keep-alive skips
TCP/TLS handshakes across utterances.
"""

import asyncio
import io
import json
import os
import struct
import sys
import time
import wave
from collections import deque
from pathlib import Path

import aiohttp
import numpy as np

try:
    import webrtcvad
except ImportError:
    webrtcvad = None

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 320 samples
FRAME_BYTES = FRAME_SAMPLES * 2  # 640 bytes (int16)

SILENCE_MS = float(os.environ.get("SILENCE_MS", "350"))
MIN_VOICED_MS = float(os.environ.get("MIN_VOICED_MS", "200"))
MAX_UTTERANCE_MS = float(os.environ.get("MAX_UTTERANCE_MS", "8000"))
PREROLL_FRAMES = int(os.environ.get("PREROLL_MS", "240")) // FRAME_MS
TRAIL_KEEP_FRAMES = int(os.environ.get("TRAIL_KEEP_MS", "120")) // FRAME_MS
VAD_MODE = int(os.environ.get("VAD_MODE", "3"))
FLOOR_CAP_DB = float(os.environ.get("VAD_FLOOR_CAP_DB", "-45.0"))
KEEPALIVE_PING_S = float(os.environ.get("QWEN_KEEPALIVE_PING_S", "45"))

ASR_URL = os.environ.get(
    "QWEN_ASR_URL",
    "https://junrongs-mac-mini.kooka-haddock.ts.net:8765/v1/audio/transcriptions",
)
ASR_MODEL = os.environ.get("QWEN_ASR_MODEL", "Qwen3-ASR-1.7B-CoreAI-ANE")
ASR_LANGUAGE = os.environ.get("QWEN_ASR_LANGUAGE", "zh")
TOKEN_FILE = Path(
    os.path.expanduser(os.environ.get("QWEN_ASR_TOKEN_FILE", "~/.config/qwen3-asr-ane/token"))
)


def load_token() -> str:
    env_tok = os.environ.get("QWEN_ASR_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if TOKEN_FILE.is_file():
        return TOKEN_FILE.read_text(encoding="utf-8").strip()
    return ""


def pcm_to_wav(pcm_bytes: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class SpeechVAD:
    """20 ms frame-based WebRTC VAD + non-drifting energy gate."""

    def __init__(self):
        self.webrtc = webrtcvad.Vad(VAD_MODE) if webrtcvad is not None else None
        self.floor = -60.0
        self.reset(keep_floor=False)

    def reset(self, keep_floor: bool = False):
        if not keep_floor:
            self.floor = -60.0
            self.rem = bytearray()
        else:
            self.floor = min(self.floor, FLOOR_CAP_DB)
        self.preroll: deque[bytes] = deque(maxlen=max(1, PREROLL_FRAMES))
        self.talking = False
        self.loud_streak = 0
        self.voiced_frames = 0
        self.trailing_quiet_frames = 0
        self.last_sound = 0.0
        self.speech_frames: list[bytes] = []

    def _is_speech(self, frame_bytes: bytes) -> bool:
        samples = np.frombuffer(frame_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        db = 10.0 * np.log10(float(np.mean(samples * samples)) + 1e-10)

        # Adapt room noise floor ONLY while silent; freeze during speech and cap at FLOOR_CAP_DB
        if not self.talking:
            if db < self.floor:
                self.floor = db * 0.25 + self.floor * 0.75
            else:
                self.floor = min(self.floor + 0.01, FLOOR_CAP_DB)

        if self.webrtc is not None:
            gate = max(self.floor + 8.0, -52.0)
            return db > gate and self.webrtc.is_speech(frame_bytes, SAMPLE_RATE)

        gate = max(self.floor + 10.0, -48.0)
        return db > gate

    def feed(self, pcm_int16: bytes, t_ms: float) -> list[tuple[bytes, float, float, float]]:
        """Feed PCM bytes and return list of completed (wav_bytes, last_sound_ms, end_ms, dur_s)."""
        if not pcm_int16:
            return []

        self.rem.extend(pcm_int16)
        n_frames = len(self.rem) // FRAME_BYTES
        if n_frames == 0:
            return []

        emitted: list[tuple[bytes, float, float, float]] = []
        # t_ms is the timestamp of the last sample currently in self.rem
        rem_tail_ms = (len(self.rem) % FRAME_BYTES) / 2.0 * 1000.0 / SAMPLE_RATE
        chunk_buf = bytes(self.rem[: n_frames * FRAME_BYTES])
        del self.rem[: n_frames * FRAME_BYTES]

        for i in range(n_frames):
            start = i * FRAME_BYTES
            frame_bytes = chunk_buf[start : start + FRAME_BYTES]
            frames_after = n_frames - 1 - i
            frame_end_ms = t_ms - rem_tail_ms - frames_after * FRAME_MS

            on = self._is_speech(frame_bytes)

            if not self.talking:
                if on:
                    self.loud_streak += 1
                    self.preroll.append(frame_bytes)
                    if self.loud_streak >= 3:
                        self.talking = True
                        self.speech_frames = list(self.preroll)
                        self.preroll.clear()
                        self.voiced_frames = self.loud_streak
                        self.trailing_quiet_frames = 0
                        self.last_sound = frame_end_ms
                else:
                    self.loud_streak = 0
                    self.preroll.append(frame_bytes)
                continue

            # Currently in an utterance
            self.speech_frames.append(frame_bytes)
            if on:
                self.voiced_frames += 1
                self.trailing_quiet_frames = 0
                self.last_sound = frame_end_ms
            else:
                self.trailing_quiet_frames += 1

            quiet_ms = self.trailing_quiet_frames * FRAME_MS
            total_ms = len(self.speech_frames) * FRAME_MS
            if quiet_ms >= SILENCE_MS or total_ms >= MAX_UTTERANCE_MS:
                frames = self.speech_frames
                # Trim excess trailing silence so Qwen3-ASR doesn't process dead air
                trim = max(0, self.trailing_quiet_frames - TRAIL_KEEP_FRAMES)
                if trim > 0 and trim < len(frames):
                    frames = frames[:-trim]
                voiced_ms = self.voiced_frames * FRAME_MS
                last_s = self.last_sound
                self.reset(keep_floor=True)
                if voiced_ms >= MIN_VOICED_MS and frames:
                    raw = b"".join(frames)
                    dur_s = len(frames) * FRAME_MS / 1000.0
                    emitted.append((pcm_to_wav(raw), last_s, frame_end_ms, dur_s))

        return emitted


async def transcribe(http: aiohttp.ClientSession, wav_bytes: bytes) -> tuple[str, float]:
    form = aiohttp.FormData()
    form.add_field("file", wav_bytes, filename="audio.wav", content_type="audio/wav")
    form.add_field("model", ASR_MODEL)
    if ASR_LANGUAGE:
        form.add_field("language", ASR_LANGUAGE)
    t0 = time.perf_counter()
    async with http.post(ASR_URL, data=form) as resp:
        body = await resp.text()
        ms = (time.perf_counter() - t0) * 1000.0
        if resp.status != 200:
            raise RuntimeError(f"ASR HTTP {resp.status}: {body[:200]}")
        data = json.loads(body)
        return (data.get("text") or "").strip(), ms


async def run_server(sock_path: str):
    token = load_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    connector = aiohttp.TCPConnector(keepalive_timeout=60, limit=4)
    timeout = aiohttp.ClientTimeout(total=15)
    health_url = ASR_URL.rsplit("/v1/", 1)[0] + "/health"
    last_http_ts = time.monotonic()

    async with aiohttp.ClientSession(connector=connector, headers=headers, timeout=timeout) as http:
        async def ping_health():
            nonlocal last_http_ts
            try:
                async with http.get(health_url) as r:
                    await r.read()
                last_http_ts = time.monotonic()
            except Exception:
                pass

        await ping_health()

        async def keepalive_loop():
            while True:
                await asyncio.sleep(KEEPALIVE_PING_S)
                if time.monotonic() - last_http_ts >= KEEPALIVE_PING_S - 1.0:
                    await ping_health()

        ka_task = asyncio.create_task(keepalive_loop())

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            vad = SpeechVAD()
            pending = set()

            async def emit(wav_bytes: bytes, last_s: float, end_t: float, dur_s: float):
                nonlocal last_http_ts
                try:
                    text, ms = await transcribe(http, wav_bytes)
                    last_http_ts = time.monotonic()
                    if text:
                        print(f"ears_qwen: {ms:.0f} ms (audio={dur_s:.2f}s) -> {text}", flush=True)
                        msg = json.dumps({"sentence": text, "last": last_s, "end": end_t}) + "\n"
                        writer.write(msg.encode("utf-8"))
                        await writer.drain()
                except Exception as e:
                    print(f"ears_qwen error: {e}", flush=True)

            try:
                while True:
                    hdr = await reader.readexactly(4)
                    n = struct.unpack("<I", hdr)[0]
                    if n == 0:
                        vad.reset(keep_floor=False)
                        continue
                    payload = await reader.readexactly(n)
                    if n < 8:
                        continue
                    (t_ms,) = struct.unpack("<d", payload[:8])
                    pcm = payload[8:]
                    for wav_bytes, last_s, end_t, dur_s in vad.feed(pcm, t_ms):
                        task = asyncio.create_task(emit(wav_bytes, last_s, end_t, dur_s))
                        pending.add(task)
                        task.add_done_callback(pending.discard)
            except (asyncio.IncompleteReadError, ConnectionError):
                pass
            finally:
                for task in list(pending):
                    task.cancel()
                writer.close()

        path = Path(sock_path)
        path.unlink(missing_ok=True)
        srv = await asyncio.start_unix_server(handle, path=str(path))
        vad_name = f"webrtcvad(mode={VAD_MODE})" if webrtcvad is not None else "energy-fallback"
        print(
            f"ears_qwen ready: {ASR_URL} (vad={vad_name}, lang={ASR_LANGUAGE}, "
            f"silence={SILENCE_MS:.0f}ms, max={MAX_UTTERANCE_MS:.0f}ms)",
            flush=True,
        )
        try:
            async with srv:
                await srv.serve_forever()
        finally:
            ka_task.cancel()


if __name__ == "__main__":
    asyncio.run(run_server(sys.argv[1]))
