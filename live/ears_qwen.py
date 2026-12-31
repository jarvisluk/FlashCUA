"""Lightweight VAD + Keep-Alive HTTP bridge to a Qwen3-ASR-ANE server.

Implements the same Unix domain socket protocol as live/ears.py:
  In:  [u32 length][f64 last_sample_time_ms][16 kHz mono int16 PCM]; length 0 = new session.
  Out: JSON lines: {"sentence": text, "last": last_sound_ms, "end": end_ms}

Uses a single persistent aiohttp ClientSession (TLS Keep-Alive) so consecutive
utterances skip TCP/TLS handshakes.
"""

import asyncio
import io
import json
import os
import struct
import sys
import time
import wave
from pathlib import Path

import aiohttp
import numpy as np

SAMPLE_RATE = 16000
SILENCE_MS = float(os.environ.get("SILENCE_MS", "350"))
MIN_SPEECH_MS = float(os.environ.get("MIN_SPEECH_MS", "250"))
MAX_UTTERANCE_MS = float(os.environ.get("MAX_UTTERANCE_MS", "15000"))
PREROLL_MS = 300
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


class EnergyVAD:
    """Adaptive room-noise floor VAD operating on 10 ms (160-sample) chunks."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.floor = -60.0
        self.loud = 0
        self.talking = False
        self.first_sound = 0.0
        self.last_sound = 0.0
        self.odd = np.zeros(0, dtype=np.float32)
        self.preroll = []
        self.preroll_samples = 0
        self.speech_chunks = []
        self.speech_samples = 0

    def feed(self, pcm_int16: bytes, t_ms: float):
        """Feed PCM bytes and return (wav_bytes, last_sound_ms, end_ms) if an utterance ended."""
        x = np.frombuffer(pcm_int16, dtype=np.int16).astype(np.float32) / 32768.0
        if x.size == 0:
            return None

        was_talking = self.talking
        merged = np.concatenate([self.odd, x])
        n_frames = len(merged) // 160
        self.odd = merged[n_frames * 160 :]

        for i in range(n_frames):
            frame = merged[i * 160 : (i + 1) * 160]
            at = t_ms - (len(merged) - (i + 1) * 160) / 16.0
            db = 10.0 * np.log10(float(np.mean(frame * frame)) + 1e-10)
            if db < self.floor:
                self.floor = db * 0.3 + self.floor * 0.7
            else:
                self.floor = min(self.floor + 0.02, -30.0)
            on = db > max(self.floor + 12.0, -52.0)
            self.loud = self.loud + 1 if on else 0
            if self.loud >= 3 and not self.talking:
                self.talking = True
                self.first_sound = at
                self.last_sound = at
            if on and self.talking:
                self.last_sound = at

        if not self.talking:
            self.preroll.append(pcm_int16)
            self.preroll_samples += len(pcm_int16) // 2
            max_preroll = int(PREROLL_MS * SAMPLE_RATE / 1000)
            while self.preroll and self.preroll_samples - len(self.preroll[0]) // 2 > max_preroll:
                self.preroll_samples -= len(self.preroll.pop(0)) // 2
            return None

        if not was_talking and self.talking:
            self.speech_chunks = list(self.preroll)
            self.speech_samples = self.preroll_samples
            self.preroll.clear()
            self.preroll_samples = 0

        self.speech_chunks.append(pcm_int16)
        self.speech_samples += len(pcm_int16) // 2

        quiet_ms = t_ms - self.last_sound
        speech_ms = self.speech_samples * 1000.0 / SAMPLE_RATE
        if quiet_ms >= SILENCE_MS or speech_ms >= MAX_UTTERANCE_MS:
            raw = b"".join(self.speech_chunks)
            last_s = self.last_sound
            # Reset utterance state while preserving learned room noise floor
            floor = self.floor
            self.reset()
            self.floor = floor
            if speech_ms < MIN_SPEECH_MS:
                return None
            return pcm_to_wav(raw), last_s, t_ms

        return None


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

    async with aiohttp.ClientSession(connector=connector, headers=headers, timeout=timeout) as http:
        # Warm TCP/TLS connection so first utterance is fast
        try:
            health_url = ASR_URL.rsplit("/v1/", 1)[0] + "/health"
            async with http.get(health_url) as r:
                await r.read()
        except Exception:
            pass

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            vad = EnergyVAD()
            pending = set()

            async def emit(wav_bytes: bytes, last_s: float, end_t: float):
                try:
                    text, ms = await transcribe(http, wav_bytes)
                    if text:
                        print(f"ears_qwen: {ms:.0f} ms -> {text}", flush=True)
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
                        vad.reset()
                        continue
                    payload = await reader.readexactly(n)
                    if n < 8:
                        continue
                    (t_ms,) = struct.unpack("<d", payload[:8])
                    pcm = payload[8:]
                    result = vad.feed(pcm, t_ms)
                    if result is not None:
                        wav_bytes, last_s, end_t = result
                        task = asyncio.create_task(emit(wav_bytes, last_s, end_t))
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
        print(f"ears_qwen ready: {ASR_URL} (lang={ASR_LANGUAGE}, silence={SILENCE_MS:.0f}ms)", flush=True)
        async with srv:
            await srv.serve_forever()


if __name__ == "__main__":
    asyncio.run(run_server(sys.argv[1]))
