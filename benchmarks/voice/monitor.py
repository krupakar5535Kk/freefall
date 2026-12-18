"""WAV metadata verification, process CPU/RAM polling, and whisper.cpp log parsing."""

from __future__ import annotations

import re
import statistics
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

from freefall.audio import read_wav

_RE_N_CTX = re.compile(r"whisper_model_load:\s+n_audio_ctx\s*=\s*(\d+)")
_RE_THREADS = re.compile(r"system_info:\s+n_threads\s*=\s*(\d+)\s*/\s*(\d+)")
_RE_AUTO_LANG = re.compile(r"auto-detected language:\s*([a-z]{2,3})\s*\(p\s*=\s*([0-9.]+)\)")
_RE_LOAD_MS = re.compile(r"whisper_print_timings:\s+load time\s*=\s*([0-9.]+)\s*ms")
_RE_MEL_MS = re.compile(r"whisper_print_timings:\s+mel time\s*=\s*([0-9.]+)\s*ms")
_RE_ENCODE_MS = re.compile(r"whisper_print_timings:\s+encode time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*runs")
_RE_DECODE_MS = re.compile(r"whisper_print_timings:\s+decode time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*runs")
_RE_FALLBACKS = re.compile(r"whisper_print_timings:\s+fallbacks\s*=\s*(\d+)\s*p\s*/\s*(\d+)\s*h")
_RE_TOTAL_MS = re.compile(r"whisper_print_timings:\s+total time\s*=\s*([0-9.]+)\s*ms")


def inspect_wav(path: Path) -> dict[str, Any]:
    """Validate and summarize a user-supplied WAV file using Freefall's PCM16 reader."""
    if not path.is_file():
        return {"exists": False, "valid": False, "error": f"missing audio file: {path.name}"}
    try:
        with wave.open(str(path), "rb") as w:
            rate = w.getframerate()
            channels = w.getnchannels()
            sampwidth = w.getsampwidth()
            frames = w.getnframes()
        pcm, effective_rate = read_wav(path)
    except (wave.Error, ValueError, OSError) as exc:
        return {"exists": True, "valid": False, "error": str(exc), "size_bytes": path.stat().st_size}

    dur_s = (frames / rate) if rate > 0 else 0.0
    notes: list[str] = []
    if channels != 1:
        notes.append(f"{channels}ch input downmixed to mono")
    if rate != 24000:
        notes.append(f"{rate} Hz (resampled to 16000 Hz before Whisper)")
    return {
        "exists": True,
        "valid": True,
        "sample_rate_hz": effective_rate,
        "channels": channels,
        "sampwidth_bytes": sampwidth,
        "frames": frames,
        "pcm_bytes": len(pcm),
        "duration_s": round(dur_s, 3),
        "size_bytes": path.stat().st_size,
        "format_note": "; ".join(notes) if notes else "24 kHz mono PCM16 (native Freefall format)",
    }


def sample_processes(pids: list[int]) -> dict[int, dict[str, Any]]:
    """Sample RSS (MB) and %CPU for living PIDs via `ps`."""
    alive = [str(p) for p in pids if p and p > 0]
    if not alive:
        return {}
    proc = subprocess.run(
        ["ps", "-o", "pid=,rss=,%cpu=,comm=", "-p", ",".join(alive)],
        capture_output=True,
        text=True,
        check=False,
    )
    snap: dict[int, dict[str, Any]] = {}
    for line in proc.stdout.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            rss_kb = int(parts[1])
            cpu_pct = float(parts[2])
        except ValueError:
            continue
        comm = Path(parts[3]).name if len(parts) > 3 else str(pid)
        snap[pid] = {"rss_mb": round(rss_kb / 1024.0, 2), "cpu_pct": cpu_pct, "comm": comm}
    return snap


class ProcessMonitor:
    """Poll PIDs on a background thread during an inference turn or full benchmark."""

    def __init__(
        self,
        pids: list[int],
        *,
        interval_s: float = 0.1,
        sampler: Callable[[list[int]], dict[int, dict[str, Any]]] = sample_processes,
    ):
        self.pids = [p for p in pids if p > 0]
        self.interval_s = interval_s
        self.sampler = sampler
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.rows: list[dict[str, Any]] = []

    def __enter__(self) -> ProcessMonitor:
        if self.pids:
            # Capture an initial point synchronously so fast calls have at least one sample.
            first = self.sampler(self.pids)
            if first:
                self.rows.append({"t": time.monotonic(), "procs": first})
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            snap = self.sampler(self.pids)
            if snap:
                self.rows.append({"t": time.monotonic(), "procs": snap})

    def summary(self) -> dict[str, Any]:
        """Summarize per-PID and combined RSS/CPU metrics across collected samples."""
        if not self.rows:
            return {"samples": 0, "per_pid": {}, "combined_peak_rss_mb": 0.0, "combined_peak_cpu_pct": 0.0}

        per_pid: dict[str, Any] = {}
        seen_pids = sorted({pid for row in self.rows for pid in row["procs"]})
        for pid in seen_pids:
            rss = [row["procs"][pid]["rss_mb"] for row in self.rows if pid in row["procs"]]
            cpu = [row["procs"][pid]["cpu_pct"] for row in self.rows if pid in row["procs"]]
            comm = next(
                (row["procs"][pid].get("comm") for row in reversed(self.rows) if pid in row["procs"]),
                str(pid),
            )
            per_pid[str(pid)] = {
                "comm": comm,
                "samples": len(rss),
                "idle_rss_mb": rss[0],
                "peak_rss_mb": max(rss),
                "mean_rss_mb": round(statistics.mean(rss), 2),
                "peak_cpu_pct": max(cpu),
                "mean_cpu_pct": round(statistics.mean(cpu), 1),
            }

        combined_rss = [sum(info["rss_mb"] for info in row["procs"].values()) for row in self.rows]
        combined_cpu = [sum(info["cpu_pct"] for info in row["procs"].values()) for row in self.rows]
        return {
            "samples": len(self.rows),
            "per_pid": per_pid,
            "combined_peak_rss_mb": round(max(combined_rss), 2),
            "combined_peak_cpu_pct": round(max(combined_cpu), 1),
        }


def parse_whisper_timings(log_text: str) -> dict[str, Any]:
    """Extract thread count, audio context, auto-detected languages, and timing lines."""
    auto_langs = [
        {"language": m.group(1), "probability": float(m.group(2))} for m in _RE_AUTO_LANG.finditer(log_text or "")
    ]
    n_ctx_matches = _RE_N_CTX.findall(log_text or "")
    threads_matches = _RE_THREADS.findall(log_text or "")
    load_matches = _RE_LOAD_MS.findall(log_text or "")
    mel_matches = _RE_MEL_MS.findall(log_text or "")
    enc_matches = _RE_ENCODE_MS.findall(log_text or "")
    dec_matches = _RE_DECODE_MS.findall(log_text or "")
    fb_matches = _RE_FALLBACKS.findall(log_text or "")
    tot_matches = _RE_TOTAL_MS.findall(log_text or "")

    out: dict[str, Any] = {"auto_detected_languages": auto_langs}
    if n_ctx_matches:
        out["n_audio_ctx"] = int(n_ctx_matches[-1])
    if threads_matches:
        out["n_threads"] = int(threads_matches[-1][0])
        out["total_hw_threads"] = int(threads_matches[-1][1])
    if load_matches:
        out["load_time_ms"] = float(load_matches[-1])
    if mel_matches:
        out["mel_time_ms"] = float(mel_matches[-1])
    if enc_matches:
        ms, runs = float(enc_matches[-1][0]), int(enc_matches[-1][1])
        out["encode_time_ms"] = ms
        out["encode_runs"] = runs
        out["encode_per_run_ms"] = round(ms / runs, 2) if runs > 0 else 0.0
    if dec_matches:
        ms, runs = float(dec_matches[-1][0]), int(dec_matches[-1][1])
        out["decode_time_ms"] = ms
        out["decode_runs"] = runs
        out["decode_per_run_ms"] = round(ms / runs, 2) if runs > 0 else 0.0
    if fb_matches:
        out["fallbacks_prompt"] = int(fb_matches[-1][0])
        out["fallbacks_hist"] = int(fb_matches[-1][1])
    if tot_matches:
        out["total_time_ms"] = float(tot_matches[-1])
    return out
