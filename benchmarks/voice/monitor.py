"""Approved dataset confinement, WAV validation, process polling, and whisper.cpp log parsing."""

from __future__ import annotations

import re
import statistics
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable, Sequence

from freefall.audio import read_wav
from freefall.audio.utterance import heard_speech

PREFERRED_SAMPLE_RATE_HZ = 24_000
ACCEPTED_SAMPLE_RATES_HZ = frozenset({8000, 16000, 22050, 24000, 44100, 48000})
MAX_DATASET_DURATION_S = 120.0  # Matches Session.MAX_TALK_S

_RE_N_CTX = re.compile(r"whisper_model_load:\s+n_audio_ctx\s*=\s*(\d+)")
_RE_THREADS = re.compile(r"system_info:\s+n_threads\s*=\s*(\d+)\s*/\s*(\d+)")
_RE_AUTO_LANG = re.compile(r"auto-detected language:\s*([a-z]{2,3})\s*\(p\s*=\s*([0-9.]+)\)")
_RE_LOAD_MS = re.compile(r"whisper_print_timings:\s+load time\s*=\s*([0-9.]+)\s*ms")
_RE_MEL_MS = re.compile(r"whisper_print_timings:\s+mel time\s*=\s*([0-9.]+)\s*ms")
_RE_ENCODE_MS = re.compile(r"whisper_print_timings:\s+encode time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*runs")
_RE_DECODE_MS = re.compile(r"whisper_print_timings:\s+decode time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*runs")
_RE_FALLBACKS = re.compile(r"whisper_print_timings:\s+fallbacks\s*=\s*(\d+)\s*p\s*/\s*(\d+)\s*h")
_RE_TOTAL_MS = re.compile(r"whisper_print_timings:\s+total time\s*=\s*([0-9.]+)\s*ms")


class ApprovedAudioError(ValueError):
    """Raised when a dataset path escapes the approved local audio directory."""


def validate_manifest_audio_relpath(raw_path: str) -> Path:
    """Validate that a manifest audio path is a strict relative `.wav` path."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ApprovedAudioError("audio path must be a non-empty string")
    if "\x00" in raw_path:
        raise ApprovedAudioError("audio path contains NUL byte")
    stripped = raw_path.strip()
    if stripped.startswith("~") or (len(stripped) >= 2 and stripped[1] == ":"):
        raise ApprovedAudioError(f"audio path must be relative to the dataset directory (got {raw_path!r})")
    rel = Path(stripped)
    if rel.is_absolute():
        raise ApprovedAudioError(f"absolute audio path is not allowed (got {raw_path!r})")
    if ".." in rel.parts:
        raise ApprovedAudioError(f"parent traversal ('..') is not allowed in audio path (got {raw_path!r})")
    if rel.suffix.lower() != ".wav":
        raise ApprovedAudioError(f"audio file must have .wav extension (got {raw_path!r})")
    return rel


def validate_approved_audio_dir(
    audio_dir: Path,
    *,
    allowed_roots: Sequence[Path] | None = None,
) -> Path:
    """Validate the approved audio directory itself before resolving sample paths."""
    raw = audio_dir.expanduser()
    if raw.is_symlink():
        raise ApprovedAudioError(f"approved audio directory must not be a symlink: {audio_dir}")
    if raw.exists() and not raw.is_dir():
        raise ApprovedAudioError(f"approved audio path is not a directory: {audio_dir}")

    resolved = raw.resolve(strict=False)
    home = Path.home().resolve(strict=False)
    forbidden = {home, home.parent}
    if resolved.anchor:
        forbidden.add(Path(resolved.anchor))
    if resolved == resolved.parent or resolved in forbidden:
        raise ApprovedAudioError(f"refusing overly broad directory as approved audio dataset: {resolved}")

    if allowed_roots:
        roots = [r.expanduser().resolve(strict=False) for r in allowed_roots]
        if not any(resolved.is_relative_to(r) for r in roots):
            raise ApprovedAudioError(f"audio directory {resolved} is outside allowed roots")
    return resolved


def resolve_approved_audio_path(
    audio_dir: Path,
    sample: dict[str, Any],
    *,
    allowed_roots: Sequence[Path] | None = None,
) -> Path:
    """Resolve one manifest sample strictly inside `audio_dir`, rejecting traversal and symlinks."""
    approved_dir = validate_approved_audio_dir(audio_dir, allowed_roots=allowed_roots)
    raw_rel = sample.get("audio_path") or sample.get("filename") or ""
    rel = validate_manifest_audio_relpath(raw_rel)
    if sample.get("audio_path") and sample.get("filename"):
        if rel.name != validate_manifest_audio_relpath(sample["filename"]).name:
            raise ApprovedAudioError(f"{sample.get('id', '?')}: filename does not match audio_path basename")

    cur = approved_dir
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ApprovedAudioError(f"symlink inside dataset directory is not allowed: {cur}")

    resolved = cur.resolve(strict=False)
    if resolved == approved_dir or not resolved.is_relative_to(approved_dir):
        raise ApprovedAudioError(f"audio path escapes approved dataset directory: {raw_rel!r}")
    return cur


def inspect_wav(path: Path) -> dict[str, Any]:
    """Validate format, rate, channels, duration, existence, and speech energy of a WAV."""
    if not path.is_file():
        return {"exists": False, "valid": False, "has_speech": False, "error": f"missing audio file: {path.name}"}
    try:
        with wave.open(str(path), "rb") as w:
            comptype = w.getcomptype()
            rate = w.getframerate()
            channels = w.getnchannels()
            sampwidth = w.getsampwidth()
            frames = w.getnframes()
        if comptype != "NONE":
            raise ValueError(f"compressed WAV not supported (comptype={comptype!r})")
        if rate <= 0:
            raise ValueError(f"invalid WAV sample rate: {rate}")
        if channels <= 0:
            raise ValueError(f"invalid WAV channel count: {channels}")
        if frames <= 0:
            raise ValueError("empty WAV (0 audio frames)")
        pcm, effective_rate = read_wav(path)
    except (wave.Error, ValueError, OSError) as exc:
        return {
            "exists": True,
            "valid": False,
            "has_speech": False,
            "error": str(exc),
            "size_bytes": path.stat().st_size,
        }

    dur_s = frames / rate
    within_max = dur_s <= MAX_DATASET_DURATION_S
    accepted_rate = rate in ACCEPTED_SAMPLE_RATES_HZ
    has_speech = heard_speech(pcm, effective_rate)

    if not accepted_rate:
        return {
            "exists": True,
            "valid": False,
            "has_speech": has_speech,
            "sample_rate_hz": effective_rate,
            "channels": channels,
            "sampwidth_bytes": sampwidth,
            "frames": frames,
            "duration_s": round(dur_s, 3),
            "within_max_duration": within_max,
            "accepted_rate": False,
            "size_bytes": path.stat().st_size,
            "error": f"unsupported WAV sample rate {rate} Hz; expected one of {sorted(ACCEPTED_SAMPLE_RATES_HZ)}",
        }

    if not within_max:
        return {
            "exists": True,
            "valid": False,
            "has_speech": has_speech,
            "sample_rate_hz": effective_rate,
            "channels": channels,
            "sampwidth_bytes": sampwidth,
            "frames": frames,
            "duration_s": round(dur_s, 3),
            "within_max_duration": False,
            "accepted_rate": accepted_rate,
            "size_bytes": path.stat().st_size,
            "error": f"WAV duration {dur_s:.1f}s exceeds {MAX_DATASET_DURATION_S:.0f}s dataset limit",
        }

    notes: list[str] = []
    warnings: list[str] = []
    if channels != 1:
        notes.append(f"{channels}ch input downmixed to mono")
        warnings.append(f"non-mono WAV ({channels} channels; mono preferred)")
    if rate != PREFERRED_SAMPLE_RATE_HZ:
        notes.append(f"{rate} Hz (resampled to 16000 Hz before Whisper)")
        if rate != 16_000:
            warnings.append(f"sample rate {rate} Hz (24 kHz or 16 kHz preferred)")
    if not has_speech:
        warnings.append("no speech above -55.0 dBFS threshold")

    return {
        "exists": True,
        "valid": True,
        "has_speech": has_speech,
        "sample_rate_hz": effective_rate,
        "channels": channels,
        "sampwidth_bytes": sampwidth,
        "frames": frames,
        "pcm_bytes": len(pcm),
        "duration_s": round(dur_s, 3),
        "within_max_duration": True,
        "accepted_rate": True,
        "preferred_format": (channels == 1 and rate == PREFERRED_SAMPLE_RATE_HZ),
        "size_bytes": path.stat().st_size,
        "warnings": warnings,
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
