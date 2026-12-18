"""Isolated Phase 9 performance experiment specs and runners (non-destructive)."""

from __future__ import annotations

import asyncio
import copy
import math
import socket
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from freefall.audio import read_wav
from freefall.audio.early import EarlyTranscriber
from freefall.audio.sources import resample
from freefall.audio.stt import loopback_url, make_stt
from freefall.audio.utterance import clean_transcript, heard_speech
from freefall.config import Config

from .metrics import score_transcript
from .monitor import ProcessMonitor, inspect_wav, parse_whisper_timings, resolve_approved_audio_path

PCM24_RATE = 24_000
CHUNK_MS = 40
CHUNK_BYTES_24K = (PCM24_RATE * 2 * CHUNK_MS) // 1000  # 1920 bytes = 40 ms @ 24 kHz mono PCM16


def build_whisper_server_command(
    whisper_bin: Path,
    model_path: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8178,
    threads: int = 4,
    audio_ctx: int = 0,
    language: str = "auto",
) -> list[str]:
    """Build a strictly loopback whisper-server CLI invocation for one experiment arm."""
    if host not in ("127.0.0.1", "::1"):
        raise ValueError(f"whisper-server host must stay on loopback (got {host!r})")
    if threads < 1:
        raise ValueError(f"threads must be >= 1 (got {threads})")
    if audio_ctx < 0:
        raise ValueError(f"audio_ctx must be >= 0 (got {audio_ctx})")
    cmd = [
        str(whisper_bin),
        "--host",
        host,
        "--port",
        str(port),
        "--inference-path",
        "/v1/audio/transcriptions",
        "-l",
        language,
        "-t",
        str(threads),
        "-m",
        str(model_path),
    ]
    if audio_ctx > 0:
        cmd.extend(["-ac", str(audio_ctx)])
    return cmd


def free_loopback_port() -> int:
    """Allocate an ephemeral unused port bound on 127.0.0.1."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_whisper_server(
    whisper_bin: Path,
    model_path: Path,
    log_path: Path,
    *,
    port: int,
    threads: int = 4,
    audio_ctx: int = 0,
    startup_timeout_s: float = 30.0,
) -> tuple[subprocess.Popen[str], float, str]:
    """Start an isolated loopback whisper-server process and return (proc, load_s, base_url)."""
    if not whisper_bin.is_file():
        raise FileNotFoundError(f"whisper-server binary not found: {whisper_bin}")
    if not model_path.is_file():
        raise FileNotFoundError(f"whisper model not found: {model_path}")

    cmd = build_whisper_server_command(
        whisper_bin,
        model_path,
        host="127.0.0.1",
        port=port,
        threads=threads,
        audio_ctx=audio_ctx,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    log_f.close()  # child inherits fd

    base_url = f"http://127.0.0.1:{port}/v1"
    probe_url = f"http://127.0.0.1:{port}/"
    try:
        while time.perf_counter() - t0 < startup_timeout_s:
            if proc.poll() is not None:
                raise RuntimeError(f"whisper-server exited early with code {proc.returncode} (see {log_path})")
            try:
                with urllib.request.urlopen(probe_url, timeout=0.5) as resp:
                    if resp.status < 400:
                        return proc, round(time.perf_counter() - t0, 3), base_url
            except OSError:
                time.sleep(0.05)
        raise TimeoutError(f"whisper-server did not become ready within {startup_timeout_s}s")
    except Exception:
        stop_process(proc)
        raise


def stop_process(proc: subprocess.Popen[Any] | None, *, timeout_s: float = 8.0) -> float:
    """Terminate a spawned subprocess cleanly via SIGTERM, escalating only if stuck."""
    if proc is None or proc.poll() is not None:
        return 0.0
    t0 = time.perf_counter()
    proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)
    return round(time.perf_counter() - t0, 3)


def build_experiment_plan(
    experiment: str,
    *,
    whisper_bin: Path | None = None,
    model_path: Path | None = None,
    server_url: str = "http://127.0.0.1:8178/v1",
    port: int = 8178,
) -> dict[str, Any]:
    """Return non-destructive configuration and commands for each isolated comparison."""
    checked_url = loopback_url(server_url)
    bin_path = whisper_bin or Path("~/Library/Application Support/Freefall/whisper.cpp/build/bin/whisper-server")
    mdl_path = model_path or Path("~/Library/Application Support/Freefall/whisper-models/ggml-large-v3-turbo-q5_0.bin")

    specs = {
        "threads": {
            "name": "threads_4_vs_6",
            "title": "CPU Thread Count: 4 vs 6 threads",
            "production_defaults_modified": False,
            "requires_server_restart": True,
            "arms": [
                {
                    "id": "threads_4",
                    "label": "4 threads (whisper.cpp default)",
                    "threads": 4,
                    "audio_ctx": 0,
                    "command": build_whisper_server_command(bin_path, mdl_path, port=port, threads=4, audio_ctx=0),
                },
                {
                    "id": "threads_6",
                    "label": "6 threads (1 thread per physical core)",
                    "threads": 6,
                    "audio_ctx": 0,
                    "command": build_whisper_server_command(bin_path, mdl_path, port=port, threads=6, audio_ctx=0),
                },
            ],
            "metrics": [
                "startup_load_s",
                "mean_latency_ms",
                "median_latency_ms",
                "peak_rss_mb",
                "peak_cpu_pct",
                "wer",
                "cer",
            ],
        },
        "audio-ctx": {
            "name": "audio_ctx_default_vs_768",
            "title": "Encoder Audio Context: default (1500 / ~30 s) vs 768 (~15.4 s)",
            "production_defaults_modified": False,
            "requires_server_restart": True,
            "arms": [
                {
                    "id": "ac_default",
                    "label": "Default encoder context (-ac 0 / 1500 frames)",
                    "threads": 4,
                    "audio_ctx": 0,
                    "command": build_whisper_server_command(bin_path, mdl_path, port=port, threads=4, audio_ctx=0),
                },
                {
                    "id": "ac_768",
                    "label": "Bounded encoder context (-ac 768 / ~15.4 s max)",
                    "threads": 4,
                    "audio_ctx": 768,
                    "command": build_whisper_server_command(bin_path, mdl_path, port=port, threads=4, audio_ctx=768),
                },
            ],
            "metrics": [
                "startup_load_s",
                "mean_latency_ms",
                "encode_per_run_ms",
                "peak_rss_mb",
                "wer",
                "cer",
                "long_clip_truncation_warnings",
            ],
        },
        "early-stt": {
            "name": "early_stt_on_vs_off",
            "title": "Early Transcription: stt_early=on vs stt_early=off",
            "production_defaults_modified": False,
            "requires_server_restart": False,
            "server_url": checked_url,
            "arms": [
                {
                    "id": "early_off",
                    "label": "Early transcription disabled (stt_early='off')",
                    "stt_early": "off",
                    "pause_profile": "mid_pause",
                },
                {
                    "id": "early_on_release_pause",
                    "label": "Early transcription enabled, trailing release pause (350 ms)",
                    "stt_early": "on",
                    "pause_profile": "release_pause",
                },
                {
                    "id": "early_on_mid_pause",
                    "label": "Early transcription enabled, mid-utterance pause (350 ms) then resumed",
                    "stt_early": "on",
                    "pause_profile": "mid_pause",
                },
            ],
            "metrics": [
                "post_release_wait_ms",
                "total_wall_ms",
                "early_started",
                "early_used",
                "early_discarded",
                "wer",
                "cer",
            ],
        },
    }

    if experiment == "all":
        return {"experiments": [specs["threads"], specs["audio-ctx"], specs["early-stt"]]}
    if experiment not in specs:
        raise ValueError(f"unknown experiment {experiment!r}: choose threads, audio-ctx, early-stt, or all")
    return {"experiments": [specs[experiment]]}


def inject_pause_pcm24(pcm24: bytes, *, pause_ms: int = 350, profile: str = "release_pause") -> bytes:
    """Append or insert quiet PCM16 frames at 24 kHz for offline EarlyTranscriber simulation."""
    if pause_ms <= 0:
        return pcm24
    silence = b"\x00\x00" * ((PCM24_RATE * pause_ms) // 1000)
    if profile == "release_pause":
        return pcm24 + silence
    if profile == "mid_pause":
        # Split on a 2-byte PCM sample boundary near midpoint so early run triggers then is superseded.
        mid = (len(pcm24) // 4) * 2
        if mid == 0:
            return pcm24 + silence
        return pcm24[:mid] + silence + pcm24[mid:] + silence
    raise ValueError(f"unknown pause profile {profile!r}")


async def _simulate_early_utterance(
    pcm24: bytes,
    *,
    stt: Any,
    stt_early: str,
    pause_profile: str,
    pause_ms: int,
    chunk_sleep_s: float,
) -> dict[str, Any]:
    """Replay one utterance in 40 ms chunks through Freefall's EarlyTranscriber or off-path."""
    stream_pcm = inject_pause_pcm24(pcm24, pause_ms=pause_ms, profile=pause_profile)
    audio_buf = bytearray()
    early = EarlyTranscriber(stt, PCM24_RATE) if stt_early == "on" else None

    t_stream_start = time.perf_counter()
    for i in range(0, len(stream_pcm), CHUNK_BYTES_24K):
        piece = stream_pcm[i : i + CHUNK_BYTES_24K]
        audio_buf.extend(piece)
        if early is not None:
            early.feed(piece, audio_buf)
        if chunk_sleep_s > 0:
            await asyncio.sleep(chunk_sleep_s)

    t_release = time.perf_counter()
    text: str | None = None
    error_msg: str | None = None
    status = "ok"
    try:
        if early is not None:
            text = await early.take()
        if text is None:
            if heard_speech(bytes(audio_buf), PCM24_RATE):
                text = await stt.transcribe(bytes(audio_buf), PCM24_RATE)
            else:
                text = ""
                status = "silence_skipped"
    except Exception as exc:
        status = "timeout" if "timed out" in str(exc).lower() else "error"
        error_msg = str(exc)

    t_done = time.perf_counter()
    return {
        "status": status,
        "error": error_msg,
        "raw_hypothesis": text or "",
        "post_release_wait_ms": round((t_done - t_release) * 1000.0, 2),
        "total_wall_ms": round((t_done - t_stream_start) * 1000.0, 2),
        "early_started": early.stats.started if early else 0,
        "early_used": early.stats.used if early else 0,
        "early_discarded": early.stats.discarded if early else 0,
        "early_wait_ms": round(early.stats.wait_ms, 2) if early else 0.0,
    }


def run_early_stt_experiment(
    samples: list[dict[str, Any]],
    audio_dir: Path,
    *,
    server_url: str = "http://127.0.0.1:8178/v1",
    language: str = "expected",
    timeout_s: float = 120.0,
    pause_ms: int = 350,
    chunk_sleep_s: float = 0.04,
    server_pids: list[int] | None = None,
    allowed_roots: list[Path] | None = None,
    stt_factory: Callable[[Config], Any] | None = None,
) -> dict[str, Any]:
    """Compare stt_early='off' vs stt_early='on' without altering Config defaults."""
    checked_url = loopback_url(server_url)
    plan = build_experiment_plan("early-stt", server_url=checked_url)["experiments"][0]
    arm_results: list[dict[str, Any]] = []

    for arm in plan["arms"]:
        arm_rows: list[dict[str, Any]] = []
        with ProcessMonitor(server_pids or []) as mon:
            for sample in samples:
                wav_path = resolve_approved_audio_path(audio_dir, sample, allowed_roots=allowed_roots)
                wav_meta = inspect_wav(wav_path)
                if not wav_meta.get("valid"):
                    arm_rows.append(
                        {
                            "sample_id": sample["id"],
                            "status": "not_tested" if not wav_meta.get("exists") else "invalid_audio",
                            "error": wav_meta.get("error"),
                        }
                    )
                    continue
                pcm, rate = read_wav(wav_path)
                pcm24 = resample(pcm, rate, PCM24_RATE)
                lang = (
                    sample["expected_language"]
                    if language == "expected"
                    else ("" if language == "auto" else language)
                )
                cfg = copy.deepcopy(
                    Config(
                        stt="whisper-local",
                        stt_language=lang,
                        stt_local_timeout_s=timeout_s,
                        stt_early=arm["stt_early"],
                        base_urls={"whisper-local": checked_url},
                    )
                )
                engine = stt_factory(cfg) if stt_factory else make_stt("whisper-local", cfg)
                out = asyncio.run(
                    _simulate_early_utterance(
                        pcm24,
                        stt=engine,
                        stt_early=arm["stt_early"],
                        pause_profile=arm["pause_profile"],
                        pause_ms=pause_ms,
                        chunk_sleep_s=chunk_sleep_s,
                    )
                )
                row: dict[str, Any] = {
                    "sample_id": sample["id"],
                    "language": lang or "auto",
                    "duration_s": wav_meta["duration_s"],
                    **out,
                }
                if out["status"] == "ok":
                    row["score"] = score_transcript(
                        sample["ground_truth"],
                        out["raw_hypothesis"],
                        expected_script=sample["expected_script"],
                        expected_is_stop=sample.get("expected_is_stop"),
                    )
                    row["cleaned_hypothesis"] = clean_transcript(out["raw_hypothesis"])
                arm_rows.append(row)

        ok_rows = [r for r in arm_rows if r.get("status") == "ok"]
        waits = [r["post_release_wait_ms"] for r in ok_rows]
        arm_results.append(
            {
                "id": arm["id"],
                "label": arm["label"],
                "stt_early": arm["stt_early"],
                "pause_profile": arm["pause_profile"],
                "summary": {
                    "ok_count": len(ok_rows),
                    "mean_post_release_wait_ms": round(statistics.mean(waits), 2) if waits else None,
                    "median_post_release_wait_ms": round(statistics.median(waits), 2) if waits else None,
                    "early_started_total": sum(r.get("early_started", 0) for r in ok_rows),
                    "early_used_total": sum(r.get("early_used", 0) for r in ok_rows),
                    "early_discarded_total": sum(r.get("early_discarded", 0) for r in ok_rows),
                    "resources": mon.summary(),
                },
                "samples": arm_rows,
            }
        )

    baseline_wait = arm_results[0]["summary"]["mean_post_release_wait_ms"] if arm_results else None
    comparisons: list[dict[str, Any]] = []
    for arm in arm_results[1:]:
        wait = arm["summary"]["mean_post_release_wait_ms"]
        delta_ms = (
            round(wait - baseline_wait, 2)
            if wait is not None and baseline_wait is not None and math.isfinite(wait)
            else None
        )
        comparisons.append({"arm": arm["id"], "vs": arm_results[0]["id"], "mean_post_release_wait_delta_ms": delta_ms})

    return {
        "name": plan["name"],
        "title": plan["title"],
        "production_defaults_modified": False,
        "pause_ms": pause_ms,
        "chunk_sleep_s": chunk_sleep_s,
        "arms": arm_results,
        "comparisons": comparisons,
    }


def _opt_delta(new_val: float | None, base_val: float | None, ndigits: int) -> float | None:
    if new_val is None or base_val is None:
        return None
    return round(new_val - base_val, ndigits)


def summarize_server_comparison(
    experiment_name: str,
    title: str,
    arm_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare server arms (threads 4 vs 6, audio_ctx default vs 768) and flag truncations."""
    comparisons: list[dict[str, Any]] = []
    if len(arm_runs) >= 2:
        base = arm_runs[0]
        base_ms = base["summary"].get("mean_wall_ms")
        base_cer = base["summary"].get("mean_cer")
        base_wer = base["summary"].get("mean_wer")
        for challenger in arm_runs[1:]:
            ch_ms = challenger["summary"].get("mean_wall_ms")
            speedup = round(((base_ms - ch_ms) / base_ms) * 100.0, 2) if base_ms and ch_ms is not None else None
            ch_cer = challenger["summary"].get("mean_cer")
            ch_wer = challenger["summary"].get("mean_wer")
            comparisons.append(
                {
                    "arm": challenger["id"],
                    "vs": base["id"],
                    "mean_wall_ms_delta": _opt_delta(ch_ms, base_ms, 2),
                    "latency_change_pct": speedup,
                    "mean_cer_delta": _opt_delta(ch_cer, base_cer, 4),
                    "mean_wer_delta": _opt_delta(ch_wer, base_wer, 4),
                }
            )

    truncation_warnings: list[dict[str, Any]] = []
    if experiment_name == "audio_ctx_default_vs_768" and len(arm_runs) >= 2:
        base_by_key = {
            (s["sample_id"], s["language"]): s
            for s in arm_runs[0].get("samples", [])
            if s.get("status") == "ok"
        }
        for s in arm_runs[1].get("samples", []):
            if s.get("status") != "ok":
                continue
            b = base_by_key.get((s["sample_id"], s["language"]))
            if not b:
                continue
            cer_diff = s["score"]["cer"] - b["score"]["cer"]
            word_drop = b["score"]["hyp_words"] - s["score"]["hyp_words"]
            if (s.get("duration_s", 0.0) > 14.5 and word_drop > 0) or cer_diff > 0.05:
                truncation_warnings.append(
                    {
                        "sample_id": s["sample_id"],
                        "language": s["language"],
                        "duration_s": s.get("duration_s"),
                        "base_words": b["score"]["hyp_words"],
                        "ac768_words": s["score"]["hyp_words"],
                        "cer_delta": round(cer_diff, 4),
                    }
                )

    return {
        "name": experiment_name,
        "title": title,
        "production_defaults_modified": False,
        "arms": arm_runs,
        "comparisons": comparisons,
        "truncation_warnings": truncation_warnings,
    }


def parse_whisper_timings_file(log_path: Path) -> dict[str, Any]:
    """Read and parse whisper-server stderr/stdout timings if the log file exists."""
    if not log_path.is_file():
        return {}
    return parse_whisper_timings(log_path.read_text(encoding="utf-8", errors="replace"))
