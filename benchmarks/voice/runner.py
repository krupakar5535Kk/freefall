"""Offline STT benchmark runner, review workflow, re-scorer, and report generator."""

from __future__ import annotations

import argparse
import asyncio
import copy
import datetime as dt
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

# Ensure repo `src/` is importable even when invoked as `python benchmarks/voice/runner.py`.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from freefall.audio import read_wav  # noqa: E402
from freefall.audio.sources import resample  # noqa: E402
from freefall.audio.stt import loopback_url, make_stt, normalize_language, voice_stays_local  # noqa: E402
from freefall.audio.utterance import heard_speech  # noqa: E402
from freefall.config import LOCAL_STT_TIMEOUT_S, Config  # noqa: E402

from benchmarks.voice.experiments import (  # noqa: E402
    build_experiment_plan,
    free_loopback_port,
    parse_whisper_timings_file,
    run_early_stt_experiment,
    start_whisper_server,
    stop_process,
    summarize_server_comparison,
)
from benchmarks.voice.metrics import score_transcript  # noqa: E402
from benchmarks.voice.monitor import (  # noqa: E402
    ApprovedAudioError,
    ProcessMonitor,
    inspect_wav,
    resolve_approved_audio_path,
    validate_approved_audio_dir,
    validate_manifest_audio_relpath,
)

DEFAULT_MANIFEST = Path(__file__).resolve().parent / "manifest.json"
DEFAULT_AUDIO_DIR = Path(__file__).resolve().parent / "audio"
DEFAULT_RESULTS_ROOT = Path(__file__).resolve().parent / "results"
DEFAULT_SERVER_URL = "http://127.0.0.1:8178/v1"
VALID_CATEGORIES = {"telugu", "english", "code_switching", "numbers_names", "short_command"}
VALID_SCRIPTS = {"telugu", "latin", "mixed"}
VALID_METRICS = {"cer", "wer", "exact_stop"}


def load_manifest(path: Path) -> dict[str, Any]:
    """Load and validate a Phase 9 benchmark manifest JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(f"unsupported manifest schema_version: {data.get('schema_version')!r}")
    samples = data.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("manifest must contain a non-empty 'samples' list")
    seen_ids: set[str] = set()
    for item in samples:
        sid = item.get("id")
        if not sid or sid in seen_ids:
            raise ValueError(f"invalid or duplicate sample id: {sid!r}")
        seen_ids.add(sid)
        if item.get("category") not in VALID_CATEGORIES:
            raise ValueError(f"{sid}: invalid category {item.get('category')!r}")
        if item.get("expected_script") not in VALID_SCRIPTS:
            raise ValueError(f"{sid}: invalid expected_script {item.get('expected_script')!r}")
        if item.get("primary_metric") not in VALID_METRICS:
            raise ValueError(f"{sid}: invalid primary_metric {item.get('primary_metric')!r}")
        if not isinstance(item.get("ground_truth"), str) or not item["ground_truth"].strip():
            raise ValueError(f"{sid}: ground_truth must be a non-empty string")
        raw_audio = item.get("audio_path") or item.get("filename") or ""
        validate_manifest_audio_relpath(raw_audio)
        if item.get("filename"):
            validate_manifest_audio_relpath(item["filename"])
    return data


def filter_samples(manifest: dict[str, Any], sample_ids: list[str] | None = None) -> list[dict[str, Any]]:
    """Select all manifest samples or the requested sample IDs in manifest order."""
    samples = list(manifest["samples"])
    if not sample_ids:
        return samples
    wanted = set(sample_ids)
    known = {s["id"] for s in samples}
    unknown = sorted(wanted - known)
    if unknown:
        raise ValueError(f"unknown sample IDs: {', '.join(unknown)}")
    return [s for s in samples if s["id"] in wanted]


def review_summary(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize whether sample ground truths have been marked reviewed."""
    unreviewed = [s["id"] for s in samples if not s.get("ground_truth_reviewed", False)]
    return {
        "total_samples": len(samples),
        "reviewed_count": len(samples) - len(unreviewed),
        "unreviewed_count": len(unreviewed),
        "all_reviewed": not unreviewed,
        "unreviewed_ids": unreviewed,
    }


def ensure_reviewed(samples: list[dict[str, Any]]) -> None:
    """Raise ValueError if --require-reviewed was set and unreviewed samples remain."""
    rev = review_summary(samples)
    if not rev["all_reviewed"]:
        ids = ", ".join(rev["unreviewed_ids"])
        raise ValueError(
            f"ground-truth review required before scoring; unreviewed IDs: {ids}. "
            "Run the 'review' subcommand first or edit 'ground_truth_reviewed' to true."
        )


def resolve_sample_languages(lang_specs: list[str], sample: dict[str, Any]) -> list[str]:
    """Resolve CLI language specs ('en', 'te', 'auto', or 'expected') for one sample."""
    out: list[str] = []
    for raw in lang_specs:
        token = raw.strip().lower()
        if token == "expected":
            code = sample["expected_language"]
        elif token in ("", "auto", "detect"):
            code = "auto"
        else:
            code = normalize_language(token)
        if code not in out:
            out.append(code)
    return out


def prepare_review(
    manifest_path: Path,
    audio_dir: Path,
    *,
    sample_ids: list[str] | None = None,
    approve_ids: list[str] | None = None,
    edits: dict[str, str] | None = None,
    interactive: bool = False,
    allowed_roots: list[Path] | None = None,
    out_manifest: Path | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Inspect supplied WAVs alongside ground truths and optionally mark samples reviewed."""
    validate_approved_audio_dir(audio_dir, allowed_roots=allowed_roots)
    manifest = copy.deepcopy(load_manifest(manifest_path))
    selected_ids = {s["id"] for s in filter_samples(manifest, sample_ids)}
    approve_set = set(approve_ids or [])
    approve_all = "ALL" in {a.upper() for a in approve_set}
    edits = edits or {}

    rows: list[dict[str, Any]] = []
    for sample in manifest["samples"]:
        sid = sample["id"]
        if sid not in selected_ids:
            continue
        if sid in edits:
            if not edits[sid].strip():
                raise ValueError(f"{sid}: edited ground_truth cannot be empty")
            sample["ground_truth"] = edits[sid].strip()

        wav_path = resolve_approved_audio_path(audio_dir, sample, allowed_roots=allowed_roots)
        wav_meta = inspect_wav(wav_path)

        if interactive:
            output_fn(
                f"\n[{sid}] ({sample['category']}, lang={sample['expected_language']}) "
                f"wav={'OK ' + str(wav_meta.get('duration_s')) + 's' if wav_meta.get('valid') else 'MISSING'}"
            )
            output_fn(f"  Current ground truth: {sample['ground_truth']}")
            new_gt = input_fn("  New ground truth (Enter to keep): ").strip()
            if new_gt:
                sample["ground_truth"] = new_gt
            ans = input_fn(f"  Mark {sid} as reviewed? [y/N]: ").strip().lower()
            if ans in ("y", "yes"):
                sample["ground_truth_reviewed"] = True
        elif approve_all or sid in approve_set:
            sample["ground_truth_reviewed"] = True

        rows.append(
            {
                "id": sid,
                "category": sample["category"],
                "expected_language": sample["expected_language"],
                "audio_valid": bool(wav_meta.get("valid")),
                "duration_s": wav_meta.get("duration_s"),
                "ground_truth": sample["ground_truth"],
                "ground_truth_reviewed": bool(sample.get("ground_truth_reviewed", False)),
            }
        )

    if out_manifest is not None:
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "manifest": manifest,
        "rows": rows,
        "review_summary": review_summary([s for s in manifest["samples"] if s["id"] in selected_ids]),
        "written_to": str(out_manifest) if out_manifest else None,
    }


def _aggregate_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute summary metrics over a group of sample evaluation records."""
    ok = [r for r in rows if r.get("status") == "ok"]
    timeouts = [r for r in rows if r.get("status") == "timeout"]
    errors = [r for r in rows if r.get("status") in ("error", "invalid_audio")]
    missing = [r for r in rows if r.get("status") == "not_tested"]
    silence = [r for r in rows if r.get("status") == "silence_skipped"]

    wers = [r["score"]["wer"] for r in ok if "score" in r]
    cers = [r["score"]["cer"] for r in ok if "score" in r]
    cer_ns = [r["score"]["cer_no_spaces"] for r in ok if "score" in r]
    walls = [r["wall_ms"] for r in ok if r.get("wall_ms") is not None]
    rtfs = [r["realtime_factor"] for r in ok if r.get("realtime_factor") is not None]
    script_ok = [r for r in ok if r.get("score", {}).get("script", {}).get("script_preserved")]
    exact_raw = [r for r in ok if r.get("score", {}).get("exact_raw")]
    exact_norm = [r for r in ok if r.get("score", {}).get("exact_normalized")]
    stop_checked = [r for r in ok if "stop_match" in r.get("score", {})]
    stop_ok = [r for r in stop_checked if r["score"]["stop_match"]]

    p95_ms = None
    if walls:
        s_walls = sorted(walls)
        idx = max(0, min(len(s_walls) - 1, int(0.95 * (len(s_walls) - 1))))
        p95_ms = round(s_walls[idx], 2)

    return {
        "total_runs": len(rows),
        "ok_count": len(ok),
        "not_tested_count": len(missing),
        "silence_skipped_count": len(silence),
        "timeout_count": len(timeouts),
        "error_count": len(errors),
        "mean_wer": round(statistics.mean(wers), 4) if wers else None,
        "mean_cer": round(statistics.mean(cers), 4) if cers else None,
        "mean_cer_no_spaces": round(statistics.mean(cer_ns), 4) if cer_ns else None,
        "exact_raw_count": len(exact_raw),
        "exact_normalized_count": len(exact_norm),
        "script_preserved_count": len(script_ok),
        "script_preserved_rate": round(len(script_ok) / len(ok), 4) if ok else None,
        "stop_accuracy": round(len(stop_ok) / len(stop_checked), 4) if stop_checked else None,
        "mean_wall_ms": round(statistics.mean(walls), 2) if walls else None,
        "median_wall_ms": round(statistics.median(walls), 2) if walls else None,
        "p95_wall_ms": p95_ms,
        "min_wall_ms": round(min(walls), 2) if walls else None,
        "max_wall_ms": round(max(walls), 2) if walls else None,
        "mean_realtime_factor": round(statistics.mean(rtfs), 3) if rtfs else None,
    }


def build_summaries(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Build overall, per-language, per-category, and error summaries."""
    by_lang: dict[str, Any] = {}
    for lang in sorted({r["language"] for r in records}):
        by_lang[lang] = _aggregate_group([r for r in records if r["language"] == lang])

    by_cat: dict[str, Any] = {}
    for cat in sorted({r["category"] for r in records}):
        by_cat[cat] = _aggregate_group([r for r in records if r["category"] == cat])

    error_items = [
        {
            "sample_id": r["sample_id"],
            "language": r["language"],
            "status": r["status"],
            "error": r.get("error"),
        }
        for r in records
        if r.get("status") not in ("ok", "not_tested")
    ]
    return {
        "overall": _aggregate_group(records),
        "by_language": by_lang,
        "by_category": by_cat,
        "errors": error_items,
    }


def validate_dataset(
    manifest_path: Path,
    audio_dir: Path,
    *,
    sample_ids: list[str] | None = None,
    allowed_roots: list[Path] | None = None,
) -> dict[str, Any]:
    """Validate dataset containment, file existence, WAV properties, and speech energy."""
    approved_dir = validate_approved_audio_dir(audio_dir, allowed_roots=allowed_roots)
    manifest = load_manifest(manifest_path)
    samples = filter_samples(manifest, sample_ids)

    entries: list[dict[str, Any]] = []
    counts = {"ready": 0, "silent": 0, "missing": 0, "invalid": 0, "path_rejected": 0}
    for sample in samples:
        sid = sample["id"]
        rel_display = sample.get("audio_path") or sample.get("filename") or ""
        try:
            wav_path = resolve_approved_audio_path(approved_dir, sample, allowed_roots=allowed_roots)
        except ApprovedAudioError as exc:
            counts["path_rejected"] += 1
            entries.append(
                {
                    "id": sid,
                    "category": sample["category"],
                    "audio_path": rel_display,
                    "status": "path_rejected",
                    "error": str(exc),
                }
            )
            continue

        meta = inspect_wav(wav_path)
        if not meta.get("exists"):
            status = "missing"
        elif not meta.get("valid"):
            status = "invalid"
        elif not meta.get("has_speech"):
            status = "silent"
        else:
            status = "ready"
        counts[status] += 1
        entries.append(
            {
                "id": sid,
                "category": sample["category"],
                "expected_language": sample["expected_language"],
                "audio_path": rel_display,
                "status": status,
                "audio": meta,
            }
        )

    return {
        "manifest_name": manifest.get("name"),
        "approved_audio_dir": str(approved_dir),
        "total": len(entries),
        "counts": counts,
        "all_ready": counts["ready"] == len(entries),
        "samples": entries,
    }


def run_benchmark(
    manifest_path: Path,
    audio_dir: Path,
    *,
    languages: list[str] | None = None,
    sample_ids: list[str] | None = None,
    server_url: str = DEFAULT_SERVER_URL,
    timeout_s: float = LOCAL_STT_TIMEOUT_S,
    require_reviewed: bool = False,
    allowed_roots: list[Path] | None = None,
    server_pids: list[int] | None = None,
    whisper_log: Path | None = None,
    startup_load_s: float | None = None,
    stt_factory: Callable[[Config], Any] | None = None,
    experiments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run offline local Whisper transcription & scoring across supplied WAV files."""
    checked_url = loopback_url(server_url)
    validate_approved_audio_dir(audio_dir, allowed_roots=allowed_roots)
    manifest = load_manifest(manifest_path)
    samples = filter_samples(manifest, sample_ids)
    if require_reviewed:
        ensure_reviewed(samples)

    lang_specs = languages or ["expected"]
    records: list[dict[str, Any]] = []
    cache_wavs: dict[str, tuple[dict[str, Any], bytes | None]] = {}

    with ProcessMonitor(server_pids or []) as monitor:
        for sample in samples:
            sid = sample["id"]
            wav_path = resolve_approved_audio_path(audio_dir, sample, allowed_roots=allowed_roots)
            if sid not in cache_wavs:
                meta = inspect_wav(wav_path)
                pcm24: bytes | None = None
                if meta.get("valid"):
                    pcm, rate = read_wav(wav_path)
                    pcm24 = resample(pcm, rate, 24_000)
                cache_wavs[sid] = (meta, pcm24)
            wav_meta, pcm24 = cache_wavs[sid]

            for lang in resolve_sample_languages(lang_specs, sample):
                base_rec: dict[str, Any] = {
                    "sample_id": sid,
                    "category": sample["category"],
                    "filename": sample["filename"],
                    "expected_language": sample["expected_language"],
                    "language": lang,
                    "expected_script": sample["expected_script"],
                    "primary_metric": sample["primary_metric"],
                    "ground_truth": sample["ground_truth"],
                    "ground_truth_reviewed": bool(sample.get("ground_truth_reviewed", False)),
                    "duration_s": wav_meta.get("duration_s"),
                    "audio": wav_meta,
                }
                if not wav_meta.get("exists"):
                    records.append({**base_rec, "status": "not_tested", "error": wav_meta.get("error")})
                    continue
                if not wav_meta.get("valid") or pcm24 is None:
                    records.append({**base_rec, "status": "invalid_audio", "error": wav_meta.get("error")})
                    continue
                if not heard_speech(pcm24, 24_000):
                    records.append(
                        {
                            **base_rec,
                            "status": "silence_skipped",
                            "raw_hypothesis": "",
                            "error": "No speech heard above -55.0 dBFS threshold",
                        }
                    )
                    continue

                cfg = Config(
                    stt="whisper-local",
                    stt_language="" if lang == "auto" else lang,
                    stt_local_timeout_s=timeout_s,
                    base_urls={"whisper-local": checked_url},
                )
                engine = stt_factory(cfg) if stt_factory else make_stt("whisper-local", cfg)
                t0 = time.perf_counter()
                try:
                    raw_text = asyncio.run(engine.transcribe(pcm24, 24_000))
                except Exception as exc:
                    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    msg = str(exc)
                    status = "timeout" if "timed out" in msg.lower() else "error"
                    records.append(
                        {
                            **base_rec,
                            "status": status,
                            "wall_ms": wall_ms,
                            "error": msg,
                            "request_fields": dict(getattr(engine, "last_request", {})),
                        }
                    )
                    continue

                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                last_ms = round(float(getattr(engine, "last_ms", wall_ms)), 2)
                dur_s = float(wav_meta.get("duration_s") or 0.0)
                rtf = round((wall_ms / 1000.0) / dur_s, 3) if dur_s > 0 else None
                scored = score_transcript(
                    sample["ground_truth"],
                    raw_text,
                    expected_script=sample["expected_script"],
                    expected_is_stop=sample.get("expected_is_stop"),
                )
                records.append(
                    {
                        **base_rec,
                        "status": "ok",
                        "raw_hypothesis": raw_text,
                        "wall_ms": wall_ms,
                        "stt_last_ms": last_ms,
                        "realtime_factor": rtf,
                        "request_fields": dict(getattr(engine, "last_request", {})),
                        "score": scored,
                    }
                )

    res_summary = monitor.summary()
    if startup_load_s is not None:
        res_summary["startup_load_s"] = startup_load_s
    if whisper_log is not None:
        res_summary["whisper_log_timings"] = parse_whisper_timings_file(whisper_log)

    summaries = build_summaries(records)
    return {
        "schema_version": 1,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "manifest_name": manifest.get("name"),
        "machine": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
        },
        "config": {
            "stt": "whisper-local",
            "voice_stays_local": voice_stays_local(Config(stt="whisper-local")),
            "server_url": checked_url,
            "languages_requested": lang_specs,
            "timeout_s": timeout_s,
            "require_reviewed": require_reviewed,
        },
        "review_summary": review_summary(samples),
        "summary": summaries,
        "resources": res_summary,
        "samples": records,
        "experiments": experiments or [],
    }


def rescore_results(
    results_payload: dict[str, Any],
    manifest_path: Path,
    *,
    require_reviewed: bool = False,
) -> dict[str, Any]:
    """Re-score previously captured transcripts against an updated/reviewed manifest."""
    manifest = load_manifest(manifest_path)
    by_id = {s["id"]: s for s in manifest["samples"]}
    selected_ids = list(dict.fromkeys(r["sample_id"] for r in results_payload.get("samples", [])))
    selected_samples = [by_id[sid] for sid in selected_ids if sid in by_id]
    if require_reviewed:
        ensure_reviewed(selected_samples)

    updated = copy.deepcopy(results_payload)
    new_records: list[dict[str, Any]] = []
    for rec in updated.get("samples", []):
        sample = by_id.get(rec["sample_id"])
        if sample is None:
            new_records.append(rec)
            continue
        r = copy.deepcopy(rec)
        r["ground_truth"] = sample["ground_truth"]
        r["ground_truth_reviewed"] = bool(sample.get("ground_truth_reviewed", False))
        r["expected_script"] = sample["expected_script"]
        r["expected_language"] = sample["expected_language"]
        r["primary_metric"] = sample["primary_metric"]
        if r.get("status") == "ok":
            r["score"] = score_transcript(
                sample["ground_truth"],
                r.get("raw_hypothesis", ""),
                expected_script=sample["expected_script"],
                expected_is_stop=sample.get("expected_is_stop"),
            )
        new_records.append(r)

    updated["rescored_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    updated["samples"] = new_records
    updated["review_summary"] = review_summary(selected_samples)
    updated["summary"] = build_summaries(new_records)
    return updated


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "n/a"


def _fmt_num(val: float | None, suffix: str = "") -> str:
    return f"{val}{suffix}" if val is not None else "n/a"


def render_markdown(payload: dict[str, Any]) -> str:
    """Render a human-readable Markdown report from benchmark JSON output."""
    rev = payload["review_summary"]
    overall = payload["summary"]["overall"]
    res = payload.get("resources", {})
    lines = [
        "# Offline Voice Benchmark Report",
        "",
        f"- **Generated:** `{payload.get('generated_at', '')}`",
        f"- **Manifest:** `{payload.get('manifest_name', '')}`",
        f"- **Machine:** `{payload['machine'].get('machine', '')}` (`{payload['machine'].get('platform', '')}`)",
        f"- **Server URL:** `{payload['config'].get('server_url', '')}` "
        f"(voice_stays_local=`{payload['config'].get('voice_stays_local')}`)",
        f"- **Timeout:** `{payload['config'].get('timeout_s')}s`",
        f"- **Ground-Truth Review:** `{rev['reviewed_count']}/{rev['total_samples']}` reviewed "
        + ("(ALL REVIEWED)" if rev["all_reviewed"] else f"(UNREVIEWED: {', '.join(rev['unreviewed_ids'])})"),
        "",
        "## Overall Summary",
        "",
        "| Runs | OK | Not Tested | Silence Skipped | Timeouts | Errors "
        "| Mean WER | Mean CER | Script Preserved | Mean Latency | Peak RSS |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| {overall['total_runs']} | {overall['ok_count']} | {overall['not_tested_count']} "
        f"| {overall['silence_skipped_count']} | {overall['timeout_count']} | {overall['error_count']} "
        f"| {_fmt_pct(overall['mean_wer'])} | {_fmt_pct(overall['mean_cer'])} "
        f"| {_fmt_pct(overall['script_preserved_rate'])} | {_fmt_num(overall['mean_wall_ms'], ' ms')} "
        f"| {_fmt_num(res.get('combined_peak_rss_mb'), ' MB')} |",
        "",
        "## By Language",
        "",
        "| Language | Runs | OK | Mean WER | Mean CER | Mean CER (no space) "
        "| Script Preserved | Mean Latency | P95 Latency |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lang, stats in payload["summary"]["by_language"].items():
        lines.append(
            f"| `{lang}` | {stats['total_runs']} | {stats['ok_count']} | {_fmt_pct(stats['mean_wer'])} "
            f"| {_fmt_pct(stats['mean_cer'])} | {_fmt_pct(stats['mean_cer_no_spaces'])} "
            f"| {_fmt_pct(stats['script_preserved_rate'])} | {_fmt_num(stats['mean_wall_ms'], ' ms')} "
            f"| {_fmt_num(stats['p95_wall_ms'], ' ms')} |"
        )

    lines.extend(
        [
            "",
            "## By Category",
            "",
            "| Category | Runs | OK | Exact Raw | Exact Norm | Mean WER | Mean CER | Script Preserved | Stop Match |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cat, stats in payload["summary"]["by_category"].items():
        lines.append(
            f"| `{cat}` | {stats['total_runs']} | {stats['ok_count']} | {stats['exact_raw_count']} "
            f"| {stats['exact_normalized_count']} | {_fmt_pct(stats['mean_wer'])} "
            f"| {_fmt_pct(stats['mean_cer'])} | {_fmt_pct(stats['script_preserved_rate'])} "
            f"| {_fmt_pct(stats['stop_accuracy'])} |"
        )

    lines.extend(
        [
            "",
            "## Per-Sample Results",
            "",
            "| ID | Lang | Status | Reviewed | Latency | WER | CER | Script OK | Ground Truth | Transcript |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |",
        ]
    )
    for r in payload.get("samples", []):
        score = r.get("score", {})
        script_ok = str(score.get("script", {}).get("script_preserved")) if score else "n/a"
        gt = r["ground_truth"].replace("|", "\\|")
        hyp = (r.get("raw_hypothesis") or r.get("error") or "").replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{r['sample_id']}` | `{r['language']}` | `{r['status']}` "
            f"| `{r.get('ground_truth_reviewed', False)}` | {_fmt_num(r.get('wall_ms'), ' ms')} "
            f"| {_fmt_pct(score.get('wer'))} | {_fmt_pct(score.get('cer'))} | {script_ok} | {gt} | {hyp} |"
        )

    if payload.get("experiments"):
        lines.extend(["", "## Isolated Performance Experiments", ""])
        for exp in payload["experiments"]:
            lines.append(f"### {exp.get('title', exp.get('name'))}")
            lines.append("")
            for arm in exp.get("arms", []):
                s = arm.get("summary", {})
                lines.append(
                    f"- **{arm.get('label', arm.get('id'))}**: ok=`{s.get('ok_count')}`, "
                    f"mean_wall_ms=`{s.get('mean_wall_ms')}`, "
                    f"mean_post_release_wait_ms=`{s.get('mean_post_release_wait_ms')}`"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


def write_outputs(payload: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Write results.json and report.md into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "results.json"
    md_path = out_dir / "report.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    return json_path, md_path


def _default_out_dir(tag: str) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return DEFAULT_RESULTS_ROOT / f"{tag}-{stamp}"


def _run_server_experiment(
    experiment_key: str,
    *,
    manifest_path: Path,
    audio_dir: Path,
    whisper_bin: Path,
    model_path: Path,
    languages: list[str],
    sample_ids: list[str] | None,
    timeout_s: float,
    require_reviewed: bool,
    allowed_roots: list[Path] | None = None,
    out_dir: Path,
) -> dict[str, Any]:
    plan = build_experiment_plan(experiment_key, whisper_bin=whisper_bin, model_path=model_path)["experiments"][0]
    manifest = load_manifest(manifest_path)
    samples = filter_samples(manifest, sample_ids)
    if require_reviewed:
        ensure_reviewed(samples)

    arm_runs: list[dict[str, Any]] = []
    for arm in plan["arms"]:
        port = free_loopback_port()
        log_path = out_dir / f"{arm['id']}-whisper.log"
        proc, load_s, url = start_whisper_server(
            whisper_bin,
            model_path,
            log_path,
            port=port,
            threads=arm["threads"],
            audio_ctx=arm["audio_ctx"],
        )
        try:
            res = run_benchmark(
                manifest_path,
                audio_dir,
                languages=languages,
                sample_ids=sample_ids,
                server_url=url,
                timeout_s=timeout_s,
                require_reviewed=require_reviewed,
                allowed_roots=allowed_roots,
                server_pids=[proc.pid],
                whisper_log=log_path,
                startup_load_s=load_s,
            )
            arm_runs.append(
                {
                    "id": arm["id"],
                    "label": arm["label"],
                    "threads": arm["threads"],
                    "audio_ctx": arm["audio_ctx"],
                    "startup_load_s": load_s,
                    "summary": {**res["summary"]["overall"], "resources": res["resources"]},
                    "samples": res["samples"],
                }
            )
        finally:
            stop_process(proc)

    return summarize_server_comparison(plan["name"], plan["title"], arm_runs)


def build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Freefall Phase 9 offline voice STT benchmark tool")
    sub = p.add_subparsers(dest="cmd", required=True)

    val = sub.add_parser("validate", help="Validate supplied WAV dataset paths, formats, and durations offline")
    val.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    val.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    val.add_argument("--allowed-root", type=Path, action="append", default=None)
    val.add_argument("--samples", nargs="*", default=None)
    val.add_argument("--strict", action="store_true", help="Exit 1 unless every selected sample is ready")
    val.add_argument("--out", type=Path, default=None)

    rev = sub.add_parser("review", help="Inspect audio files and review ground-truth transcripts before scoring")
    rev.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    rev.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    rev.add_argument("--allowed-root", type=Path, action="append", default=None)
    rev.add_argument("--samples", nargs="*", default=None)
    rev.add_argument("--approve-ids", nargs="*", default=None, help="Sample IDs to mark reviewed, or ALL")
    rev.add_argument("--interactive", action="store_true")
    rev.add_argument("--out", type=Path, default=DEFAULT_MANIFEST.with_name("manifest.review.json"))

    run = sub.add_parser("run", help="Transcribe local WAV files against loopback whisper-server and score")
    run.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    run.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    run.add_argument("--allowed-root", type=Path, action="append", default=None)
    run.add_argument("--languages", nargs="+", default=["expected"], help="e.g. expected, en, te, auto")
    run.add_argument("--samples", nargs="*", default=None)
    run.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    run.add_argument("--timeout-s", type=float, default=LOCAL_STT_TIMEOUT_S)
    run.add_argument("--server-pid", type=int, action="append", default=[])
    run.add_argument("--whisper-log", type=Path, default=None)
    run.add_argument("--require-reviewed", action="store_true")
    run.add_argument("--out-dir", type=Path, default=None)

    sc = sub.add_parser("score", help="Re-score saved results.json against a reviewed manifest without re-running ASR")
    sc.add_argument("--results", type=Path, required=True)
    sc.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    sc.add_argument("--require-reviewed", action="store_true")
    sc.add_argument("--out-dir", type=Path, default=None)

    exp = sub.add_parser("experiment", help="Print or run isolated performance comparison experiments")
    exp.add_argument("--experiment", choices=["threads", "audio-ctx", "early-stt", "all"], required=True)
    exp.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    exp.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    exp.add_argument("--allowed-root", type=Path, action="append", default=None)
    exp.add_argument("--languages", nargs="+", default=["expected"])
    exp.add_argument("--samples", nargs="*", default=None)
    exp.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    exp.add_argument("--timeout-s", type=float, default=LOCAL_STT_TIMEOUT_S)
    exp.add_argument("--whisper-bin", type=Path, default=None)
    exp.add_argument("--model", type=Path, default=None)
    exp.add_argument("--require-reviewed", action="store_true")
    exp.add_argument("--plan-only", action="store_true", help="Output isolated experiment plan without executing audio")
    exp.add_argument("--out-dir", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_cli().parse_args(argv)
    if args.cmd == "validate":
        report = validate_dataset(
            args.manifest,
            args.audio_dir,
            sample_ids=args.samples,
            allowed_roots=args.allowed_root,
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))
        if args.strict and not report["all_ready"]:
            return 1
        return 0

    if args.cmd == "review":
        out = prepare_review(
            args.manifest,
            args.audio_dir,
            sample_ids=args.samples,
            approve_ids=args.approve_ids,
            interactive=args.interactive,
            allowed_roots=args.allowed_root,
            out_manifest=args.out,
        )
        print(json.dumps({"review_summary": out["review_summary"], "written_to": out["written_to"]}, indent=2))
        return 0

    if args.cmd == "run":
        out_dir = args.out_dir or _default_out_dir("run")
        payload = run_benchmark(
            args.manifest,
            args.audio_dir,
            languages=args.languages,
            sample_ids=args.samples,
            server_url=args.server_url,
            timeout_s=args.timeout_s,
            require_reviewed=args.require_reviewed,
            allowed_roots=args.allowed_root,
            server_pids=args.server_pid,
            whisper_log=args.whisper_log,
        )
        j_path, m_path = write_outputs(payload, out_dir)
        print(f"Wrote {j_path} and {m_path}")
        return 0

    if args.cmd == "score":
        raw = json.loads(args.results.read_text(encoding="utf-8"))
        out_dir = args.out_dir or args.results.parent
        scored = rescore_results(raw, args.manifest, require_reviewed=args.require_reviewed)
        j_path, m_path = write_outputs(scored, out_dir)
        print(f"Updated {j_path} and {m_path}")
        return 0

    if args.cmd == "experiment":
        plan = build_experiment_plan(
            args.experiment,
            whisper_bin=args.whisper_bin,
            model_path=args.model,
            server_url=args.server_url,
        )
        if args.plan_only:
            print(json.dumps(plan, indent=2))
            return 0
        out_dir = args.out_dir or _default_out_dir(f"exp-{args.experiment}")
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = load_manifest(args.manifest)
        samples = filter_samples(manifest, args.samples)
        if args.require_reviewed:
            ensure_reviewed(samples)

        experiments_out: list[dict[str, Any]] = []
        which = ["threads", "audio-ctx", "early-stt"] if args.experiment == "all" else [args.experiment]
        for key in which:
            if key in ("threads", "audio-ctx"):
                if not args.whisper_bin or not args.model:
                    raise SystemExit(f"experiment '{key}' requires --whisper-bin and --model unless --plan-only is set")
                experiments_out.append(
                    _run_server_experiment(
                        key,
                        manifest_path=args.manifest,
                        audio_dir=args.audio_dir,
                        whisper_bin=args.whisper_bin,
                        model_path=args.model,
                        languages=args.languages,
                        sample_ids=args.samples,
                        timeout_s=args.timeout_s,
                        require_reviewed=args.require_reviewed,
                        allowed_roots=args.allowed_root,
                        out_dir=out_dir,
                    )
                )
            elif key == "early-stt":
                lang = args.languages[0] if args.languages else "expected"
                experiments_out.append(
                    run_early_stt_experiment(
                        samples,
                        args.audio_dir,
                        server_url=args.server_url,
                        language=lang,
                        timeout_s=args.timeout_s,
                        allowed_roots=args.allowed_root,
                    )
                )

        # Anchor JSON payload under the standard schema for report generation.
        payload = {
            "schema_version": 1,
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "manifest_name": manifest.get("name"),
            "machine": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "processor": platform.processor(),
                "python": platform.python_version(),
            },
            "config": {
                "stt": "whisper-local",
                "voice_stays_local": True,
                "server_url": loopback_url(args.server_url),
                "languages_requested": args.languages,
                "timeout_s": args.timeout_s,
                "require_reviewed": args.require_reviewed,
            },
            "review_summary": review_summary(samples),
            "summary": build_summaries([]),
            "resources": {},
            "samples": [],
            "experiments": experiments_out,
        }
        j_path, m_path = write_outputs(payload, out_dir)
        print(f"Wrote {j_path} and {m_path}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
