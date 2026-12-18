"""Offline tests for the Phase 9 voice benchmark suite (MockTransport, no mic or real model)."""

from __future__ import annotations

import asyncio
import json
import sys
import unicodedata
import wave
import io
from email.parser import BytesParser
from email.policy import HTTP
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from freefall.audio import stt, write_wav  # noqa: E402
from freefall.audio.utterance import is_stop  # noqa: E402
from freefall.config import Config  # noqa: E402

from benchmarks.voice.experiments import (  # noqa: E402
    build_whisper_server_command,
    inject_pause_pcm24,
    run_early_stt_experiment,
    summarize_server_comparison,
)
from benchmarks.voice.metrics import (  # noqa: E402
    char_error_rate,
    normalize_for_eval,
    score_transcript,
    telugu_script_metrics,
    word_error_rate,
)
from benchmarks.voice.monitor import (  # noqa: E402
    ApprovedAudioError,
    ProcessMonitor,
    inspect_wav,
    parse_whisper_timings,
    resolve_approved_audio_path,
    validate_approved_audio_dir,
    validate_manifest_audio_relpath,
)
from benchmarks.voice.runner import (  # noqa: E402
    DEFAULT_MANIFEST,
    filter_samples,
    load_manifest,
    main as bench_main,
    prepare_review,
    render_markdown,
    rescore_results,
    run_benchmark,
    validate_dataset,
)


def _make_voiced_wav(path: Path, seconds: float = 0.6, rate: int = 24_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 24 kHz PCM16 square wave well above SILENCE_DBFS (-55 dBFS).
    n_samples = int(seconds * rate)
    pcm = (b"\x00\x10\x00\xf0" * ((n_samples + 1) // 2))[: n_samples * 2]
    write_wav(path, pcm, rate)


def _parse_multipart(request: httpx.Request) -> tuple[dict[str, str], dict[str, int | float]]:
    msg = BytesParser(policy=HTTP).parsebytes(
        b"content-type: " + request.headers["content-type"].encode() + b"\r\n\r\n" + request.content
    )
    fields: dict[str, str] = {}
    wav_meta: dict[str, int | float] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if part.get_filename():
            raw = part.get_payload(decode=True)
            with wave.open(io.BytesIO(raw)) as w:
                wav_meta = {"rate": w.getframerate(), "channels": w.getnchannels(), "frames": w.getnframes()}
        elif name:
            fields[name] = part.get_content().strip()
    return fields, wav_meta


def test_manifest_has_25_valid_phase9_samples():
    manifest = load_manifest(DEFAULT_MANIFEST)
    samples = manifest["samples"]
    assert len(samples) == 25
    assert [s["id"] for s in samples[:5]] == ["TE-01", "TE-02", "TE-03", "TE-04", "TE-05"]
    assert [s["id"] for s in samples[-5:]] == ["CM-01", "CM-02", "CM-03", "CM-04", "CM-05"]

    cats: dict[str, int] = {}
    for s in samples:
        cats[s["category"]] = cats.get(s["category"], 0) + 1
        assert s["audio_path"] == s["filename"]
        assert validate_manifest_audio_relpath(s["audio_path"]).name.endswith(".wav")
        assert s["notes"].strip()
        assert s["expected_language"] in ("te", "en")
        assert s["ground_truth_reviewed"] is False
        assert unicodedata.is_normalized("NFC", s["ground_truth"])
        # Expected stop flags agree with Freefall's runtime is_stop detector.
        assert is_stop(s["ground_truth"]) is bool(s["expected_is_stop"]), s["id"]
    assert cats == {
        "telugu": 5,
        "english": 5,
        "code_switching": 5,
        "numbers_names": 5,
        "short_command": 5,
    }


def test_normalization_and_wer_cer_preserve_telugu_matras_and_numbers():
    assert normalize_for_eval("December 18, 2026 at 3:30 PM.") == "december 18 2026 at 3:30 pm"
    assert normalize_for_eval("Open Qwen 3.5 4B!") == "open qwen 3.5 4b"

    te_ref = "ఈ స్క్రీన్ మీద ఏముందో చెప్పండి."
    te_hyp = "ఈ స్క్రీన్ మీదయే ముందో చెపండి."
    assert normalize_for_eval(te_ref) == "ఈ స్క్రీన్ మీద ఏముందో చెప్పండి"
    cer = char_error_rate(te_ref, te_hyp)
    assert 0.0 < cer["cer"] < 0.25
    assert cer["cer_no_spaces"] < cer["cer"]

    en_wer = word_error_rate("Check port 8178.", "check port 8178")
    assert en_wer["wer"] == 0.0
    assert en_wer["exact_normalized"] is True

    # Analytical WER checks: exact 1/4 = 0.25 for substitution, insertion, deletion.
    sub_wer = word_error_rate("open the chrome window", "open the finder window")
    assert sub_wer["edits"] == 1 and sub_wer["ref_words"] == 4 and sub_wer["wer"] == 0.25

    ins_wer = word_error_rate("open the chrome window", "open the new chrome window")
    assert ins_wer["edits"] == 1 and ins_wer["ref_words"] == 4 and ins_wer["wer"] == 0.25

    del_wer = word_error_rate("open the chrome window", "open chrome window")
    assert del_wer["edits"] == 1 and del_wer["ref_words"] == 4 and del_wer["wer"] == 0.25

    # Analytical CER + Telugu Unicode preservation (matras, virama, anusvara, ZWNJ/ZWJ, NFD/NFC).
    exact_te_ref = "ఈ స్క్రీన్"
    exact_te_hyp = "ఆ స్క్రీన్"
    exact_cer = char_error_rate(exact_te_ref, exact_te_hyp)
    assert exact_cer["edits"] == 1 and exact_cer["ref_chars"] == 10
    assert exact_cer["cer"] == pytest.approx(1 / 10, abs=1e-4)
    assert exact_cer["cer_no_spaces"] == pytest.approx(1 / 9, abs=1e-4)

    nfd_te = unicodedata.normalize("NFD", "ప్రోగ్రామ్ చెప్పు దయచేసి")
    zwj_te = "ప్రోగ్రామ్\u200c చె\u200dప్పు దయచేసి."
    assert normalize_for_eval(zwj_te) == normalize_for_eval(nfd_te) == "ప్రోగ్రామ్ చెప్పు దయచేసి"
    assert char_error_rate(nfd_te, zwj_te)["cer"] == 0.0
    assert word_error_rate(nfd_te, zwj_te)["wer"] == 0.0

    # Mixed Tenglish synthetic case preserves Telugu script alongside English nouns and numbers.
    tenglish_wer = word_error_rate(
        "నా Chrome window లో Qwen 3.5 check చేయి.",
        "నా chrome window లో qwen 3.5 check చేయి",
    )
    assert tenglish_wer["wer"] == 0.0 and tenglish_wer["exact_normalized"] is True


def test_telugu_script_preservation_detects_wrong_script_and_transliteration():
    good_te = telugu_script_metrics("ఈ స్క్రీన్ మీదయే ముందో చెపండి.", "ఈ స్క్రీన్ మీద ఏముందో చెప్పండి.", "telugu")
    assert good_te["script_preserved"] is True
    assert good_te["wrong_script_chars"] == 0

    hindi_misroute = telugu_script_metrics(
        "E-screen मेद ये मुंदो चेपपंडी.",
        "ఈ స్క్రీన్ మీద ఏముందో చెప్పండి.",
        "telugu",
    )
    assert hindi_misroute["script_preserved"] is False
    assert hindi_misroute["devanagari_char_count"] > 0

    tamil_misroute = telugu_script_metrics("நாமஸ்காரம்", "నమస్కారం", "telugu")
    assert tamil_misroute["script_preserved"] is False
    assert tamil_misroute["tamil_char_count"] > 0

    tenglish_good = telugu_script_metrics(
        "దయచేసి Settings లో Voice options చూపించు.",
        "దయచేసి Settings లో Voice options ఎక్కడ ఉన్నాయో చూపించు.",
        "mixed",
    )
    assert tenglish_good["script_preserved"] is True

    tenglish_latinized = telugu_script_metrics(
        "The HSE Settings open Chandy Mariu.",
        "దయచేసి Settings open చేయండి.",
        "mixed",
    )
    assert tenglish_latinized["script_preserved"] is False
    assert tenglish_latinized["telugu_char_count"] == 0

    utf8_corrupt = score_transcript("నమస్కారం", "నామ\ufffd కారం", expected_script="telugu")
    assert utf8_corrupt["script"]["replacement_chars"] == 1
    assert utf8_corrupt["script"]["script_preserved"] is False

    cmd_non_stop = score_transcript("టైమర్ ఆపు.", "టైమర్ ఆపు.", expected_script="telugu", expected_is_stop=False)
    assert cmd_non_stop["stop_match"] is True and cmd_non_stop["detected_is_stop"] is False


def test_wav_inspector_process_monitor_and_whisper_log_parser(tmp_path):
    wav = tmp_path / "sample.wav"
    _make_voiced_wav(wav, seconds=0.5, rate=24_000)
    meta = inspect_wav(wav)
    assert meta["valid"] is True
    assert meta["sample_rate_hz"] == 24_000
    assert meta["channels"] == 1
    assert meta["duration_s"] == pytest.approx(0.5, abs=0.02)

    missing = inspect_wav(tmp_path / "nope.wav")
    assert missing["exists"] is False and missing["valid"] is False

    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wav")
    bad_meta = inspect_wav(bad)
    assert bad_meta["exists"] is True and bad_meta["valid"] is False

    calls = {"n": 0}

    def fake_sampler(pids):
        calls["n"] += 1
        return {pids[0]: {"rss_mb": 612.5 + calls["n"] * 10, "cpu_pct": 450.0, "comm": "whisper-server"}}

    with ProcessMonitor([4242], interval_s=0.01, sampler=fake_sampler) as mon:
        assert mon.rows
    summary = mon.summary()
    assert summary["per_pid"]["4242"]["idle_rss_mb"] >= 622.5
    assert summary["combined_peak_cpu_pct"] == 450.0

    sample_log = """
whisper_model_load: n_audio_ctx   = 1500
system_info: n_threads = 4 / 12 | AVX2 = 1
whisper_full_with_state: auto-detected language: hi (p = 0.530300)
whisper_print_timings:     load time =  1165.18 ms
whisper_print_timings:     fallbacks =   1 p /   0 h
whisper_print_timings:      mel time =    95.33 ms
whisper_print_timings:   encode time = 268628.97 ms /    10 runs ( 26862.90 ms per run)
whisper_print_timings:   decode time =  5544.38 ms /   272 runs (    20.38 ms per run)
whisper_print_timings:    total time = 364797.06 ms
"""
    parsed = parse_whisper_timings(sample_log)
    assert parsed["n_audio_ctx"] == 1500
    assert parsed["n_threads"] == 4
    assert parsed["auto_detected_languages"] == [{"language": "hi", "probability": pytest.approx(0.5303)}]
    assert parsed["encode_per_run_ms"] == pytest.approx(26862.9)
    assert parsed["fallbacks_prompt"] == 1


def test_review_workflow_gating_and_rescoring(monkeypatch, tmp_path):
    audio_dir = tmp_path / "audio"
    _make_voiced_wav(audio_dir / "EN-01.wav")
    _make_voiced_wav(audio_dir / "TE-01.wav")
    _make_voiced_wav(audio_dir / "CM-01.wav")

    # --require-reviewed blocks scoring while manifest entries are unreviewed.
    with pytest.raises(ValueError, match="review required"):
        run_benchmark(
            DEFAULT_MANIFEST,
            audio_dir,
            sample_ids=["EN-01"],
            require_reviewed=True,
        )

    reviewed_path = tmp_path / "manifest.review.json"
    rev = prepare_review(
        DEFAULT_MANIFEST,
        audio_dir,
        sample_ids=["EN-01", "TE-01", "CM-01", "CM-04"],
        edits={"EN-01": "What application is open right now?"},
        approve_ids=["EN-01", "TE-01", "CM-01"],
        out_manifest=reviewed_path,
    )
    assert rev["review_summary"]["all_reviewed"] is False

    # Partial review still blocks when CM-04 is requested under --require-reviewed.
    with pytest.raises(ValueError, match="CM-04"):
        run_benchmark(
            reviewed_path,
            audio_dir,
            sample_ids=["EN-01", "CM-01", "CM-04"],
            require_reviewed=True,
        )

    rev_all = prepare_review(
        reviewed_path,
        audio_dir,
        sample_ids=["EN-01", "CM-01", "CM-04"],
        approve_ids=["CM-04"],
        out_manifest=reviewed_path,
    )
    assert rev_all["review_summary"]["all_reviewed"] is True
    assert reviewed_path.is_file()

    seen: list[dict] = []

    def handle_whisper(request: httpx.Request) -> httpx.Response:
        fields, wav_meta = _parse_multipart(request)
        seen.append({"fields": fields, "wav": wav_meta, "auth": request.headers.get("authorization")})
        lang = fields.get("language", "auto")
        reply = "ఆపు." if lang == "te" else "What application is open right now?"
        return httpx.Response(200, json={"text": reply})

    monkeypatch.setattr(
        stt.LocalWhisper,
        "_client",
        lambda _self: httpx.AsyncClient(
            transport=httpx.MockTransport(handle_whisper),
            trust_env=False,
            follow_redirects=False,
        ),
    )

    res = run_benchmark(
        reviewed_path,
        audio_dir,
        languages=["expected", "auto"],
        sample_ids=["EN-01", "CM-01", "CM-04"],  # CM-04 WAV intentionally missing
        require_reviewed=True,
    )
    assert res["config"]["voice_stays_local"] is True
    assert res["review_summary"]["all_reviewed"] is True
    statuses = {(r["sample_id"], r["language"]): r["status"] for r in res["samples"]}
    assert statuses[("EN-01", "en")] == "ok"
    assert statuses[("EN-01", "auto")] == "ok"
    assert statuses[("CM-01", "te")] == "ok"
    assert statuses[("CM-04", "en")] == "not_tested"
    assert statuses[("CM-04", "auto")] == "not_tested"

    assert all(req["wav"]["rate"] == 16_000 and req["wav"]["channels"] == 1 for req in seen)
    assert any(req["fields"].get("language") == "en" for req in seen)
    assert any(req["fields"].get("language") == "te" for req in seen)
    assert any("language" not in req["fields"] for req in seen)
    assert all(req["auth"] is None for req in seen)

    # Re-score saved results against a further edited ground truth without touching Whisper.
    monkeypatch.delattr(stt.LocalWhisper, "_client", raising=False)
    edited_manifest = tmp_path / "manifest.edited.json"
    prepare_review(
        reviewed_path,
        audio_dir,
        sample_ids=["EN-01", "TE-01", "CM-01", "CM-04"],
        edits={"EN-01": "Completely different ground truth"},
        out_manifest=edited_manifest,
    )
    rescored = rescore_results(res, edited_manifest, require_reviewed=True)
    en_score = next(r["score"] for r in rescored["samples"] if r["sample_id"] == "EN-01" and r["language"] == "en")
    assert en_score["wer"] > 0.5
    md = render_markdown(rescored)
    assert "ALL REVIEWED" in md
    assert "EN-01" in md


def test_benchmark_records_silence_timeouts_and_server_errors(monkeypatch, tmp_path):
    audio_dir = tmp_path / "audio"
    _make_voiced_wav(audio_dir / "EN-01.wav")
    _make_voiced_wav(audio_dir / "CM-04.wav")
    write_wav(audio_dir / "TE-01.wav", b"\x00\x00" * 12_000, 24_000)

    mode = {"first_timeout": True}

    def err_handler(request: httpx.Request) -> httpx.Response:
        if mode["first_timeout"]:
            mode["first_timeout"] = False
            raise httpx.ReadTimeout("simulated slow local inference", request=request)
        raise httpx.ConnectError("simulated stopped server", request=request)

    monkeypatch.setattr(
        stt.LocalWhisper,
        "_client",
        lambda _self: httpx.AsyncClient(
            transport=httpx.MockTransport(err_handler),
            trust_env=False,
            follow_redirects=False,
        ),
    )

    res = run_benchmark(
        DEFAULT_MANIFEST,
        audio_dir,
        sample_ids=["EN-01", "TE-01", "CM-04"],
        timeout_s=0.05,
    )

    by_id = {r["sample_id"]: r for r in res["samples"]}
    assert by_id["EN-01"]["status"] == "timeout"
    assert "timed out" in by_id["EN-01"]["error"].lower()
    assert by_id["TE-01"]["status"] == "silence_skipped"
    assert by_id["CM-04"]["status"] == "error"
    assert "no local speech-to-text server" in by_id["CM-04"]["error"].lower()
    assert res["summary"]["overall"]["timeout_count"] == 1
    assert res["summary"]["overall"]["error_count"] == 1
    assert res["summary"]["overall"]["silence_skipped_count"] == 1


def test_isolated_experiment_plans_and_early_stt_comparison(tmp_path, capsys):
    before_cfg = Config()
    assert before_cfg.stt_early == "auto"

    rc = bench_main(["experiment", "--experiment", "all", "--plan-only"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    names = [e["name"] for e in plan["experiments"]]
    assert names == ["threads_4_vs_6", "audio_ctx_default_vs_768", "early_stt_on_vs_off"]
    assert all(not e["production_defaults_modified"] for e in plan["experiments"])

    cmd4 = build_whisper_server_command(Path("whisper-server"), Path("model.bin"), threads=4, audio_ctx=0)
    cmd6 = build_whisper_server_command(Path("whisper-server"), Path("model.bin"), threads=6, audio_ctx=768)
    assert "-t" in cmd4 and cmd4[cmd4.index("-t") + 1] == "4" and "-ac" not in cmd4
    assert cmd6[cmd6.index("-t") + 1] == "6" and cmd6[cmd6.index("-ac") + 1] == "768"

    with pytest.raises(ValueError, match="loopback"):
        build_whisper_server_command(Path("whisper-server"), Path("model.bin"), host="0.0.0.0")

    audio_dir = tmp_path / "audio"
    _make_voiced_wav(audio_dir / "EN-01.wav", seconds=0.5)
    assert len(inject_pause_pcm24(b"\x00\x10" * 1000, pause_ms=350, profile="mid_pause")) > 2000

    class CountingLocalSTT:
        def __init__(self, delay_s: float = 0.01):
            self.calls: list[int] = []
            self.delay_s = delay_s

        async def transcribe(self, pcm: bytes, rate: int) -> str:
            self.calls.append(len(pcm))
            await asyncio.sleep(self.delay_s)
            return "What application is open on my screen right now?"

    samples = filter_samples(load_manifest(DEFAULT_MANIFEST), ["EN-01"])
    exp = run_early_stt_experiment(
        samples,
        audio_dir,
        pause_ms=350,
        chunk_sleep_s=0.0,
        stt_factory=lambda _cfg: CountingLocalSTT(),
    )
    arms = {a["id"]: a for a in exp["arms"]}
    assert arms["early_off"]["summary"]["early_started_total"] == 0
    assert arms["early_on_release_pause"]["summary"]["early_used_total"] == 1
    assert arms["early_on_mid_pause"]["summary"]["early_discarded_total"] == 1

    trunc = summarize_server_comparison(
        "audio_ctx_default_vs_768",
        "ctx check",
        [
            {
                "id": "ac_default",
                "summary": {"mean_wall_ms": 2000.0, "mean_cer": 0.02, "mean_wer": 0.05},
                "samples": [
                    {
                        "sample_id": "TE-03",
                        "language": "te",
                        "status": "ok",
                        "duration_s": 18.0,
                        "score": {"cer": 0.02, "hyp_words": 12},
                    }
                ],
            },
            {
                "id": "ac_768",
                "summary": {"mean_wall_ms": 1100.0, "mean_cer": 0.40, "mean_wer": 0.50},
                "samples": [
                    {
                        "sample_id": "TE-03",
                        "language": "te",
                        "status": "ok",
                        "duration_s": 18.0,
                        "score": {"cer": 0.40, "hyp_words": 6},
                    }
                ],
            },
        ],
    )
    assert trunc["truncation_warnings"] and trunc["truncation_warnings"][0]["sample_id"] == "TE-03"
    # Verify production Config default stayed untouched.
    assert Config().stt_early == "auto"


def test_dataset_path_containment_blocks_escapes_and_symlinks(tmp_path):
    approved_root = tmp_path / "workspace"
    audio_dir = approved_root / "audio"
    audio_dir.mkdir(parents=True)
    outside = tmp_path / "outside_recording.wav"
    _make_voiced_wav(outside)

    bad_relpaths = [
        "../outside_recording.wav",
        "subdir/../../outside_recording.wav",
        str(outside),
        "~/VoiceMemos/secret.wav",
        "C:\\audio\\TE-01.wav",
        "TE-01.mp3",
        "TE-01.txt",
        "bad\x00name.wav",
    ]
    for raw in bad_relpaths:
        with pytest.raises(ApprovedAudioError):
            resolve_approved_audio_path(audio_dir, {"id": "TE-01", "audio_path": raw})

    with pytest.raises(ApprovedAudioError, match="does not match audio_path"):
        resolve_approved_audio_path(
            audio_dir,
            {"id": "TE-01", "audio_path": "TE-01.wav", "filename": "TE-02.wav"},
        )

    # Broad directories (home or filesystem root) are refused as dataset roots.
    with pytest.raises(ApprovedAudioError, match="broad directory"):
        validate_approved_audio_dir(Path.home())
    with pytest.raises(ApprovedAudioError, match="broad directory"):
        validate_approved_audio_dir(Path(approved_root.anchor or "/"))

    # --allowed-root enforcement rejects directories outside the approved tree.
    other_dir = tmp_path / "other_dir"
    other_dir.mkdir()
    with pytest.raises(ApprovedAudioError, match="outside allowed roots"):
        validate_approved_audio_dir(other_dir, allowed_roots=[approved_root])

    # Symlink file pointing outside audio_dir must be rejected before reading.
    linked_wav = audio_dir / "TE-01.wav"
    linked_wav.symlink_to(outside)
    with pytest.raises(ApprovedAudioError, match="symlink"):
        resolve_approved_audio_path(audio_dir, {"id": "TE-01", "audio_path": "TE-01.wav"})

    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "samples": [
                    {
                        "id": "TE-01",
                        "category": "telugu",
                        "audio_path": "../outside_recording.wav",
                        "ground_truth": "ఆపు.",
                        "expected_language": "te",
                        "expected_script": "telugu",
                        "primary_metric": "cer",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ApprovedAudioError):
        load_manifest(bad_manifest)


def test_audio_format_validation_and_validate_subcommand(tmp_path, capsys):
    audio_dir = tmp_path / "dataset"
    _make_voiced_wav(audio_dir / "EN-01.wav", seconds=0.5, rate=24_000)

    # Stereo 48 kHz PCM16 WAV is valid with downmix + resample warnings.
    stereo_pcm = b"\x00\x10\x00\x10\x00\xf0\x00\xf0" * 4000
    stereo_wav = audio_dir / "EN-02.wav"
    with wave.open(str(stereo_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(48_000)
        w.writeframes(stereo_pcm)
    stereo_meta = inspect_wav(stereo_wav)
    assert stereo_meta["valid"] is True and stereo_meta["channels"] == 2
    assert stereo_meta["has_speech"] is True and stereo_meta["warnings"]

    # Empty (0-frame) WAV is rejected cleanly.
    empty_wav = audio_dir / "EN-03.wav"
    write_wav(empty_wav, b"", 24_000)
    assert inspect_wav(empty_wav)["valid"] is False

    # Unsupported 4000 Hz sample rate is rejected cleanly.
    low_rate_wav = audio_dir / "EN-04.wav"
    write_wav(low_rate_wav, b"\x00\x10\x00\xf0" * 500, 4_000)
    low_meta = inspect_wav(low_rate_wav)
    assert low_meta["valid"] is False and "4000" in low_meta["error"]

    # Duration > 120 s exceeds dataset single-utterance cap.
    long_wav = audio_dir / "EN-05.wav"
    write_wav(long_wav, b"\x00\x10\x00\xf0" * (8_000 * 61), 8_000)  # 122 s
    long_meta = inspect_wav(long_wav)
    assert long_meta["valid"] is False and long_meta["within_max_duration"] is False

    # Silent WAV stays valid on format but is marked silent cleanly.
    silent_wav = audio_dir / "CM-01.wav"
    write_wav(silent_wav, b"\x00\x00" * 12_000, 24_000)
    silent_meta = inspect_wav(silent_wav)
    assert silent_meta["valid"] is True and silent_meta["has_speech"] is False

    rep = validate_dataset(
        DEFAULT_MANIFEST,
        audio_dir,
        sample_ids=["EN-01", "EN-02", "EN-03", "EN-04", "EN-05", "CM-01", "TE-01"],
    )
    assert rep["counts"] == {"ready": 2, "silent": 1, "missing": 1, "invalid": 3, "path_rejected": 0}
    assert rep["all_ready"] is False

    # Strict validation fails when non-ready items exist, and succeeds when all selected are ready.
    assert bench_main(["validate", "--audio-dir", str(audio_dir), "--samples", "EN-01", "EN-03", "--strict"]) == 1
    _ = capsys.readouterr()
    assert bench_main(["validate", "--audio-dir", str(audio_dir), "--samples", "EN-01", "EN-02", "--strict"]) == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["all_ready"] is True and out_json["counts"]["ready"] == 2
