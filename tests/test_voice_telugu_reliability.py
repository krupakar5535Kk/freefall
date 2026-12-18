"""Phase 8 Step 3 tests: Telugu language support, local Whisper timeouts, and Telugu stop words."""

import asyncio
import math
from pathlib import Path
import sys
import threading
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from freefall.audio import stt
from freefall.audio.stt import LANGUAGES, LocalWhisper, language_name, make_stt, normalize_language
from freefall.audio.utterance import is_stop
from freefall.brain.prompt import system_prompt
from freefall.cli import build_parser
from freefall.config import Config, ConfigError, LOCAL_STT_TIMEOUT_S, load_config
from freefall.server.session import Session

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_voice_local import FakeWhisper, offline  # noqa: F401,E402


def test_telugu_and_english_language_mappings_and_local_whisper_requests(offline, monkeypatch):  # noqa: F811
    assert LANGUAGES["en"] == "English"
    assert LANGUAGES["te"] == "Telugu"
    assert normalize_language("en-US") == "en"
    assert normalize_language("te") == "te"
    assert normalize_language("TE-IN") == "te"
    assert language_name("te") == "Telugu"
    assert "the user speaks Telugu" in system_prompt(language="te")

    for code, expected in (("en", "Hello"), ("te", "నమస్కారం")):
        server = FakeWhisper(text=expected)
        monkeypatch.setenv("FREEFALL_WHISPER_LOCAL_BASE_URL", server.url)
        try:
            cfg = Config(stt="whisper-local", stt_language=code)
            engine = make_stt(cfg.stt, cfg)
            assert isinstance(engine, LocalWhisper)
            out = asyncio.run(engine.transcribe(b"\x10\x00" * 1600, 16000))
            assert out == expected
            (req,) = server.posts()
            assert req["fields"]["language"] == code
            assert req["auth"] is None
        finally:
            server.close()

    args = build_parser().parse_args(["serve", "--stt", "whisper-local", "--stt-language", "te"])
    assert args.stt_language == "te"


def test_local_whisper_timeout_is_configurable_bounded_and_clear(offline, tmp_path, monkeypatch):  # noqa: F811
    assert LOCAL_STT_TIMEOUT_S == 120.0
    assert Config().stt_local_timeout_s == LOCAL_STT_TIMEOUT_S

    cfg_file = tmp_path / "cfg.toml"
    cfg_file.write_text("stt_local_timeout_s = 145.5\n")
    loaded = load_config(cfg_file)
    assert loaded.stt_local_timeout_s == pytest.approx(145.5)

    monkeypatch.setenv("FREEFALL_STT_LOCAL_TIMEOUT_S", "95")
    env_cfg = load_config(cfg_file)
    assert env_cfg.stt_local_timeout_s == pytest.approx(95.0)
    engine = make_stt("whisper-local", env_cfg)
    assert isinstance(engine, LocalWhisper) and engine.timeout_s == pytest.approx(95.0)

    for bad in ("0", "-10", "inf", "nan"):
        monkeypatch.setenv("FREEFALL_STT_LOCAL_TIMEOUT_S", bad)
        with pytest.raises(ConfigError, match=r"(?i)stt_local_timeout_s"):
            load_config(cfg_file)
    monkeypatch.delenv("FREEFALL_STT_LOCAL_TIMEOUT_S")

    bad_cfg = tmp_path / "bad.toml"
    for toml_line in ("stt_local_timeout_s = nan\n", "stt_local_timeout_s = -5\n"):
        bad_cfg.write_text(toml_line)
        with pytest.raises(ConfigError, match="stt_local_timeout_s"):
            load_config(bad_cfg)

    for bad_val in (0.0, -1.0, math.inf, math.nan, True, False):
        with pytest.raises(ValueError, match="positive and finite"):
            LocalWhisper("whisper-1", "http://127.0.0.1:8178/v1", timeout_s=bad_val)

    # Verify a slow loopback server triggers a clear timeout error rather than "no server answers".
    class SlowHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            time.sleep(0.35)
            body = b'{"text": "late"}'
            try:
                self.send_response(200)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except BrokenPipeError:
                pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    try:
        slow_stt = LocalWhisper("whisper-1", url, language="te", timeout_s=0.05)
        client = slow_stt._client()
        assert client.trust_env is False and client.follow_redirects is False
        asyncio.run(client.aclose())
        with pytest.raises(RuntimeError, match="timed out after 0.05s") as info:
            asyncio.run(slow_stt.transcribe(b"\x00\x10" * 1600, 16000))
        assert isinstance(info.value.__cause__, httpx.TimeoutException)
    finally:
        srv.shutdown()
        srv.server_close()


def test_session_local_whisper_timeout_reports_clean_overlay_error(monkeypatch):
    s = Session(Config(stt="whisper-local", stt_language="te"))
    called = {"emit": []}

    async def fake_emit(kind, **data):
        called["emit"].append((kind, data))

    s.emit = fake_emit

    def timed_out(request):
        raise httpx.ReadTimeout("127.0.0.1:8178 slow")

    monkeypatch.setattr(
        stt.LocalWhisper, "_client", lambda _: httpx.AsyncClient(transport=httpx.MockTransport(timed_out))
    )
    try:
        asyncio.run(s.listen(b"\x00\x10" * 80))
    finally:
        asyncio.run(s.close())

    assert called["emit"] == [("error", {"code": "audio", "message": "Speech service timed out. Try again."})]


@pytest.mark.parametrize(
    "text",
    [
        "ఆపు",
        "ఆపు.",
        "ఆపండి",
        "ఆపేయ్",
        "ఆపేయండి",
        "వద్దు",
        "ఆగు",
        "ఆగండి",
        "రద్దు చేయి",
        "దయచేసి ఆపు",
        "దయచేసి ఆపండి!",
        "ఆపు ఆపు",
    ],
)
def test_telugu_stop_words(text):
    assert is_stop(text)


@pytest.mark.parametrize(
    "text",
    [
        "ఆపకు",
        "ఆపవద్దు",
        "ఆపకండి",
        "ఆపండా",
        "ఆపండ",
        "వదదు",
        "ఆపాయ్",
        "టైమర్ ఆపు",
        "దయచేసి ఓపెన్ చేయి",
        "ఆపు అని టైప్ చేయి",
    ],
)
def test_telugu_non_stop_phrases_are_not_treated_as_stop(text):
    assert not is_stop(text)


@pytest.mark.parametrize("text", ["ఆపేయ్", "ఆపండి", "వద్దు", "దయచేసి ఆపు"])
def test_telugu_stop_words_match_across_nfc_and_nfd(text):
    assert is_stop(unicodedata.normalize("NFC", text))
    assert is_stop(unicodedata.normalize("NFD", text))
