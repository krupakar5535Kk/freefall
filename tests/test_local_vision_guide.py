"""Regression tests for Phase 7C local Ollama qwen3.5 Guide integration."""

import asyncio
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from freefall import draw
from freefall.brain import BrainConfig
from freefall.brain.loop import Brain
from freefall.brain.prompt import GUIDE_PROMPT, system_prompt
from freefall.clock import SessionClock
from freefall.commands import (
    GUIDE_VERBS,
    NORM1000,
    PIXELS,
    Command,
    LineParser,
    Rejected,
    coordinate_space,
    model_box_format,
    model_space,
    parse_all,
    parse_line,
    provider_box_format,
)
from freefall.config import Config
from freefall.providers import get_provider
from freefall.providers.base import ProviderError
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.server.session import Session


# ------------------------------------------------------------------ Task 1: Coordinates
@pytest.mark.parametrize(
    "model,expected_space",
    [
        ("qwen3.5:4b", NORM1000),
        ("qwen3.5", NORM1000),
        ("qwen/qwen3.5-4b", NORM1000),
        ("qwen35:4b", NORM1000),
        ("qwen3-vl:4b-instruct", NORM1000),
        ("openrouter:qwen/qwen3-vl-32b-instruct", NORM1000),
        ("qwen3:4b", PIXELS),
        ("qwen2.5vl:7b", PIXELS),
        ("anthropic/claude-haiku-5-5", PIXELS),
        ("Qwen3-VL/custom-pixel-model", PIXELS),
    ],
)
def test_model_space_qwen35_and_existing_models(model, expected_space):
    assert model_space(model) == expected_space


def test_phase7b_ground_truth_coordinate_conversion():
    # Phase 7B benchmark ground truth on 1280x800 test3_ui.jpg:
    # - Save Settings button: center (1010, 584), bbox (920, 560, w=180, h=48)
    # - Search Files field: center (250, 162), bbox (120, 140, w=260, h=44)
    p = get_provider("ollama:qwen3.5:4b", Config())
    assert coordinate_space(p) == NORM1000
    assert provider_box_format(p) == "xyxy"

    cmds = parse_all(
        'point 786 724 "Save Settings"\n'
        'box 719 703 858 759 "Save Settings"\n'
        'point 193 199 "Search Files"\n'
        'box 94 175 296 228 "Search Files"\n',
        width=1280,
        height=800,
        space=coordinate_space(p),
        guide=True,
        box_format=provider_box_format(p),
    )
    assert all(isinstance(c, Command) for c in cmds)
    pt_save, box_save, pt_search, box_search = cmds
    assert math.hypot(pt_save.args["x"] - 1010, pt_save.args["y"] - 584) <= 7.0
    assert abs(box_save.args["x"] - 920) <= 2 and abs(box_save.args["y"] - 560) <= 2
    assert abs(box_save.args["w"] - 180) <= 3 and abs(box_save.args["h"] - 48) <= 3
    assert math.hypot(pt_search.args["x"] - 250, pt_search.args["y"] - 162) <= 5.0
    assert abs(box_search.args["x"] - 120) <= 2 and abs(box_search.args["y"] - 140) <= 2
    assert abs(box_search.args["w"] - 260) <= 3 and abs(box_search.args["h"] - 44) <= 3


@pytest.mark.parametrize("w,h", [(1920, 1080), (800, 1280), (2560, 1080)])
def test_norm1000_aspect_ratios_and_out_of_bounds(w, h):
    (pt,) = parse_all('point 500 250 "Mid"', width=w, height=h, space=NORM1000, guide=True)
    assert (pt.args["x"], pt.args["y"]) == (w // 2, h // 4)
    bad1 = parse_line("point 1001 500", width=1001, height=1001)
    bad2 = parse_line("point -1 500", width=1001, height=1001)
    assert isinstance(bad1, Rejected) and "outside screenshot" in bad1.reason
    assert isinstance(bad2, Rejected) and "outside screenshot" in bad2.reason


# ------------------------------------------------------------------ Task 2: Box edges
def test_edges_to_rect_and_explicit_xyxy_box_conversion():
    assert draw.edges_to_rect(179, 780, 215, 795) == (179, 780, 36, 15)
    assert isinstance(draw.edges_to_rect(215, 780, 179, 795), draw.Bad)
    assert isinstance(draw.edges_to_rect(100, 100, 100, 200), draw.Bad)

    assert model_box_format("qwen3.5:4b") == "xyxy"
    assert model_box_format("qwen3-vl:8b") == "xywh"
    assert model_box_format("qwen2.5vl:7b") == "xywh"

    # Explicit xyxy parses edges to width/height and converts via norm1000.
    (cmd,) = parse_all(
        'box 179 780 215 795 "Settings Button"',
        width=1280,
        height=800,
        space=NORM1000,
        box_format="xyxy",
    )
    assert isinstance(cmd, Command)
    assert cmd.args == {"x": 229, "y": 624, "w": 46, "h": 12, "label": "Settings Button"}
    assert cmd.raw == 'box 229 624 46 12 "Settings Button"'
    assert cmd.source == 'box 179 780 215 795 "Settings Button"'

    # Invalid / negative dimensions are rejected, never silently flipped to xywh.
    bad_neg = parse_line("box 500 500 100 600", width=1001, height=1001, box_format="xyxy")
    assert isinstance(bad_neg, Rejected) and "non-positive size" in bad_neg.reason
    bad_oob = parse_line("box 179 780 1200 795", width=1001, height=1001, box_format="xyxy")
    assert isinstance(bad_oob, Rejected) and "outside screenshot" in bad_oob.reason

    # Default xywh (existing providers) stays strict and rejects 780+795 > 1001.
    default_rejected = parse_line('box 179 780 215 795 "Settings Button"', width=1001, height=1001)
    assert isinstance(default_rejected, Rejected) and "runs outside screenshot" in default_rejected.reason
    for spec in ("openrouter:anthropic/claude-haiku-5-5", "deepseek:deepseek-flash", "ollama:qwen3-vl:8b"):
        assert provider_box_format(get_provider(spec, Config())) == "xywh"


# ------------------------------------------------------------------ Task 3: Guide answer
def test_guide_multiline_unquoted_and_quoted_answer_parsing():
    phase7b_output = (
        "answer ## How to Open Settings and Start a New Conversation\n"
        "\n"
        '1. **Open Settings**: Click on the "Settings" button located at the bottom left.\n'
        "2. **Start a New Conversation**: Type your prompt or open a new thread.\n"
        "\n"
        'point 179 780 "Settings"\n'
        'box 179 780 215 795 "Settings Button"\n'
        "click 500 500\n"
        "done\n"
    )
    lp = LineParser(width=1280, height=800, space=NORM1000, guide=True, box_format="xyxy")
    out = lp.feed(phase7b_output) + lp.flush()
    assert lp.prose == []
    assert [c.verb for c in out if isinstance(c, Command)] == ["answer", "point_at", "box", "click", "done"]
    ans = out[0]
    assert "## How to Open Settings and Start a New Conversation" in ans.args["text"]
    assert '1. **Open Settings**: Click on the "Settings" button located at the bottom left.' in ans.args["text"]
    assert "2. **Start a New Conversation**: Type your prompt or open a new thread." in ans.args["text"]
    # Neither numbered step became an acting click/type command:
    assert sum(1 for c in out if isinstance(c, Command) and c.verb in ("type", "press")) == 0
    # Explicit click after the answer stays distinct so Guide safety gate rejects it:
    assert "click" not in GUIDE_VERBS

    # Quoted multiline answer also collapses cleanly into one command:
    quoted = 'answer "## Summary\n- First item\n- Second item"\npoint 500 500 "Center"\n'
    out2 = parse_all(quoted, width=1280, height=800, space=NORM1000, guide=True)
    assert [c.verb for c in out2] == ["answer", "point_at"]
    assert out2[0].args["text"] == "## Summary\n- First item\n- Second item"

    # Secret protection still rejects credential prompts inside multiline answers:
    secret = "answer ## Sign in\nPlease enter your password below\ndone\n"
    out3 = parse_all(secret, width=1280, height=800, space=NORM1000, guide=True)
    assert isinstance(out3[0], Rejected) and "password or code" in out3[0].reason


def test_guide_same_line_answer_and_done_variants():
    # Exact Phase 7D failing case: quoted answer followed by standalone `done` on one line.
    line = 'answer "The frontmost application is ChatGPT." done'
    single = parse_line(line, width=1280, height=800)
    assert isinstance(single, Command)
    assert single.verb == "answer"
    assert single.args == {"text": "The frontmost application is ChatGPT."}
    assert single.raw == 'answer "The frontmost application is ChatGPT."'
    assert single.source == line

    # LineParser / parse_all emit both `answer` and `done` cleanly, even under chunked streaming.
    lp = LineParser(width=1280, height=800, space=NORM1000, guide=True, box_format="xyxy")
    streamed = []
    for ch in f"{line}\n":
        streamed.extend(lp.feed(ch))
    streamed.extend(lp.flush())
    assert [c.verb for c in streamed] == ["answer", "done"]
    assert streamed[0].args == {"text": "The frontmost application is ChatGPT."}
    assert streamed[0].raw == 'answer "The frontmost application is ChatGPT."'
    assert streamed[1].args == {"text": ""} and streamed[1].raw == "done"
    assert [c.index for c in streamed] == [0, 1]
    assert lp.prose == []

    # Compact same-line answer + done, options before done, positioned answer, and element answer.
    hello = parse_all('answer "Hello" done', width=1280, height=800, space=NORM1000, guide=True)
    assert [(c.verb, c.args) for c in hello] == [("answer", {"text": "Hello"}), ("done", {"text": ""})]

    kept = parse_all('answer "Hello" keep done', width=1280, height=800, space=NORM1000, guide=True)
    assert [(c.verb, c.args) for c in kept] == [("answer", {"text": "Hello", "keep": True}), ("done", {"text": ""})]

    placed = parse_all('answer 500 500 "Look" done', width=1280, height=800, space=NORM1000, guide=True)
    assert [(c.verb, c.args) for c in placed] == [
        ("answer", {"x": 640, "y": 400, "text": "Look"}),
        ("done", {"text": ""}),
    ]

    el_table = {1: {"role": "AXButton", "title": "Save", "x": 10, "y": 10, "w": 80, "h": 24}}
    el_out = parse_all('answer #1 "Look" done', elements=el_table, guide=True)
    assert [(c.verb, c.args["text"] if "text" in c.args else "") for c in el_out] == [
        ("el_answer", "Look"),
        ("done", ""),
    ]


def test_guide_separate_line_and_multiline_answer_with_done():
    sep = parse_all('answer "Hello"\ndone\n', width=1280, height=800, space=NORM1000, guide=True)
    assert [(c.verb, c.args) for c in sep] == [("answer", {"text": "Hello"}), ("done", {"text": ""})]

    md_unquoted = parse_all(
        "answer ## Visible Controls\n1. File menu\n2. Search field\ndone\n",
        width=1280,
        height=800,
        space=NORM1000,
        guide=True,
    )
    assert [(c.verb, c.args) for c in md_unquoted] == [
        ("answer", {"text": "## Visible Controls\n1. File menu\n2. Search field"}),
        ("done", {"text": ""}),
    ]

    md_quoted_trailing = parse_all(
        'answer "## Visible Controls\n1. File menu\n2. Done button" done\n',
        width=1280,
        height=800,
        space=NORM1000,
        guide=True,
    )
    assert [(c.verb, c.args) for c in md_quoted_trailing] == [
        ("answer", {"text": "## Visible Controls\n1. File menu\n2. Done button"}),
        ("done", {"text": ""}),
    ]


def test_guide_answer_preserves_done_inside_text_and_rejects_malformed():
    # The word "done" inside quotes or unquoted prose is never interpreted as a `done` command.
    inside = parse_all('answer "The task is done"', width=1280, height=800, space=NORM1000, guide=True)
    assert [(c.verb, c.args) for c in inside] == [("answer", {"text": "The task is done"})]

    quoted_word = parse_all('answer "Say \\"done\\" now" done', width=1280, height=800, space=NORM1000, guide=True)
    assert [(c.verb, c.args) for c in quoted_word] == [
        ("answer", {"text": 'Say "done" now'}),
        ("done", {"text": ""}),
    ]

    unquoted_prose = parse_all("answer The review is done", width=1280, height=800, space=NORM1000, guide=True)
    assert [(c.verb, c.args) for c in unquoted_prose] == [("answer", {"text": "The review is done"})]

    # Malformed answer syntax & invalid trailing tokens/commands on the answer line stay rejected.
    bad_cases = [
        'answer "unterminated done',
        'answer "unterminated\ndone',
        'answer "" done',
        'answer "   " done',
        'answer "Hello" foo',
        'answer "Hello" foo done',
        'answer "Hello" done foo',
        'answer "Hello" done done',
        'answer "Hello" "done"',
        'answer "Hello" done "extra"',
        'answer "Hello" done keep',
        'answer "Hello" done=1',
        'answer "Hello" click 10 20',
        'answer "Hello" click 10 20 done',
        "answer #1 done",
        'box 1 1 5 5 "x" done',
    ]
    for sample in bad_cases:
        out = parse_all(sample, width=1280, height=800, space=NORM1000, guide=True)
        assert out and all(isinstance(item, Rejected) for item in out), (sample, out)

    # Invalid command on a subsequent line after a valid answer still fails validation cleanly.
    invalid_followup = parse_all('answer "Hello"\nclick 500\ndone\n', width=1280, height=800, space=NORM1000, guide=True)
    assert [type(item) for item in invalid_followup] == [Command, Rejected, Command]
    assert invalid_followup[0].verb == "answer" and invalid_followup[2].verb == "done"

    # Explicit unsafe action after `answer` stays distinct so Guide SafetyGate still refuses it.
    unsafe_followup = parse_all('answer "Hello"\nclick 500 500\ndone\n', width=1280, height=800, space=NORM1000, guide=True)
    assert [c.verb for c in unsafe_followup if isinstance(c, Command)] == ["answer", "click", "done"]
    assert "click" not in GUIDE_VERBS


def test_brain_completes_single_line_answer_done_in_one_turn():
    from io import BytesIO
    from PIL import Image
    from freefall.capture.ring import FrameRing
    from freefall.decide.local import LocalDecider
    from freefall.types import Frame

    class FakeOllamaQwen35(FakeProvider):
        coordinate_space = NORM1000
        box_format = "xyxy"
        compact_guide = True

    class RecSink:
        def __init__(self):
            from freefall.act.events import HeldState
            from freefall.safety.killswitch import KillSwitch

            self.held = HeldState()
            self.killswitch = KillSwitch()
            self.executed = []

        async def execute(self, cmd, frame):
            from freefall.act.executor import ExecResult

            self.executed.append(cmd)
            return ExecResult(cmd)

        def release_all(self):
            return []

    async def run():
        buf = BytesIO()
        Image.new("RGB", (1280, 800), (20, 20, 20)).save(buf, format="JPEG")
        ring = FrameRing(4)
        ring.push(Frame(buf.getvalue(), 1280, 800, 0.1), seq=1)

        sink = RecSink()
        provider = FakeOllamaQwen35(
            model="qwen3.5:4b",
            script='answer "The frontmost application is ChatGPT." done\nclick 500 500\n',
        )
        brain = Brain(
            provider=provider,
            decider=LocalDecider(),
            ring=ring,
            executor=sink,
            gate=SafetyGate(decider=LocalDecider()),
            clock=SessionClock(),
            config=BrainConfig(guide=True, draw=True, platform="macos"),
        )
        res = await brain.run("Name the frontmost application")
        assert res.status == "done" and res.turns == 1
        assert [c.verb for c in sink.executed] == ["answer", "done"]
        assert sink.executed[0].args == {"text": "The frontmost application is ChatGPT."}
        assert "click" not in [c.verb for c in sink.executed]

    asyncio.run(run())


# ------------------------------------------------------------------ Task 4: Timeouts
def test_local_timeouts_are_scoped_and_preserve_cancellation():
    cfg = Config()
    local = get_provider("ollama:qwen3.5:4b", cfg)
    assert local.read_timeout == 180.0
    assert local.compact_guide is True
    assert cfg.deadline_for("ollama:qwen3.5:4b") == 240.0

    # Cloud providers keep defaults:
    assert get_provider("openrouter:google/gemini-3.1-flash-lite", cfg).read_timeout is None
    assert get_provider("deepseek:deepseek-flash", cfg).read_timeout is None
    assert cfg.deadline_for("openrouter:google/gemini-3.1-flash-lite") == 120.0
    assert Config(max_seconds=0).deadline_for("ollama:qwen3.5:4b") == 0.0

    # Local read timeout triggers clear ProviderError without hanging:
    class SlowHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            time.sleep(0.8)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), SlowHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        slow_cfg = Config(base_urls={"ollama": f"http://127.0.0.1:{port}/v1"}, local_timeout_s=0.15)
        slow_p = get_provider("ollama:qwen3.5:4b", slow_cfg)

        async def collect():
            return [c async for c in slow_p.stream([], max_tokens=10)]

        with pytest.raises(ProviderError, match="timed out"):
            asyncio.run(collect())
    finally:
        srv.shutdown()
        srv.server_close()

    # Unreachable local server surfaces actionable message:
    down_cfg = Config(base_urls={"ollama": "http://127.0.0.1:1/v1"})
    down_p = get_provider("ollama:qwen3.5:4b", down_cfg)

    async def collect_down():
        return [c async for c in down_p.stream([], max_tokens=10)]

    with pytest.raises(ProviderError, match="ollama serve"):
        asyncio.run(collect_down())


# ------------------------------------------------------------------ Task 6: Prompt & End-to-End Brain Safety
def test_compact_local_guide_prompt_and_brain_guide_refusal(tmp_path):
    p_local = system_prompt(NORM1000, guide=True, compact=True, box_format="xyxy", platform="macos")
    assert len(p_local) < len(GUIDE_PROMPT)
    assert "0-1000 grid" in p_local
    assert "box X1 Y1 X2 Y2" in p_local
    assert "frontmost" in p_local.lower()
    assert system_prompt(guide=True, platform="macos") == GUIDE_PROMPT

    # End-to-end Brain test (offline FakeProvider wearing qwen3.5 attributes):
    class FakeOllamaQwen35(FakeProvider):
        coordinate_space = NORM1000
        box_format = "xyxy"
        compact_guide = True

    class RecSink:
        def __init__(self):
            from freefall.act.events import HeldState
            from freefall.safety.killswitch import KillSwitch

            self.held = HeldState()
            self.killswitch = KillSwitch()
            self.executed = []

        async def execute(self, cmd, frame):
            from freefall.act.executor import ExecResult

            self.executed.append(cmd)
            return ExecResult(cmd)

        def release_all(self):
            return []

    async def run():
        from io import BytesIO
        from PIL import Image
        from freefall.capture.ring import FrameRing
        from freefall.decide.local import LocalDecider
        from freefall.types import Frame

        buf = BytesIO()
        Image.new("RGB", (1280, 800), (20, 20, 20)).save(buf, format="JPEG")
        ring = FrameRing(4)
        ring.push(Frame(buf.getvalue(), 1280, 800, 0.1), seq=1)

        sink = RecSink()
        provider = FakeOllamaQwen35(
            model="qwen3.5:4b",
            script=(
                "answer ## Open Settings\n"
                "1. Click Settings at bottom-left.\n"
                'point 179 780 "Settings"\n'
                'box 179 780 215 795 "Settings"\n'
                "click 179 780\n"
                "done\n"
            ),
        )
        brain = Brain(
            provider=provider,
            decider=LocalDecider(),
            ring=ring,
            executor=sink,
            gate=SafetyGate(decider=LocalDecider()),
            clock=SessionClock(),
            config=BrainConfig(guide=True, draw=True, platform="macos"),
        )
        res = await brain.run("Where is Settings?")
        assert res.status == "done" and res.turns == 1
        verbs = [c.verb for c in sink.executed]
        assert verbs == ["answer", "point_at", "box", "done"]
        assert "click" not in verbs
        assert any("click" in item and "guide mode never acts" in item for item in brain.confirmed)
        assert sink.executed[2].args == {"x": 229, "y": 624, "w": 46, "h": 12, "label": "Settings"}

    asyncio.run(run())


def test_local_ollama_vision_frame_resized_960_quality_85_and_scoped():
    import base64
    from io import BytesIO
    from PIL import Image, ImageDraw
    from freefall.capture.gate import downscale, encode_jpeg
    from freefall.providers.base import Message
    from freefall.providers.openai_compatible import OLLAMA_IMAGE_MAX_EDGE, OLLAMA_IMAGE_QUALITY
    from freefall.types import Frame

    assert (OLLAMA_IMAGE_MAX_EDGE, OLLAMA_IMAGE_QUALITY) == (960, 85)

    cfg = Config()
    ollama_p = get_provider("ollama:qwen3.5:4b", cfg)
    assert ollama_p.image_max_edge == 960
    assert ollama_p.image_jpeg_quality == 85

    # Cloud and non-Ollama compatible providers stay untouched.
    for spec in ("openrouter:qwen/qwen3-vl-32b-instruct", "deepseek:deepseek-flash", "lmstudio:qwen"):
        other = get_provider(spec, cfg)
        assert getattr(other, "image_max_edge", None) is None

    # Create a 1280x800 frame with fine UI details encoded at q=70.
    img = Image.new("RGB", (1280, 800), (24, 28, 34))
    dr = ImageDraw.Draw(img)
    dr.rectangle([120, 140, 380, 184], outline=(200, 220, 255), width=2)
    dr.rectangle([920, 560, 1100, 608], fill=(40, 120, 220))
    orig_jpeg = encode_jpeg(img, quality=70)
    frame = Frame(orig_jpeg, 1280, 800, 0.25)

    # Local Ollama payload downscales to 960x600 at JPEG q=85 without mutating Frame dimensions.
    payload = ollama_p.payload([Message("user", "Describe")], [frame], 200)
    data_url = payload["messages"][-1]["content"][0]["image_url"]["url"]
    assert data_url.startswith("data:image/jpeg;base64,")
    out_bytes = base64.b64decode(data_url.split(",", 1)[1])
    with Image.open(BytesIO(out_bytes)) as decoded:
        assert decoded.format == "JPEG"
        assert decoded.size == (960, 600)
    with Image.open(BytesIO(orig_jpeg)) as decoded_src:
        expected_q85 = encode_jpeg(downscale(decoded_src, 960), quality=85)
        expected_q70 = encode_jpeg(downscale(decoded_src, 960), quality=70)
    assert out_bytes == expected_q85 and out_bytes != expected_q70
    assert (frame.width, frame.height, frame.jpeg) == (1280, 800, orig_jpeg)

    # Other aspect ratios preserve aspect ratio, and smaller frames never upscale.
    img_16_9 = Image.new("RGB", (1920, 1080), (40, 50, 60))
    f_16_9 = Frame(encode_jpeg(img_16_9, quality=70), 1920, 1080, 0.3)
    url_16_9 = ollama_p.payload([Message("user", "Hi")], [f_16_9], 50)["messages"][-1]["content"][0]["image_url"]["url"]
    with Image.open(BytesIO(base64.b64decode(url_16_9.split(",", 1)[1]))) as dec_16_9:
        assert dec_16_9.size == (960, 540)

    img_small = Image.new("RGB", (640, 400), (40, 50, 60))
    f_small = Frame(encode_jpeg(img_small, quality=70), 640, 400, 0.4)
    url_small = ollama_p.payload([Message("user", "Hi")], [f_small], 50)["messages"][-1]["content"][0]["image_url"]["url"]
    with Image.open(BytesIO(base64.b64decode(url_small.split(",", 1)[1]))) as dec_small:
        assert dec_small.size == (640, 400)

    # OpenRouter / non-Ollama providers keep original 1280x800 bytes untouched.
    or_p = get_provider("openrouter:qwen/qwen3-vl-32b-instruct", cfg)
    or_url = or_p.payload([Message("user", "Hi")], [frame], 200)["messages"][-1]["content"][0]["image_url"]["url"]
    assert or_url == frame.data_url()

    # Non-decodable stub bytes fall back cleanly.
    stub = Frame(b"\xff\xd8jpeg", 320, 200, 0.0)
    stub_url = ollama_p.payload([Message("user", "Hi")], [stub], 50)["messages"][-1]["content"][0]["image_url"]["url"]
    assert stub_url == stub.data_url()


def test_guide_context_trims_empty_metadata_and_unused_draw_visible_note():
    from io import BytesIO
    from PIL import Image
    from freefall.brain.prompt import DRAW_VISIBLE_NOTE, GUIDE_PROMPT_LOCAL, build_context
    from freefall.capture.ring import FrameRing
    from freefall.decide.local import LocalDecider
    from freefall.types import Frame

    # GUIDE_PROMPT_LOCAL stays intact inside local Guide system prompts.
    assert "answer \"text\"" in GUIDE_PROMPT_LOCAL
    assert "Identify the frontmost app/window first" in GUIDE_PROMPT_LOCAL

    f = Frame(b"", 1280, 800, 1.0)
    empty_guide_ctx = build_context(
        task="What is on screen?",
        frame=f,
        turn=1,
        max_turns=8,
        held="none",
        confirmed=[],
        feedback=[],
        space=NORM1000,
        guide=True,
    )
    assert "Held modifiers:" not in empty_guide_ctx
    assert "Confirmed commands:" not in empty_guide_ctx
    assert "User asks: What is on screen?" in empty_guide_ctx
    assert "write every X Y on the 0-1000 grid" in empty_guide_ctx
    assert "Mode: guide." in empty_guide_ctx
    assert "Turn 1 of 8. Reply with command lines only." in empty_guide_ctx

    # Non-empty values in Guide and default empty metadata in non-Guide stay present.
    non_empty_guide_ctx = build_context(
        task="What next?",
        frame=f,
        turn=2,
        max_turns=8,
        held="shift",
        confirmed=["inspect 0 0 400 400 (ok)"],
        feedback=[],
        space=NORM1000,
        guide=True,
    )
    assert "Held modifiers: shift" in non_empty_guide_ctx
    assert "Confirmed commands: inspect 0 0 400 400 (ok)" in non_empty_guide_ctx

    dry_ctx = build_context(
        task="Do something",
        frame=f,
        turn=1,
        max_turns=8,
        held="none",
        confirmed=[],
        feedback=[],
        dry_run=True,
        guide=False,
    )
    assert "Held modifiers: none" in dry_ctx and "Confirmed commands: none" in dry_ctx

    # Brain omits DRAW_VISIBLE_NOTE for compact local providers until overlays actually render, and clears it on `clear`.
    class FakeOllamaQwen35(FakeProvider):
        coordinate_space = NORM1000
        box_format = "xyxy"
        compact_guide = True

    class RecSink:
        def __init__(self):
            from freefall.act.events import HeldState
            from freefall.safety.killswitch import KillSwitch

            self.held = HeldState()
            self.killswitch = KillSwitch()
            self.executed = []

        async def execute(self, cmd, frame):
            from freefall.act.executor import ExecResult

            self.executed.append(cmd)
            return ExecResult(cmd)

        def release_all(self):
            return []

    async def run():
        buf = BytesIO()
        Image.new("RGB", (1280, 800), (20, 20, 20)).save(buf, format="JPEG")
        ring = FrameRing(4)
        ring.push(Frame(buf.getvalue(), 1280, 800, 0.1), seq=1)

        sink = RecSink()
        provider = FakeOllamaQwen35(
            model="qwen3.5:4b",
            script=[
                'box 100 100 300 200 "Target"\ninspect 0 0 500 500\n',
                "clear\ninspect 0 0 500 500\n",
                'answer "Done checking." done\n',
            ],
        )
        brain = Brain(
            provider=provider,
            decider=LocalDecider(),
            ring=ring,
            executor=sink,
            gate=SafetyGate(decider=LocalDecider()),
            clock=SessionClock(),
            config=BrainConfig(guide=True, draw=True, draw_visible=True, platform="macos"),
        )
        res = await brain.run("Check overlays across turns")
        assert res.status == "done" and res.turns == 3
        turn1_sys = provider.calls[0]["messages"][0].content
        turn2_sys = provider.calls[1]["messages"][0].content
        turn3_sys = provider.calls[2]["messages"][0].content
        assert DRAW_VISIBLE_NOTE not in turn1_sys
        assert DRAW_VISIBLE_NOTE in turn2_sys
        assert DRAW_VISIBLE_NOTE not in turn3_sys
        assert "click X Y" not in turn1_sys and "Mode: guide." in provider.calls[0]["messages"][1].content

    asyncio.run(run())
