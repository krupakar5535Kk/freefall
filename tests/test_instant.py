"""Instant commands: matched before any model call, run through the safety
gate and the session's mode. No TCP, no model, no key, no real input."""

import asyncio
import json
import socket
import statistics
import sys
import time
from contextlib import asynccontextmanager
from io import BytesIO

import pytest
from PIL import Image

from freefall import instant
from freefall.commands import Command, Rejected, parse_line
from freefall.config import Config
from freefall.safety.gate import SafetyGate
from freefall.server import Hub
from freefall.server.session import HEADER
from brain_host import as_brain_host
from ws_test_server import socket_dir, ws_connection


# ------------------------------------------------------------------ grammar
@pytest.mark.parametrize(
    "text, kind, extra",
    [
        ("scroll down", "scroll", dict(dy=360)),
        ("Scroll up 5", "scroll", dict(dy=-600)),
        ("scroll down by 2 notches", "scroll", dict(dy=240)),
        ("scroll down a bit", "scroll", dict(dy=120)),
        ("scroll up a lot", "scroll", dict(dy=-960)),
        ("please scroll down.", "scroll", dict(dy=360)),
        ("Scroll down a full page", "scroll", dict(pages=1.0, dy=0)),
        ("scroll down a page", "scroll", dict(pages=1.0)),
        ("scroll up one whole screen", "scroll", dict(pages=-1.0)),
        ("scroll down 2 pages", "scroll", dict(pages=2.0)),
        ("scroll down three pages", "scroll", dict(pages=3.0)),
        ("scroll up half a page", "scroll", dict(pages=-0.5)),
        ("page down", "scroll", dict(pages=1.0)),
        ("Page up.", "scroll", dict(pages=-1.0)),
        ("Another page, please", "scroll", dict(pages=1.0)),
        ("one more page", "scroll", dict(pages=1.0)),
        ("next tab", "press", dict(keys=("control", "tab"))),
        ("go to the previous tab", "press", dict(keys=("control", "shift", "tab"))),
        ("zoom in", "press", dict(keys=("cmd", "="))),
        ("zoom out", "press", dict(keys=("cmd", "-"))),
        ("press cmd+t", "press", dict(keys=("cmd", "t"))),
        # Any whitespace after the verb, not just a literal space (#422):
        # pasted text with a tab or nonbreaking space is still this command.
        ("press\tcmd+t", "press", dict(keys=("cmd", "t"))),
        ("press\u00a0cmd+t", "press", dict(keys=("cmd", "t"))),
        ("press command shift t", "press", dict(keys=("cmd", "shift", "t"))),
        ("press return", "press", dict(keys=("return",))),
        ("click", "click", dict(count=1, button="left")),
        ("double click", "click", dict(count=2)),
        ("double\tclick", "click", dict(count=2)),
        ("right-click here", "click", dict(button="right")),
        ("right\u00a0click", "click", dict(button="right")),
        # A run of whitespace between the modifier and "click" is still that
        # click (#422): pasted text often carries tabs, double spaces or
        # nonbreaking spaces, and none of them may downgrade the action.
        ("double  click", "click", dict(count=2)),
        ("right  click", "click", dict(button="right")),
        ("double\u00a0\u00a0click", "click", dict(count=2)),
        ("right \t click", "click", dict(button="right")),
        ("double \u00a0 click", "click", dict(count=2)),
        ("right\u2003click", "click", dict(button="right")),
        ("type hello world", "type", dict(text="hello world")),
        ('type "see you at 5, ok"', "type", dict(text="see you at 5, ok")),
        ("type\thello", "type", dict(text="hello")),
        ("type\u00a0hello", "type", dict(text="hello")),
        ("open Safari", "open", dict(text="Safari")),
        ("open\tSafari", "open", dict(text="Safari")),
        ("open\u00a0Safari", "open", dict(text="Safari")),
        ("open the Downloads folder", "open", dict(text="Downloads")),
        ("open System Settings", "open", dict(text="System Settings")),
        ("open ~/Projects", "open", dict(text="~/Projects")),
    ],
)
def test_grammar_matches(text, kind, extra):
    m = instant.match(text, platform="macos")  # cmd zoom; ctrl off macOS (test_platform.py)
    assert m is not None and m.kind == kind
    for k, v in extra.items():
        assert getattr(m, k) == v


@pytest.mark.parametrize(
    "text",
    [
        "find the cheapest flight to Lisbon",
        "open settings and turn on dark mode",
        "open the file in Preview",
        "type a reply to Anna",
        "type thanks, see you then",
        "press the blue button",
        "scroll down and click buy",
        "scroll down 500",
        "click the Send button",
        "again",  # no scroll yet
        "a little more",
        "",
        "   ",
        "type",
        "open",
    ],
)
def test_everything_else_goes_to_the_model(text):
    assert instant.match(text) is None


@pytest.mark.parametrize("gap", [" \t\u00a0", " " * 600], ids=["mixed", "padded"])
def test_strip_only_the_separators_of_trailing_words(gap):
    assert instant.match(f"open my Rain  Notes{gap}APP,{gap}Please.!") == instant.Intent("open", text="Rain  Notes")
    assert instant.match(f"open the Downloads{gap}folder{gap}application") == instant.Intent("open", text="Downloads")
    assert instant.match(f"press the ctrl+t{gap}keys{gap}please") == instant.Intent("press", keys=("control", "t"))
    assert instant.match(f'type "hello  there"{gap}please') == instant.Intent("type", text="hello  there")
    assert instant.match(f"scroll down,,{gap}please!") is None


def test_padded_requests_match_or_fall_through_promptly():
    # Pasted columns can contain long runs of spaces. As in the safety
    # timing test, take the best of three to tolerate a busy runner.
    gap = " " * 1900
    elapsed = []
    for _ in range(3):
        start = time.perf_counter()
        assert instant.match(f'type "A{gap}B"') == instant.Intent("type", text=f"A{gap}B")
        assert instant.match(f"press ctrl{gap}t") == instant.Intent("press", keys=("control", "t"))
        assert instant.match(f"open Downloads{gap}folder") == instant.Intent("open", text="Downloads")
        assert instant.match(f"open Notes{gap}and type hello") is None
        assert instant.match(f"scroll down,{gap}please continue") is None
        elapsed.append(time.perf_counter() - start)
    assert min(elapsed) < 0.05, elapsed


def test_again_and_a_little_more_only_within_15_s_of_a_scroll():
    last = (100.0, 0, 360)
    again = instant.match("again", last_scroll=last, now=114.9)
    assert again.kind == "repeat" and again.scale == 1.0
    more = instant.match("a little more", last_scroll=last, now=101)
    assert more.kind == "repeat" and more.scale == 0.5
    assert instant.plan(more, 200, 100) == ["scroll 100 50 0 180"]
    assert instant.plan(again, 200, 100) == ["scroll 100 50 0 360"]
    assert instant.match("again", last_scroll=last, now=115.1) is None
    assert instant.match("keep going", last_scroll=(0, 0, -120), now=3).dy == -120
    # Half of a one-line scroll is still one line, same direction.
    assert instant.plan(instant.match("a bit more", last_scroll=(0, 0, -40), now=1), 10, 10) == ["scroll 5 5 0 -40"]


def test_a_page_is_most_of_the_frame_height_and_another_page_repeats_it():
    """Demo parity: "Scroll down a full page" then "Another page, please" run
    with no model call, so they fit a 3 to 4 second budget."""
    page = instant.match("Scroll down a full page")
    assert instant.plan(page, 1280, 800) == ["scroll 640 400 0 680"]  # 85% of 800
    assert instant.plan(instant.match("scroll up 2 pages"), 1280, 800) == ["scroll 640 400 0 -1360"]
    assert instant.plan(instant.match("scroll down half a page"), 1280, 800, (10, 20)) == ["scroll 10 20 0 340"]
    # Within 15 s of a scroll, "another page" repeats that scroll, direction included.
    up = instant.match("Another page, please", last_scroll=(100.0, 0, -680), now=105.0)
    assert up.kind == "repeat" and instant.plan(up, 1280, 800) == ["scroll 640 400 0 -680"]
    # Later than that, or with no scroll before, it is one page down.
    late = instant.match("another page", last_scroll=(100.0, 0, -680), now=130.0)
    assert late.kind == "scroll" and late.pages == 1.0
    assert instant.match("another one", last_scroll=(100.0, 0, 680), now=101.0).kind == "repeat"
    # Not page scrolls: these still go to the model.
    for text in (
        "another",
        "another one",
        "scroll down 40 pages",
        "scroll down a page and click the link",
        "go to the next page of results",
        "another tab",
    ):
        assert instant.match(text) is None, text


def test_plan_lines_parse_and_pass_through_the_gate():
    lines = []
    for text in ["scroll down", "next tab", "zoom in", "press cmd+t", "type hi", "open Safari"]:
        lines += instant.plan(instant.match(text, platform="macos"), 640, 400)
    assert lines == [
        "scroll 320 200 0 360",
        "press control+tab",
        "press cmd+=",
        "press cmd+t",
        'type "hi"',
        'open "Safari"',
    ]
    for line in lines:
        assert isinstance(parse_line(line, width=640, height=400), Command)
    # The click needs the pointer; outside the frame it is refused.
    click = instant.match("click")
    assert instant.plan(click, 640, 400, (10, 20)) == ["click 10 20"]
    assert instant.plan(instant.match("right click"), 640, 400, (10, 20)) == ["click 10 20 right"]
    assert instant.plan(instant.match("double click"), 640, 400, (10, 20)) == ["double 10 20"]
    with pytest.raises(instant.InstantError):
        instant.plan(click, 640, 400, None)
    with pytest.raises(instant.InstantError):
        instant.plan(click, 640, 400, (700, 20))
    # Scrolls land at the pointer when it is over the frame.
    assert instant.plan(instant.match("scroll up"), 640, 400, (5, 6)) == ["scroll 5 6 0 -360"]


@pytest.mark.parametrize("platform", ["macos", "windows"])
def test_open_is_a_gated_command(monkeypatch, platform):
    # The client's own platform, with its brain on the same machine.
    as_brain_host(monkeypatch, platform)
    gate = SafetyGate(platform=platform)
    cmd = parse_line('open "Safari"')
    assert isinstance(cmd, Command) and cmd.verb == "open" and cmd.args["text"] == "Safari"
    assert isinstance(parse_line('open ""'), Rejected)
    assert gate.needs_risk_check(cmd)
    # Scrolls and the tab and zoom combos are navigation: no risk call.
    for text in ["scroll down", "next tab", "previous tab", "zoom in", "zoom out"]:
        line = instant.plan(instant.match(text, platform=platform), 640, 400)[0]
        assert not gate.needs_risk_check(parse_line(line, width=640, height=400)), line
    # Dangerous text typed instantly is still denied by the gate's rules.
    typed = instant.plan(instant.match('type "sudo rm -rf /"', platform=platform), 10, 10)[0]
    assert asyncio.run(gate.check(parse_line(typed))).action == "deny"


def test_pointer_maps_through_region_or_display():
    class F:
        width, height = 128, 96
        meta = {"display": 7}

    displays = {7: {"id": 7, "width_pt": 64, "height_pt": 48, "scale": 2, "origin": [100, 50]}}
    assert instant.pointer_in_frame(110, 60, F, displays) == (20, 20)
    assert instant.pointer_in_frame(99, 60, F, displays) is None
    assert instant.pointer_in_frame(110, 60, F, {}) is None
    F.meta = {"display": 7, "region": [0, 0, 256, 192]}
    assert instant.pointer_in_frame(128, 96, F, displays) == (64, 48)
    assert instant.pointer_in_frame(float("nan"), 1, F, displays) is None


# ------------------------------------------------------------- session wire
def frame(seq=17):
    buf = BytesIO()
    Image.new("RGB", (128, 96), "white").save(buf, "JPEG")
    return HEADER.pack(1, 0.5, seq) + buf.getvalue()


async def send(ws, kind, **data):
    await ws.send(json.dumps(dict(type=kind, data=data)))


async def until(ws, kind, **fields):
    async with asyncio.timeout(3):
        while True:
            event = json.loads(await ws.recv())
            data = event["data"]
            if event["type"] == kind and fields.items() <= data.items():
                return data


class NoNetwork:
    """Fails and counts any attempt to reach the network (unix sockets pass).

    On Windows only, a connection to a socket this process listens on passes
    too: it never leaves the process, asyncio builds its self-pipe that way
    there, and the test server listens on loopback TCP (ws_test_server).
    The Windows proactor connects with ConnectEx, not socket.connect, so there
    an asyncio connection to an IP literal is not seen by this guard."""

    def __init__(self, monkeypatch):
        self.calls = []
        real_connect = socket.socket.connect
        real_connect_ex = socket.socket.connect_ex
        real_listen = socket.socket.listen
        listening = set()
        me = self

        def listen(sock, *args):
            result = real_listen(sock, *args)
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                listening.add(sock.getsockname()[:2])
            return result

        def leaves_process(sock, address):
            return sock.family in (socket.AF_INET, socket.AF_INET6) and tuple(address[:2]) not in listening

        def connect(sock, address):
            if leaves_process(sock, address):
                me.calls.append(("connect", address))
                raise AssertionError(f"network call to {address}")
            return real_connect(sock, address)

        def connect_ex(sock, address):
            if leaves_process(sock, address):
                me.calls.append(("connect_ex", address))
                raise AssertionError(f"network call to {address}")
            return real_connect_ex(sock, address)

        def getaddrinfo(*args, **kwargs):
            me.calls.append(("getaddrinfo", args[:2]))
            raise AssertionError("DNS lookup")

        def no_model(*args, **kwargs):
            me.calls.append(("model", args[:1]))
            raise AssertionError("a model was built")

        if sys.platform == "win32":
            monkeypatch.setattr(socket.socket, "listen", listen)
        monkeypatch.setattr(socket.socket, "connect", connect)
        monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
        monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
        monkeypatch.setattr("freefall.server.session.get_provider", no_model)


@asynccontextmanager
async def client(mode="dry-run", modes=None, **cfg):
    # A real provider and decider spec with no key set: instant commands must
    # not need either.
    config = Config(**{"provider": "openai:gpt-6-luna", "decider": "openai:gpt-6-luna", "stt": "fake:search", **cfg})
    hub = Hub(config)
    with socket_dir() as tmp:
        async with ws_connection(hub.websocket, tmp + "/ws") as ws:
            await send(
                ws,
                "session.create",
                mode=mode,
                modes=modes or ["dry-run", "background", "drive"],
                drive_consent=True,
                displays=[dict(id=7, width_pt=64, height_pt=48, scale=2, origin=[100, 50])],
            )
            await until(ws, "computer.label.updated", label="Listening")
            await ws.send(frame())
            await send(ws, "media.frame.meta", seq=17, display=7)
            s = next(iter(hub.sessions))
            await s.ring.wait_first()
            yield ws, s


async def ack(ws, c, ok=True, error=None):
    r = dict(cmd_id=c["cmd_id"], at=1, ok=ok)
    if error:
        r["error"] = error
    await send(ws, "computer.command.results", results=[r])


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_no_network_passes_only_this_process_listeners_and_only_on_windows(monkeypatch, platform):
    monkeypatch.setattr(sys, "platform", platform)
    net = NoNetwork(monkeypatch)
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        own = server.getsockname()
        blocked = [("127.0.0.1", 9), ("127.0.0.2", own[1])]  # a local model server; same port, other host
        if platform == "win32":
            with socket.socket() as inside:
                inside.connect(own)
        else:
            blocked.insert(0, own)  # macOS and Linux stay as strict as before
        for address in blocked:
            with socket.socket() as outside, pytest.raises(AssertionError, match="network call"):
                outside.connect(address)
    assert net.calls == [("connect", a) for a in blocked]


def test_done_check_scroll_down_text_to_posted_event_under_50_ms_no_network(monkeypatch):
    """Done check: typed "scroll down" -> `computer.commands` posted to the
    client and acknowledged, under 50 ms, with zero network calls."""
    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    net = NoNetwork(monkeypatch)
    to_command, to_ack = [], []

    async def run():
        async with client("dry-run") as (ws, s):
            for _ in range(7):
                t0 = time.perf_counter()
                await send(ws, "input.text.append", text="scroll down")
                c = (await until(ws, "computer.commands"))["cmds"][0]
                to_command.append((time.perf_counter() - t0) * 1000)
                assert c["line"] == "scroll 64 48 0 360" and c["mode"] == "dry-run"
                await ack(ws, c)
                report = await until(ws, "clock.report", cmd_id=c["cmd_id"])
                to_ack.append((time.perf_counter() - t0) * 1000)
                assert report["inf"] is not None
                await until(ws, "computer.label.updated", label="Listening")
                await asyncio.wait_for(s.job, 1)

    asyncio.run(run())
    print(
        f"\ninstant scroll: text->posted median {statistics.median(to_command):.1f} ms "
        f"(max {max(to_command):.1f}), text->acknowledged median {statistics.median(to_ack):.1f} ms "
        f"(max {max(to_ack):.1f}), network calls {len(net.calls)}"
    )
    assert net.calls == []
    assert statistics.median(to_command) < 50
    assert statistics.median(to_ack) < 50


def test_instant_runs_through_gate_and_mode(monkeypatch):
    NoNetwork(monkeypatch)

    async def run():
        async with client("background") as (ws, s):
            await send(ws, "input.text.append", text="next tab")
            safety = await until(ws, "computer.safety.finished")
            assert safety["outcome"] == "allow"  # control+tab is a safe navigation combo
            c = (await until(ws, "computer.commands"))["cmds"][0]
            assert c["line"] == "press control+tab" and c["mode"] == "background"
            await ack(ws, c)
            done = await until(ws, "task.updated", state="done")
            assert done["title"] == "next tab"
            await asyncio.wait_for(s.job, 1)

            # The gate's rules apply: dangerous text is denied, nothing is sent.
            await send(ws, "input.text.append", text='type "sudo rm -rf ~"')
            assert (await until(ws, "computer.safety.finished"))["outcome"] == "block"
            err = await until(ws, "error", code="instant")
            assert "did not run" in err["message"]
            await asyncio.wait_for(s.job, 1)
            assert not any(v == "type" for _, v, _ in s.acted)

    asyncio.run(run())


def test_again_repeats_the_last_scroll_and_click_uses_the_pointer(monkeypatch):
    NoNetwork(monkeypatch)

    async def run():
        async with client("drive") as (ws, s):
            await send(ws, "input.text.append", text="scroll down 2", pointer=dict(x=110, y=60))
            c = (await until(ws, "computer.commands"))["cmds"][0]
            assert c["line"] == "scroll 20 20 0 240" and c["mode"] == "drive"
            await ack(ws, c)
            await asyncio.wait_for(s.job, 1)
            # No pointer with this request (typed): the frame centre.
            await send(ws, "input.text.append", text="a little more")
            c = (await until(ws, "computer.commands"))["cmds"][0]
            assert c["line"] == "scroll 64 48 0 120"
            await ack(ws, c)
            await asyncio.wait_for(s.job, 1)
            # A typed "click" has no pointer: nothing is clicked.
            await send(ws, "input.text.append", text="click")
            assert "pointer" in (await until(ws, "error", code="instant"))["message"]
            await asyncio.wait_for(s.job, 1)
            await send(ws, "input.text.append", text="click", pointer=dict(x=110, y=60))
            c = (await until(ws, "computer.commands"))["cmds"][0]
            assert c["line"] == "click 20 20" and c["target"] == dict(x=20, y=20, display=7)
            await ack(ws, c)
            await asyncio.wait_for(s.job, 1)
            # Outside the frame: no click, a plain-words error.
            await send(ws, "input.text.append", text="click", pointer=dict(x=10, y=10))
            assert "pointer" in (await until(ws, "error", code="instant"))["message"]
            await asyncio.wait_for(s.job, 1)
            # A client refusal ends the instant task with its reason.
            await send(ws, "input.text.append", text="open Nonexistent App")
            c = (await until(ws, "computer.commands"))["cmds"][0]
            assert c["line"] == 'open "Nonexistent"'
            await ack(ws, c, ok=False, error="open_not_found")
            assert "no app or folder" in (await until(ws, "error", code="instant"))["message"]

    asyncio.run(run())


def test_spoken_click_lands_at_the_pointer_from_push_to_talk(monkeypatch):
    """Voice: synthesized PCM and a fake recognizer, never the microphone."""
    NoNetwork(monkeypatch)

    async def run():
        async with client("dry-run", stt="fake:click") as (ws, s):
            await ws.send(HEADER.pack(2, 0, 1) + b"\x00\x10\x00\xf0" * 1200)  # a square wave, not silence
            await send(ws, "input.audio.end", pointer=dict(x=132, y=74))
            c = (await until(ws, "computer.commands"))["cmds"][0]
            assert c["line"] == "click 64 48" and c["mode"] == "dry-run"
            await ack(ws, c)
            await until(ws, "task.updated", title="click", state="done")

    asyncio.run(run())


def test_unmatched_text_still_goes_to_the_model(monkeypatch):
    built = []

    class Planner:
        name = "fake:test"
        timing = None

        async def stream(self, *a, **kw):
            yield 'done "ok"\n'

    def provider(*args, **kwargs):
        built.append(args[0])
        return Planner()

    monkeypatch.setattr("freefall.server.session.get_provider", provider)
    monkeypatch.setenv(
        "OPENAI_API_KEY", "test-key"
    )  # stand-in planner: no real key, but a task's start checks that one is set (missing_key)

    async def run():
        async with client("dry-run", decider="fake") as (ws, s):
            await send(ws, "input.text.append", text="find the cheapest flight")
            await until(ws, "computer.label.updated", label="Thinking")
            await ack(ws, (await until(ws, "computer.commands"))["cmds"][0])  # the model's done line
            await asyncio.wait_for(s.job, 3)
            # "again" with no scroll in the last 15 s is not instant either.
            await send(ws, "input.text.append", text="again")
            await until(ws, "computer.label.updated", label="Thinking")
            await ack(ws, (await until(ws, "computer.commands"))["cmds"][0])
            await asyncio.wait_for(s.job, 3)

    asyncio.run(run())
    assert built == ["openai:gpt-6-luna", "openai:gpt-6-luna"]


# ------------------------------------------- browser search, chrome & tenglish
@pytest.mark.parametrize(
    "text, expected_lines",
    [
        ("open Chrome", ['open "Google Chrome"']),
        ("open Google Chrome", ['open "Google Chrome"']),
        ("open YouTube", ['open "https://www.youtube.com"']),
        ("open the YouTube app", ['open "YouTube"']),
        ("open Chrome and open YouTube", ['open "Google Chrome"', 'open "https://www.youtube.com"']),
        (
            "open Chrome and search YouTube and open it",
            ['open "Google Chrome"', 'open "https://www.youtube.com"'],
        ),
        (
            "open Chrome and search YouTube",
            ['open "Google Chrome"', 'open "https://www.google.com/search?q=YouTube"'],
        ),
        (
            "open Chrome and search Java on YouTube",
            ['open "Google Chrome"', 'open "https://www.youtube.com/results?search_query=Java"'],
        ),
        (
            "open Chrome and open YouTube and search what is Java",
            ['open "Google Chrome"', 'open "https://www.youtube.com/results?search_query=what+is+Java"'],
        ),
        ("search what is Java", ['open "https://www.google.com/search?q=what+is+Java"']),
        ("search for C++ programming", ['open "https://www.google.com/search?q=C%2B%2B+programming"']),
        ("search what is Java on Google", ['open "https://www.google.com/search?q=what+is+Java"']),
        ("search Java on YouTube", ['open "https://www.youtube.com/results?search_query=Java"']),
        ("search YouTube for what is Java", ['open "https://www.youtube.com/results?search_query=what+is+Java"']),
        ("open YouTube and search what is Java", ['open "https://www.youtube.com/results?search_query=what+is+Java"']),
        ("search తెలుగు పాటలు", ['open "https://www.google.com/search?q=%E0%B0%A4%E0%B1%86%E0%B0%B2%E0%B1%81%E0%B0%97%E0%B1%81+%E0%B0%AA%E0%B0%BE%E0%B0%9F%E0%B0%B2%E0%B1%81"']),
        ("chrome open chey", ['open "Google Chrome"']),
        ("youtube open chey", ['open "https://www.youtube.com"']),
        ("please chrome open cheyandi.", ['open "Google Chrome"']),
    ],
)
def test_browser_search_and_compound_workflows_macos(monkeypatch, text, expected_lines):
    as_brain_host(monkeypatch, "macos")
    m = instant.match(text, platform="macos")
    assert m is not None and m.kind == "open"
    lines = instant.plan(m, 1280, 800)
    assert lines == expected_lines
    gate = SafetyGate(platform="macos")
    for line in lines:
        cmd = parse_line(line, width=1280, height=800)
        assert isinstance(cmd, Command) and gate.needs_risk_check(cmd)


@pytest.mark.parametrize(
    "text",
    [
        "open my project and find the error",
        "open Chrome and click Settings",
        "open Chrome and close it",
        "open Safari and search for kites",
        "open settings and turn on dark mode",
        "open example.com and find the docs",
        "open YouTube and click sign in",
        "search",
        "search for",
        "search this page for pricing",
        "search in this document",
        "search my files for report",
        "search Python on YouTube and open the first video",
        "search for the bug and click apply",
        "search javascript:alert(1)",
        "search Java; rm -rf /",
        "search `whoami`",
        "search $(id)",
        "open Chrome && rm -rf /",
        "chrome open chesi youtube lo java video play chey",
        "search " + "a" * 220,
    ],
)
def test_open_ended_ambiguous_and_injection_queries_do_not_route_to_search(text):
    assert instant.match(text, platform="macos") is None, text


def test_unknown_single_app_open_stays_literal_for_client_check():
    assert instant.match("open Term", platform="macos") == instant.Intent("open", text="Term")


def test_search_this_page_stays_shortcut_in_browser_and_none_outside():
    assert instant.match("search on this page", platform="macos", app="Google Chrome") == instant.Intent(
        "press", keys=("cmd", "f")
    )
    assert instant.match("search on this page", platform="macos", app="Xcode") is None


def test_follow_up_search_routes_to_youtube_only_after_preceding_youtube():
    yt_hist = [('open Chrome and search YouTube and open it', 'open "Google Chrome" (ok); open "https://www.youtube.com" (ok)', True)]
    assert instant.plan(instant.match("search what is Java", platform="macos", history=yt_hist), 640, 400) == [
        'open "https://www.youtube.com/results?search_query=what+is+Java"'
    ]
    # Unrelated intervening task switches follow-up search back to Google.
    other_hist = yt_hist + [('open GitHub', 'open "https://github.com" (ok)', True)]
    assert instant.plan(instant.match("search what is Java", platform="macos", history=other_hist), 640, 400) == [
        'open "https://www.google.com/search?q=what+is+Java"'
    ]
    # Failed / interrupted previous YouTube open does NOT route follow-up to YouTube.
    failed_hist = [('open YouTube', 'not finished (stopped)', True)]
    assert instant.plan(instant.match("search what is Java", platform="macos", history=failed_hist), 640, 400) == [
        'open "https://www.google.com/search?q=what+is+Java"'
    ]


def test_compound_open_and_follow_up_wire_and_guide_refusal(monkeypatch):
    as_brain_host(monkeypatch, "macos")
    NoNetwork(monkeypatch)

    async def run():
        # 1. Compound execution in background mode with Memory enabled records follow-up context.
        async with client("background") as (ws, s):
            await send(ws, "memory.set", text="Stated preferences: Chrome")
            await send(ws, "input.text.append", text="open Chrome and search YouTube and open it")
            c1 = (await until(ws, "computer.commands"))["cmds"][0]
            assert c1["line"] == 'open "Google Chrome"' and c1["mode"] == "background"
            await ack(ws, c1)
            c2 = (await until(ws, "computer.commands"))["cmds"][0]
            assert c2["line"] == 'open "https://www.youtube.com"' and c2["mode"] == "background"
            await ack(ws, c2)
            await until(ws, "task.updated", state="done", title="open Chrome and search YouTube and open it")
            await until(ws, "computer.label.updated", label="Listening")
            await asyncio.wait_for(s.job, 2)

            # Follow-up search routes automatically to YouTube via session history.
            await send(ws, "input.text.append", text="search what is Java")
            c3 = (await until(ws, "computer.commands"))["cmds"][0]
            assert c3["line"] == 'open "https://www.youtube.com/results?search_query=what+is+Java"'
            await ack(ws, c3)
            await asyncio.wait_for(s.job, 2)

            # Clearing memory clears follow-up history, falling back to Google search.
            await send(ws, "memory.set", text="")
            await send(ws, "input.text.append", text="search what is Java")
            c4 = (await until(ws, "computer.commands"))["cmds"][0]
            assert c4["line"] == 'open "https://www.google.com/search?q=what+is+Java"'
            await ack(ws, c4)
            await asyncio.wait_for(s.job, 2)

        # 2. Guide mode refuses instant open workflows before any client command is dispatched.
        async with client("guide", modes=["dry-run", "background", "drive", "guide"]) as (ws, s):
            await send(ws, "input.text.append", text="open Chrome and search YouTube and open it")
            err = await until(ws, "error", code="instant")
            assert "Guide mode never acts" in err["message"]
            await asyncio.wait_for(s.job, 2)
            assert not s.acted

    asyncio.run(asyncio.wait_for(run(), 8))


def test_raw_and_run_instant_stop_cleanly_before_and_during_dispatch(monkeypatch):
    from freefall.decide.fake import FakeDecider
    from freefall.server.session import Session

    as_brain_host(monkeypatch, "macos")
    NoNetwork(monkeypatch)

    # 1. Pre-stopped killswitch before raw() runs step 1: no IndexError, nothing runs or remembers (ok).
    async def run_pre_stopped():
        async with client("background") as (ws, s):
            await send(ws, "memory.set", text="x")
            real_brain = Session.brain

            def stopped_brain(self, *args, **kwargs):
                b = real_brain(self, *args, **kwargs)
                b.killswitch.trigger("pre-stopped")
                return b

            monkeypatch.setattr(Session, "brain", stopped_brain)
            await send(ws, "input.text.append", text="open Chrome and search YouTube and open it")
            err = await until(ws, "error", code="instant")
            assert "stopped" in err["message"]
            await asyncio.wait_for(s.job, 2)
            assert not s.acted
            assert s.history and s.history[-1][1] == "not finished (stopped)"
            monkeypatch.setattr(Session, "brain", real_brain)
            # Follow-up must NOT route to YouTube after a stopped task.
            assert instant.plan(instant.match("search what is Java", platform="macos", history=s.history), 640, 400) == [
                'open "https://www.google.com/search?q=what+is+Java"'
            ]

    # 2. Mid-confirm killswitch during step 1 confirmation breaks before step 2 for both 1- and 2-line batches.
    async def run_mid_confirm_stop():
        async with client("background") as (ws, s):
            await send(ws, "memory.set", text="x")
            real_brain = Session.brain
            for phrase in ("open Chrome and search YouTube and open it", "open Chrome"):
                dispatched = []

                def hooked_brain(self, *args, dispatched=dispatched, **kwargs):
                    b = real_brain(self, *args, **kwargs)
                    b.gate.decider = FakeDecider({"risk": 4})

                    async def stop_during_confirm(cmd, verdict, b=b):
                        b.killswitch.trigger("user stopped")
                        return True

                    b.gate.confirm = stop_during_confirm
                    orig_dispatch = b._dispatch

                    async def track_dispatch(cmd, timing, frame, *a, orig_dispatch=orig_dispatch, dispatched=dispatched, **kw):
                        dispatched.append(cmd.raw)
                        return await orig_dispatch(cmd, timing, frame, *a, **kw)

                    b._dispatch = track_dispatch
                    return b

                monkeypatch.setattr(Session, "brain", hooked_brain)
                await send(ws, "input.text.append", text=phrase)
                err = await until(ws, "error", code="instant")
                assert "stopped" in err["message"]
                await asyncio.wait_for(s.job, 2)
                assert dispatched == ['open "Google Chrome"']
                assert not s.acted
                assert s.history[-1][1].startswith("not finished (stopped)")
                assert "(ok)" not in s.history[-1][1]

    asyncio.run(asyncio.wait_for(run_pre_stopped(), 5))
    asyncio.run(asyncio.wait_for(run_mid_confirm_stop(), 5))


def test_raw_confirm_declined_and_missing_timing_guard(monkeypatch):
    from freefall.decide.fake import FakeDecider
    from freefall.server.session import NoModel

    as_brain_host(monkeypatch, "macos")
    NoNetwork(monkeypatch)
    monkeypatch.setattr("freefall.server.session.get_decider", lambda *_: FakeDecider({"risk": 4}))

    # 3. Declining confirmation on step 1 prevents step 2 from dispatching over WebSocket.
    async def run_declined():
        async with client("background") as (ws, s):
            await send(ws, "memory.set", text="x")
            await send(ws, "input.text.append", text="open Chrome and search YouTube and open it")
            req = await until(ws, "confirm.request")
            assert "Google Chrome" in req["summary"]
            await send(ws, "confirm.reply", confirm_id=req["confirm_id"], approved=False)
            err = await until(ws, "error", code="instant")
            assert "blocked by the safety gate" in err["message"]
            await asyncio.wait_for(s.job, 2)
            assert not s.acted
            assert s.history[-1][1].startswith("not finished (stopped)")
            assert "(ok)" not in s.history[-1][1]

    # 4. Guard when len(self.timings) == before on step 2: breaks instead of reading step 1's timing.
    async def run_no_new_timing_guard():
        async with client("background") as (ws, s):
            b = s.brain(decider="fake", model=NoModel())
            b.gate.decider = FakeDecider({"risk": 0})
            dispatched = []
            orig_dispatch = b._dispatch

            async def step2_drops_without_timing(cmd, timing, frame, *a, **kw):
                dispatched.append(cmd.raw)
                if len(dispatched) == 2:
                    return
                await orig_dispatch(cmd, timing, frame, *a, **kw)

            async def fake_exec(cmd, frame):
                from freefall.act.executor import ExecResult

                return ExecResult(cmd)

            b._dispatch = step2_drops_without_timing
            b.executor.execute = fake_exec
            await b.raw(['open "Google Chrome"', 'open "https://www.youtube.com"', 'open "https://www.google.com"'], stop_on_error=True)
            assert dispatched == ['open "Google Chrome"', 'open "https://www.youtube.com"']
            assert len(b.timings) == 1

    asyncio.run(asyncio.wait_for(run_declined(), 5))
    asyncio.run(asyncio.wait_for(run_no_new_timing_guard(), 5))


def test_previous_opened_youtube_ignores_stopped_or_failed_outcomes():
    assert not instant._previous_opened_youtube(
        [("open Chrome and search YouTube and open it", 'not finished (open "Google Chrome" (ok); open "https://www.youtube.com" (stopped))', True)]
    )
    assert not instant._previous_opened_youtube([("open YouTube", "not finished (open failed)", True)])
    assert not instant._previous_opened_youtube([("open YouTube", 'error: "open_failed"', True)])
    assert not instant._previous_opened_youtube([("open YouTube", "open failed", True)])
    assert instant._previous_opened_youtube(
        [("open Chrome and search YouTube and open it", 'open "Google Chrome" (ok); open "https://www.youtube.com" (ok)', True)]
    )


def test_empty_memory_keeps_in_session_followups_only_when_memory_capability_enabled(monkeypatch):
    as_brain_host(monkeypatch, "macos")

    async def run_text(ws, text, expected_lines):
        await send(ws, "input.text.append", text=text)
        for expected in expected_lines:
            cmd = (await until(ws, "computer.commands"))["cmds"][0]
            assert cmd["line"] == expected
            await ack(ws, cmd)
        await until(ws, "task.updated", state="done", title=text)

    @asynccontextmanager
    async def open_session(hub, sock_path, caps):
        before = set(hub.sessions)
        async with ws_connection(hub.websocket, sock_path) as ws:
            await send(
                ws,
                "session.create",
                mode="background",
                modes=["dry-run", "background", "drive"],
                drive_consent=True,
                capabilities=caps,
                displays=[dict(id=7, width_pt=64, height_pt=48, scale=2, origin=[100, 50])],
            )
            await until(ws, "session.created")
            await until(ws, "computer.label.updated", label="Listening")
            await ws.send(frame())
            await send(ws, "media.frame.meta", seq=17, display=7)
            yield ws, next(iter(hub.sessions - before))

    async def run():
        # Part A: Memory enabled in app ("memory" capability) with empty memory.json ("")
        hub = Hub(Config(provider="fake:demo"))
        with socket_dir() as d:
            async with open_session(hub, f"{d}/mem-on.sock", ["ax.query", "ax.elements", "memory"]) as (ws, s):
                assert s.memory == "" and s.history_enabled is True

                await run_text(
                    ws,
                    "open Chrome and search YouTube and open it",
                    ['open "Google Chrome"', 'open "https://www.youtube.com"'],
                )
                assert len(s.history) == 1 and "youtube.com" in s.history[-1][1].lower()

                await run_text(
                    ws,
                    "search what is Java",
                    ['open "https://www.youtube.com/results?search_query=what+is+Java"'],
                )

                # Opening Gmail resets YouTube follow-up context back to Google Search
                await run_text(ws, "open Gmail", ['open "https://mail.google.com"'])
                await run_text(ws, "search what is Java", ['open "https://www.google.com/search?q=what+is+Java"'])

                # Turning Memory OFF / clearing it clears history and disables remembering
                await send(ws, "memory.set", text="")
                await asyncio.sleep(0.02)
                assert s.history_enabled is False and s.history == []

                await run_text(
                    ws,
                    "open Chrome and search YouTube and open it",
                    ['open "Google Chrome"', 'open "https://www.youtube.com"'],
                )
                assert s.history == []

            # Part B: Memory disabled (no "memory" capability, empty memory.json)
            async with open_session(hub, f"{d}/mem-off.sock", ["ax.query", "ax.elements"]) as (ws2, s2):
                assert s2.history_enabled is False

                await run_text(
                    ws2,
                    "open Chrome and search YouTube and open it",
                    ['open "Google Chrome"', 'open "https://www.youtube.com"'],
                )
                assert s2.history == []

                await run_text(ws2, "search what is Java", ['open "https://www.google.com/search?q=what+is+Java"'])
                assert s2.history == []

    asyncio.run(run())
