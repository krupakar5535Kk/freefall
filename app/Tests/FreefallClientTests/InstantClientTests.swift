import CoreGraphics
import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

/// Instant commands and pointer tolerance on the client. Offline: nothing is
/// opened, posted or captured (`performOpen` is replaced).
@Suite struct InstantClientTests {
    final class Opens { var calls: [(OpenTarget, Bool)] = [] }

    func executor(_ mode: InputMode, target: String? = nil, opens: Opens) -> Executor {
        let e = Executor(mode: mode, targetApp: target)
        e.resolveOpen = { name in
            switch name.lowercased() {
            case "safari": return .app(path: "/Applications/Safari.app")
            case "fixtureapp": return .app(path: "/tmp/FixtureApp.app")
            case "downloads": return .folder(path: "/Homes/me/Downloads")
            default: return nil
            }
        }
        e.performOpen = { t, activate in
            opens.calls.append((t, activate))
            return nil
        }
        return e
    }

    @Test func webAndDraftUseOnlyTheWorkspace() throws {
        let opens = Opens()
        for (address, kind) in [("https://example.com", "url"), ("http://example.com/a", "url"),
                                ("mailto:a@example.com?subject=Hi%20there", "draft")] {
            let url = try #require(URL(string: address))
            let count = opens.calls.count
            let dry = executor(.dryRun, opens: opens).execute(.open(target: address), mapping: nil)
            #expect(dry.ok && dry.observed["open"] == kind && opens.calls.count == count)
            let guide = executor(.guide, opens: opens).execute(.open(target: address), mapping: nil)
            #expect(!guide.ok && opens.calls.count == count)
            let drive = executor(.drive, opens: opens)
            let result = drive.execute(.open(target: address), mapping: nil)
            #expect(result.ok && opens.calls.count == count + 1 && drive.postedCount == 0)
            #expect(opens.calls.last?.0 == .link(url: url, browser: nil))
            #expect(opens.calls.last?.1 == true)
        }
    }

    @Test func backgroundLinksRouteToTheHandlerWithoutActivatingIt() {
        let opens = Opens()
        let e = executor(.background, opens: opens)
        e.defaultHandler = { _ in URL(fileURLWithPath: "/Applications/Browser.app") }
        e.runningPID = { $0 == "/Applications/Browser.app" ? 4242 : nil }
        #expect(e.execute(.open(target: "https://example.com"), mapping: nil).ok)
        #expect(e.lastPID == 4242 && opens.calls.first?.1 == false)
    }

    @Test func privateLinksRequireTheBoundBrowser() throws {
        let opens = Opens()
        let e = executor(.drive, target: "Test Browser", opens: opens)
        let url = try #require(URL(string: "https://example.com"))
        let command = Command.open(target: url.absoluteString)
        #expect(e.execute(command, mapping: nil).error == "off_target_app")
        let browser = URL(fileURLWithPath: "/Applications/Test Browser.app")
        e.targetBrowser = { browser }
        #expect(e.execute(.open(target: "mailto:a@example.com"), mapping: nil).error == "off_target_app")
        #expect(opens.calls.isEmpty)
        #expect(e.execute(command, mapping: nil).ok)
        #expect(opens.calls.first?.0 == .link(url: url, browser: browser))
    }

    @Test func invalidLinksNeverReachTheWorkspace() {
        let opens = Opens()
        let e = executor(.drive, opens: opens)
        for address in ["file:///tmp/test", "custom:hello", "ftp://example.com"] {
            #expect(e.execute(.open(target: address), mapping: nil).error == "open_scheme_refused")
        }
        for address in ["https:///missing", "http://user@example.com", "mailto:a@example.com?attach=example",
                        "mailto:a@example.com?subject=x%0Aheader", "https://example.com/%00"] {
            #expect(e.execute(.open(target: address), mapping: nil).error == "open_invalid_url")
        }
        #expect(opens.calls.isEmpty)
    }

    /// Release-lead check (#134): only http, https and mailto reach the
    /// workspace. Anything that names another handler, a file or a script is
    /// refused here too, whatever the brain sent, in every acting mode.
    @Test func mustDenySchemesNeverReachTheWorkspace() {
        let opens = Opens()
        let refused = [
            "file:///Applications/Calculator.app", "FILE:///etc/passwd", "javascript:alert(1)",
            "JavaScript:alert(document.cookie)", "data:text/html,hello", "vbscript:msgbox(1)",
            "ssh://user@example.org", "smb://server/share", "afp://server/share", "vnc://example.org",
            "tel:+15555550100", "facetime:someone@example.org",
            "x-apple.systempreferences:com.apple.preference.security", "itms-apps://apps.apple.com/app/id1",
            "vscode://file/tmp/run.sh", "shortcuts://run-shortcut?name=Anything", "terminal:ls",
        ]
        for mode in [InputMode.drive, .background] {
            let e = executor(mode, opens: opens)
            for address in refused {
                #expect(e.execute(.open(target: address), mapping: nil).error == "open_scheme_refused", "\(address)")
            }
            for address in ["mailto:a@example.org?cc=b@example.org", "mailto:a@example.org,b@example.org",
                            "https://example.org/%E2%80%AEfdp.exe", "https://user:secret@example.org"] {
                #expect(e.execute(.open(target: address), mapping: nil).error == "open_invalid_url", "\(address)")
            }
        }
        #expect(opens.calls.isEmpty)
    }

    @Test func openFollowsTheMode() {
        let opens = Opens()
        // Dry-run resolves and reports, opens nothing.
        var out = executor(.dryRun, opens: opens).execute(.open(target: "Safari"), mapping: nil)
        #expect(out.ok && out.via == "dry-run" && out.observed["open"] == "app" && out.planned.isEmpty)
        #expect(opens.calls.isEmpty)
        // Background opens without bringing it forward; drive brings it forward.
        out = executor(.background, opens: opens).execute(.open(target: "Safari"), mapping: nil)
        #expect(out.ok && out.via == "workspace")
        out = executor(.drive, opens: opens).execute(.open(target: "downloads"), mapping: nil)
        #expect(out.ok && out.observed["open"] == "folder")
        #expect(opens.calls.map(\.1) == [false, true])
        // Not found, in every mode, and no event is ever posted (Guide refuses
        // before it even looks the name up).
        for mode in InputMode.allCases {
            let e = executor(mode, opens: opens)
            let miss = e.execute(.open(target: "Nonexistent"), mapping: nil)
            #expect(!miss.ok && miss.error == (mode == .guide ? Executor.guideRefusal : "open_not_found") && e.postedCount == 0)
        }
        #expect(opens.calls.count == 2)
    }

    /// Background mode stopped on step 1 with `no_target_app`: `open "Safari"`
    /// opened it without bringing it forward, and the next key had nowhere to
    /// go. The app just opened now receives keys and typing.
    @Test func afterABackgroundOpenKeysGoToThatApp() {
        let opens = Opens()
        let e = executor(.background, opens: opens)
        e.runningPID = { $0 == "/Applications/Safari.app" ? 4242 : nil }
        #expect(e.lastPID == nil)
        #expect(e.execute(.open(target: "Safari"), mapping: nil).ok)
        #expect(e.lastPID == 4242 && e.targetPID(at: nil) == 4242)
        // A folder opens in Finder and names no app to type into.
        #expect(e.execute(.open(target: "downloads"), mapping: nil).ok)
        #expect(e.lastPID == 4242)
        // An app that is not running yet (still launching) changes nothing.
        e.runningPID = { _ in nil }
        #expect(e.execute(.open(target: "Safari"), mapping: nil).ok && e.lastPID == 4242)
        // Dry-run and drive never retarget this way.
        for mode in [InputMode.dryRun, .drive] {
            let other = executor(mode, opens: opens)
            other.runningPID = { _ in 4242 }
            #expect(other.execute(.open(target: "Safari"), mapping: nil).ok && other.lastPID == nil)
        }
    }

    /// Demo parity: "take a screenshot of just the board, now paste that under
    /// the poem". `copy X Y W H` puts the picture the brain cut from the frame
    /// on the clipboard; nothing else is posted.
    @Test func copyPutsThePictureOnTheClipboardOnlyWhenActing() {
        let png = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3])
        #expect(CommandParser.parse("copy 10 20 300 200", width: 1280, height: 800)?.command == .copyRegion(x: 10, y: 20, w: 300, h: 200))
        for bad in ["copy 10 20 4 200", "copy 10 20", "copy 5000 20 300 200"] {
            #expect(CommandParser.parse(bad, width: 1280, height: 800)?.command == nil, "\(bad)")
        }
        let cmd = Command.copyRegion(x: 10, y: 20, w: 300, h: 200)
        #expect(cmd.isMutating && !cmd.isGuideSafe && !cmd.isShow && cmd.point == nil)
        for mode in InputMode.allCases {
            let e = Executor(mode: mode, targetApp: nil)
            var written: [Data] = []
            e.writeClipboard = { written.append($0); return true }
            let out = e.copyPicture(png)
            switch mode {
            case .guide:
                #expect(!out.ok && out.error == Executor.guideRefusal && written.isEmpty)
            case .dryRun:
                #expect(out.ok && out.via == "dry-run" && written.isEmpty)
            case .background, .drive:
                #expect(out.ok && out.via == "clipboard" && written == [png])
            }
            #expect(e.postedCount == 0)
            // No picture, or something that is not a PNG, never touches the clipboard.
            if mode != .guide {
                #expect(e.copyPicture(nil).error == "bad_command: copy came without a picture")
                #expect(e.copyPicture(Data("<html>".utf8)).error == "bad_command: copy came without a picture")
                #expect(e.execute(cmd, mapping: nil).ok == false)
            }
            #expect(written.count <= 1)
        }
        let failing = Executor(mode: .background, targetApp: nil)
        failing.writeClipboard = { _ in false }
        #expect(failing.copyPicture(png).error == "copy_failed")
        // The wire command carries the picture.
        let wire = try? JSONDecoder().decode(WireCommand.self, from: Data(#"{"cmd_id":"c_1","line":"copy 1 2 30 40","image":{"png":"iVBORw0KGgo=","width":30,"height":40}}"#.utf8))
        #expect(wire?.image?.png == "iVBORw0KGgo=" && wire?.image?.width == 30)
    }

    @Test func aTargetAppSessionOpensOnlyItsTarget() {
        let opens = Opens()
        let e = executor(.drive, target: "FixtureApp", opens: opens)
        #expect(e.execute(.open(target: "Safari"), mapping: nil).error == "off_target_app")
        #expect(e.execute(.open(target: "downloads"), mapping: nil).error == "off_target_app")
        #expect(e.execute(.open(target: "FixtureApp"), mapping: nil).ok)
        #expect(opens.calls.count == 1)
    }

    @Test func instantLinesParseOnTheClient() {
        // The lines src/freefall/instant.py sends.
        for line in ["scroll 64 48 0 360", "press control+tab", "press control+shift+tab", "press cmd+=", "press cmd+-",
                     "press cmd+t", "click 20 20", "click 20 20 right", "double 20 20", "type \"hi\"", "open \"Safari\""] {
            #expect(CommandParser.parse(line, width: 128, height: 96)?.command != nil, "\(line)")
        }
        // Dry-run plans the scroll as OS events without posting any.
        let e = Executor(mode: .dryRun)
        let m = Mapping(shotW: 128, shotH: 96, display: DisplayGeometry(id: 1, x: 0, y: 0, widthPt: 64, heightPt: 48, scale: 2))
        let t0 = Date()
        let out = e.execute(CommandParser.parse("scroll 64 48 0 360")!.command!, mapping: m)
        #expect(out.ok && out.planned.contains { $0.kind == .scroll && $0.dy == -9 })
        #expect(Date().timeIntervalSince(t0) < 0.05)
    }

    @Test func takeoverUsesTheToleranceInDriveAndDryRunOnly() {
        var c = SessionConfig()
        #expect(c.pointerTolerance == .standard && c.takeoverTolerance == .standard)
        c.pointerTolerance = .assistive
        for (mode, want) in [(InputMode.drive, PointerTolerance.assistive), (.dryRun, .assistive), (.background, .standard)] {
            c.mode = mode
            #expect(c.takeoverTolerance == want)
        }
        let tap = UserInputTap(clock: SessionClock())
        tap.agentBusy = { true }
        tap.tolerance = .assistive
        #expect(tap.arbiter.minTravel == 48 && tap.arbiter.moveWindow == 0.5)
        tap.tolerance = .standard
        #expect(tap.arbiter.minTravel == 0 && tap.arbiter.moveWindow == 0.25 && tap.arbiter.moveThreshold == 3)
    }

    @Test func tapReadsThePointerLocation() {
        // A synthetic CGEvent, never posted.
        let ev = CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: CGPoint(x: 120, y: 80), mouseButton: .left)!
        let o = UserInputTap.observe(.mouseMoved, ev, time: 1)
        #expect(o?.kind == .mouseMove && o?.x == 120 && o?.y == 80)
        let key = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: true)!
        #expect(UserInputTap.observe(.keyDown, key, time: 1)?.x == nil)
    }

    @Test func searchUrlsGeneratedByInstantRouteExecuteSafelyByMode() {
        let opens = Opens()
        let lines = [
            "open \"Google Chrome\"",
            "open \"https://www.youtube.com\"",
            "open \"https://www.google.com/search?q=what+is+Java\"",
            "open \"https://www.youtube.com/results?search_query=what+is+Java\"",
        ]
        for line in lines {
            #expect(CommandParser.parse(line, width: 1280, height: 800)?.command != nil, "\(line)")
        }
        let guide = executor(.guide, opens: opens)
        for line in lines {
            let cmd = CommandParser.parse(line)!.command!
            let out = guide.execute(cmd, mapping: nil)
            #expect(!out.ok && out.error == Executor.guideRefusal)
        }
        let dry = executor(.dryRun, opens: opens)
        for line in lines.dropFirst() {
            let cmd = CommandParser.parse(line)!.command!
            let out = dry.execute(cmd, mapping: nil)
            #expect(out.ok && out.via == "dry-run")
        }
        #expect(opens.calls.isEmpty)
    }

    @Test func linksRouteToLastOpenedKnownBrowserAndRetryTransientErrors() {
        let opens = Opens()
        let e = Executor(mode: .background, targetApp: nil)
        e.resolveOpen = { raw in
            let low = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            switch low {
            case "chrome", "google chrome": return .app(path: "/Applications/Google Chrome.app")
            case "firefox": return .app(path: "/Applications/Firefox.app")
            case "notes": return .app(path: "/Applications/Notes.app")
            case "safari": return .app(path: "/Applications/Safari.app")
            default: return nil
            }
        }
        var nextOpenError: String?
        e.performOpen = { target, activate in
            opens.calls.append((target, activate))
            defer { nextOpenError = nil }
            return nextOpenError
        }

        // Before any browser opens, whole-screen HTTPS links keep browser: nil (system default).
        #expect(e.execute(.open(target: "https://www.google.com"), mapping: nil).ok)
        #expect(opens.calls.last?.0 == .link(url: URL(string: "https://www.google.com")!, browser: nil))
        #expect(opens.calls.last?.1 == false)

        // Opening Chrome updates lastOpenedBrowserURL; subsequent links target Chrome.
        #expect(e.execute(.open(target: "chrome"), mapping: nil).ok)
        #expect(e.lastOpenedBrowserURL == URL(fileURLWithPath: "/Applications/Google Chrome.app"))
        #expect(e.execute(.open(target: "https://www.youtube.com/results?search_query=java"), mapping: nil).ok)
        #expect(opens.calls.last?.0 == .link(
            url: URL(string: "https://www.youtube.com/results?search_query=java")!,
            browser: URL(fileURLWithPath: "/Applications/Google Chrome.app")
        ))
        #expect(opens.calls.last?.1 == false)

        // Opening a non-browser app leaves the active browser preference untouched.
        #expect(e.execute(.open(target: "notes"), mapping: nil).ok)
        #expect(e.lastOpenedBrowserURL == URL(fileURLWithPath: "/Applications/Google Chrome.app"))
        #expect(e.execute(.open(target: "https://mail.google.com"), mapping: nil).ok)
        #expect(opens.calls.last?.0 == .link(
            url: URL(string: "https://mail.google.com")!,
            browser: URL(fileURLWithPath: "/Applications/Google Chrome.app")
        ))

        // mailto: never routes to a web browser even after opening Chrome.
        #expect(e.execute(.open(target: "mailto:help@example.com"), mapping: nil).ok)
        #expect(opens.calls.last?.0 == .link(url: URL(string: "mailto:help@example.com")!, browser: nil))

        // Failed browser launch does not overwrite the remembered browser; succeeding on another switches.
        nextOpenError = "open_failed"
        #expect(!e.execute(.open(target: "safari"), mapping: nil).ok)
        #expect(e.lastOpenedBrowserURL == URL(fileURLWithPath: "/Applications/Google Chrome.app"))
        #expect(e.execute(.open(target: "firefox"), mapping: nil).ok)
        #expect(e.lastOpenedBrowserURL == URL(fileURLWithPath: "/Applications/Firefox.app"))
        #expect(e.execute(.open(target: "https://example.org"), mapping: nil).ok)
        #expect(opens.calls.last?.0 == .link(
            url: URL(string: "https://example.org")!,
            browser: URL(fileURLWithPath: "/Applications/Firefox.app")
        ))

        // Guide refuses and dry-run never updates lastOpenedBrowserURL.
        let guide = Executor(mode: .guide, targetApp: nil)
        guide.resolveOpen = e.resolveOpen
        guide.performOpen = e.performOpen
        #expect(!guide.execute(.open(target: "chrome"), mapping: nil).ok)
        #expect(guide.lastOpenedBrowserURL == nil)

        let dry = Executor(mode: .dryRun, targetApp: nil)
        dry.resolveOpen = e.resolveOpen
        dry.performOpen = e.performOpen
        #expect(dry.execute(.open(target: "chrome"), mapping: nil).ok)
        #expect(dry.lastOpenedBrowserURL == nil)

        // Transient -50 link error retries once and succeeds; non-transient/timeout/repeated errors do not hang.
        var attempts = 0
        var slept: [TimeInterval] = []
        let okAfterRetry = Executor.performLinkOpenWithRetry(retryDelay: 0.4, sleep: { slept.append($0) }) {
            attempts += 1
            if attempts == 1 {
                return (timedOut: false, error: NSError(domain: NSOSStatusErrorDomain, code: -50))
            }
            return (timedOut: false, error: nil)
        }
        #expect(okAfterRetry == nil && attempts == 2 && slept == [0.4])

        attempts = 0
        slept = []
        let nonTransient = Executor.performLinkOpenWithRetry(retryDelay: 0.4, sleep: { slept.append($0) }) {
            attempts += 1
            return (timedOut: false, error: NSError(domain: NSPOSIXErrorDomain, code: 2))
        }
        #expect(nonTransient == "open_failed" && attempts == 1 && slept.isEmpty)

        attempts = 0
        slept = []
        let timedOut = Executor.performLinkOpenWithRetry(retryDelay: 0.4, sleep: { slept.append($0) }) {
            attempts += 1
            return (timedOut: true, error: nil)
        }
        #expect(timedOut == "open_timeout" && attempts == 1 && slept.isEmpty)

        attempts = 0
        slept = []
        let failsTwice = Executor.performLinkOpenWithRetry(retryDelay: 0.4, sleep: { slept.append($0) }) {
            attempts += 1
            return (timedOut: false, error: NSError(domain: NSOSStatusErrorDomain, code: -50))
        }
        #expect(failsTwice == "open_failed" && attempts == 2 && slept == [0.4])
    }
}
