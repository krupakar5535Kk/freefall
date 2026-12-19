import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore
@testable import FreefallApp

/// After a lost connection the companion recovers by itself: it says so in a
/// few words (40 characters at most), the card has the whole reason, it
/// retries on its own and says when it is back or when it gave up. No socket
/// opens here: sessions are never started and the brain never runs.
@MainActor
struct CompanionRecoveryTests {
    /// An app whose brain "fails to start" on every retry, with retries run
    /// at once instead of after their delay.
    func app() -> (AppState, () -> Int, () -> [Double]) {
        let state = onboardingState()
        state.autoStartBrain = true
        state.brainURL = "ws://127.0.0.1:8765/v1/session"
        var starts = 0
        var delays: [Double] = []
        state.ensureBrain = { _, done in
            starts += 1
            done(.failed("The brain could not start."))
        }
        state.scheduleReconnect = { delay, work in
            delays.append(delay)
            work.perform()
        }
        return (state, { starts }, { delays })
    }

    /// A session that is wired like a real one but never started.
    func session(_ state: AppState) -> ClientSession {
        let s = ClientSession(config: SessionConfig())
        state.session = s
        state.wire(s)
        return s
    }

    @Test func aLostConnectionRetriesByItselfThenSaysItGaveUp() {
        let (state, starts, delays) = app()
        let s = session(state)
        state.status = .connected
        state.overlay.model.set(state: .working, text: "Working")

        s.events.disconnected("The network connection was lost.")

        // Every try ran on its own, backing off, and then it stopped.
        #expect(starts() == 5)
        #expect(delays() == [0.5, 1, 2, 4, 8])
        #expect(state.reconnectAttempt == 0)
        // The companion says it plainly and within its limit; the card has the reason.
        #expect(state.overlay.model.state == .error)
        #expect(state.overlay.model.labelText == "Can't reach the brain")
        #expect(state.answerIsProblem)
        #expect(state.answer?.contains("after 5 tries") == true)
        #expect(state.answer?.contains("The brain could not start.") == true)
    }

    @Test func comingBackSaysSo() {
        let (state, _, _) = app()
        state.ensureBrain = { _, _ in }  // the retry is still connecting
        let s = session(state)
        state.status = .connected
        s.events.disconnected("The network connection was lost.")
        #expect(state.reconnectAttempt == 1)
        #expect(state.overlay.model.labelText == "Lost the brain. Reconnecting")
        #expect(state.answer?.contains("The network connection was lost.") == true)

        let back = session(state)  // the retry's session opens
        back.events.connected(SessionCreated(session: "s2"))
        #expect(state.status == .connected && state.reconnectAttempt == 0)
        #expect(state.overlay.model.state == .done && state.overlay.model.labelText == "Back online")
        #expect(state.answerIsProblem && state.answer?.contains("connected to the brain again") == true)
    }

    @Test func aSessionRefusedBeforeItOpenedDoesNotLoop() {
        let (state, starts, _) = app()
        let s = session(state)
        state.status = .connecting  // never connected
        s.events.disconnected("Drive requires Input Monitoring")
        #expect(starts() == 0 && state.reconnectAttempt == 0)
        #expect(state.status == .unreachable("Drive requires Input Monitoring"))
    }

    @Test func aSessionClosedOnPurposeDoesNotRecover() {
        let (state, starts, _) = app()
        let old = session(state)
        state.status = .connected
        _ = session(state)  // replaced (a reconnect for a mode change)
        old.events.disconnected("closed (1000)")
        #expect(starts() == 0 && state.reconnectAttempt == 0 && state.status == .connected)
    }

    @Test func aLongErrorFitsTheCompanionAndTheCardHasItAll() throws {
        let (state, _, _) = app()
        let s = session(state)
        state.showAnswer("The invoice total is 120 EUR.")
        #expect(!state.answerIsProblem)
        let message = "Task failed: ProviderError: HTTP 429 from api.example.com: rate limit reached for requests per minute"
        s.handle(try Envelope(type: EventType.error, ts: 0, data: JSONValue.from(ErrorEvent(code: "task", message: message))))
        #expect(state.answer == message && state.answerIsProblem)
        // A short error is all on the companion: the answer stays.
        state.showAnswer("The invoice total is 120 EUR.")
        s.handle(try Envelope(type: EventType.error, ts: 0, data: JSONValue.from(ErrorEvent(code: "audio_empty", message: "No audio: hold the talk keys"))))
        #expect(state.answer == "The invoice total is 120 EUR." && !state.answerIsProblem)
    }

    @Test func memoryCapabilityFollowsCompanionSettingOnConnectAndToggle() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("freefall-memory-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let suite = "ai.freefall.app.companion-memory-tests-\(UUID().uuidString)"
        let store = UserDefaults(suiteName: suite)!
        defer { store.removePersistentDomain(forName: suite) }

        let state = AppState(store: store, memory: MemoryStore(directory: tempDir))
        state.companion.memoryEnabled = true
        #expect(state.memory.context().isEmpty)

        var s = ClientSession(config: {
            var cfg = SessionConfig()
            cfg.memoryEnabled = state.companion.memoryEnabled
            return cfg
        }())
        state.session = s
        state.wire(s)
        var sent: [Envelope] = []
        s.connection.sentTap = { sent.append($0) }

        // With empty memory notes and memoryEnabled = true, connect sends "memory"
        // in session capabilities and does not wipe in-session history via memory.set "".
        #expect(s.capabilities.contains("memory"))
        s.events.connected(SessionCreated(session: "s1"))
        #expect(sent.isEmpty)

        // Turning memory off clears brain session memory and history immediately.
        state.companion.memoryEnabled = false
        #expect(sent.map(\.type) == [EventType.memorySet])
        #expect(sent.last?.data["text"]?.string == "")

        // Reconnecting with memoryEnabled = false omits "memory" capability and pushes "".
        var offCfg = SessionConfig()
        offCfg.memoryEnabled = state.companion.memoryEnabled
        s = ClientSession(config: offCfg)
        state.session = s
        state.wire(s)
        sent.removeAll()
        s.connection.sentTap = { sent.append($0) }
        #expect(!s.capabilities.contains("memory"))
        s.events.connected(SessionCreated(session: "s2"))
        #expect(sent.map(\.type) == [EventType.memorySet])
        #expect(sent.last?.data["text"]?.string == "")
    }
}
