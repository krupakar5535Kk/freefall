import Foundation
import Testing
@testable import FreefallCore

@Suite struct LocalWhisperStatusTests {
    @Test func probeURLsAcceptOnlyLoopback127001Port8178() {
        let urls = LocalWhisperStatus.probeURLs()
        #expect(urls.map(\.absoluteString) == [
            "http://127.0.0.1:8178/v1/models",
            "http://127.0.0.1:8178/",
        ])
        for rejected in [
            "http://localhost:8178/v1",
            "http://127.0.0.1:8179/v1",
            "http://10.0.0.2:8178/v1",
            "https://127.0.0.1:8178/v1",
            "http://user:pw@127.0.0.1:8178/v1",
            "not a url",
        ] {
            #expect(LocalWhisperStatus.probeURLs(baseURL: rejected).isEmpty, "\(rejected)")
        }
    }

    private final class URLRecorder: @unchecked Sendable {
        private let lock = NSLock()
        private var urls: [URL] = []
        func append(_ url: URL) { lock.lock(); urls.append(url); lock.unlock() }
        var values: [URL] { lock.lock(); defer { lock.unlock() }; return urls }
    }

    @Test func checkDetectsRunningAndUnavailableStatesPassively() async {
        let probed = URLRecorder()
        let running = await LocalWhisperStatus.check { url in
            probed.append(url)
            return url.path == "/v1/models" ? 200 : nil
        }
        #expect(running == .running)
        #expect(probed.values.map(\.absoluteString) == ["http://127.0.0.1:8178/v1/models"])

        // whisper-server may serve HTTP 200 on "/" when /v1/models returns 404.
        let fallbackRoot = await LocalWhisperStatus.check { url in
            url.path == "/" ? 200 : 404
        }
        #expect(fallbackRoot == .running)

        #expect(LocalWhisperStatus.State.unchecked.summary == "Not checked yet")
        #expect(LocalWhisperStatus.State.checking.summary == "Checking 127.0.0.1:8178…")
        #expect(LocalWhisperStatus.State.running.summary == "Running (127.0.0.1:8178)")
        #expect(LocalWhisperStatus.State.unavailable.summary == "Unavailable (127.0.0.1:8178)")

        // Down, 404/503, or redirect never counts as running.
        #expect(await LocalWhisperStatus.check { _ in nil } == .unavailable)
        #expect(await LocalWhisperStatus.check { url in url.path == "/" ? 503 : 404 } == .unavailable)
        #expect(await LocalWhisperStatus.check { _ in 307 } == .unavailable)
        #expect(await LocalWhisperStatus.check { _ in 503 } == .unavailable)
        #expect(await LocalWhisperStatus.check(baseURL: "http://192.168.1.50:8178/v1") { _ in 200 } == .unavailable)
    }
}
