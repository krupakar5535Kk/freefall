import Foundation

/// Passive status check for a separately started local Whisper server on `127.0.0.1:8178`.
/// Never starts the server, never downloads models, never disables loopback checks,
/// and never uses proxies or redirects.
public enum LocalWhisperStatus {
    public enum State: Equatable, Sendable {
        case unchecked
        case checking
        case running
        case unavailable

        public var summary: String {
            switch self {
            case .unchecked: return "Not checked yet"
            case .checking: return "Checking 127.0.0.1:8178…"
            case .running: return "Running (127.0.0.1:8178)"
            case .unavailable: return "Unavailable (127.0.0.1:8178)"
            }
        }
    }

    public static let host = "127.0.0.1"
    public static let port = 8178
    public static let baseURL = BrainLaunch.Voice.localURL

    /// Only accepts literal `http://127.0.0.1:8178` URLs without credentials.
    public static func probeURLs(baseURL: String = Self.baseURL) -> [URL] {
        guard let comp = URLComponents(string: baseURL.trimmingCharacters(in: .whitespacesAndNewlines)),
              comp.scheme?.lowercased() == "http",
              comp.host == Self.host,
              comp.port == Self.port,
              comp.user == nil, comp.password == nil else {
            return []
        }
        var models = comp
        var path = models.path
        while path.hasSuffix("/") { path.removeLast() }
        models.path = (path.isEmpty ? "/v1" : path) + "/models"
        models.query = nil
        models.fragment = nil

        var root = comp
        root.path = "/"
        root.query = nil
        root.fragment = nil

        return [models.url, root.url].compactMap { $0 }
    }

    public typealias Fetcher = @Sendable (URL) async -> Int?

    private final class NoRedirectDelegate: NSObject, URLSessionTaskDelegate {
        func urlSession(_ session: URLSession, task: URLSessionTask,
                        willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest,
                        completionHandler: @escaping (URLRequest?) -> Void) {
            completionHandler(nil)
        }
    }

    public static func check(baseURL: String = Self.baseURL, fetch: Fetcher? = nil) async -> State {
        let urls = probeURLs(baseURL: baseURL)
        guard !urls.isEmpty else { return .unavailable }
        let perform: Fetcher = fetch ?? { url in
            var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 0.8)
            req.httpMethod = "GET"
            let cfg = URLSessionConfiguration.ephemeral
            cfg.timeoutIntervalForRequest = 0.8
            cfg.timeoutIntervalForResource = 1.0
            cfg.connectionProxyDictionary = [:]  // keep loopback probes strictly on 127.0.0.1
            let delegate = NoRedirectDelegate()
            let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
            defer { session.finishTasksAndInvalidate() }
            guard let (_, resp) = try? await session.data(for: req),
                  let http = resp as? HTTPURLResponse,
                  http.url?.host == Self.host,
                  http.url?.port == Self.port else { return nil }
            return http.statusCode
        }
        for url in urls {
            if let status = await perform(url), (200..<300).contains(status) {
                return .running
            }
        }
        return .unavailable
    }
}
