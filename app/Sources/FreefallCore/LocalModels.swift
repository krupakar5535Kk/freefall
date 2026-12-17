import Foundation

/// Passive local Ollama model discovery, default recommendation, and clear error reporting.
/// Never starts Ollama or modifies persistent preferences.
public enum LocalModels {
    public struct Model: Codable, Equatable, Sendable {
        public let name: String
        public let supportsVision: Bool?

        public init(name: String, supportsVision: Bool? = nil) {
            self.name = name
            self.supportsVision = supportsVision
        }
    }

    public struct Discovery: Equatable, Sendable {
        public let reachable: Bool
        public let models: [Model]

        public init(reachable: Bool, models: [Model] = []) {
            self.reachable = reachable
            self.models = models
        }
    }

    public static let defaultBaseURL = "http://localhost:11434/v1"

    public static func tagsURL(fromOllamaBaseURL baseURL: String?) -> URL? {
        let raw = (baseURL ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let effective = raw.isEmpty ? defaultBaseURL : raw
        guard var comp = URLComponents(string: effective) else { return nil }
        var path = comp.path
        while path.hasSuffix("/") { path.removeLast() }
        if path.hasSuffix("/v1") { path.removeLast(3) }
        comp.path = path + "/api/tags"
        comp.query = nil
        comp.fragment = nil
        return comp.url
    }

    public static func v1ModelsURL(fromOllamaBaseURL baseURL: String?) -> URL? {
        let raw = (baseURL ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let effective = raw.isEmpty ? defaultBaseURL : raw
        guard var comp = URLComponents(string: effective) else { return nil }
        var path = comp.path
        while path.hasSuffix("/") { path.removeLast() }
        comp.path = (path.isEmpty ? "/v1" : path) + "/models"
        comp.query = nil
        comp.fragment = nil
        return comp.url
    }

    private struct TagsResponse: Decodable {
        struct Entry: Decodable {
            let name: String
            let capabilities: [String]?
        }
        let models: [Entry]?
    }

    private struct V1ModelsResponse: Decodable {
        struct Entry: Decodable {
            let id: String
        }
        let data: [Entry]?
    }

    public static func parseTags(_ data: Data) -> [Model]? {
        guard let decoded = try? JSONDecoder().decode(TagsResponse.self, from: data),
              let entries = decoded.models else { return nil }
        return entries.map { e in
            let vision: Bool? = e.capabilities.map { $0.contains(where: { $0.caseInsensitiveCompare("vision") == .orderedSame }) }
            return Model(name: e.name, supportsVision: vision)
        }
    }

    public static func parseV1Models(_ data: Data) -> [Model]? {
        guard let decoded = try? JSONDecoder().decode(V1ModelsResponse.self, from: data),
              let entries = decoded.data else { return nil }
        return entries.map { Model(name: $0.id, supportsVision: nil) }
    }

    /// True if `name` appears to be a vision-capable model tag when capabilities metadata is unavailable.
    public static func likelyVisionModel(_ name: String) -> Bool {
        let lower = name.lowercased()
        return ["qwen3.5", "qwen35", "qwen3-vl", "qwen2.5vl", "qwen2.5-vl", "llava", "minicpm-v", "moondream", "vision"]
            .contains { lower.contains($0) }
    }

    /// Pick the best installed local model for screen guidance: `qwen3.5:4b` first,
    /// then any confirmed vision model, then a known vision-capable name, else first available.
    public static func preferredModel(in models: [Model]) -> String? {
        if let q35 = models.first(where: { $0.name.caseInsensitiveCompare("qwen3.5:4b") == .orderedSame }) {
            return q35.name
        }
        if let q35Prefix = models.first(where: { $0.supportsVision == true && $0.name.lowercased().hasPrefix("qwen3.5") }) {
            return q35Prefix.name
        }
        if let vis = models.first(where: { $0.supportsVision == true }) {
            return vis.name
        }
        if let likely = models.first(where: { $0.supportsVision != false && likelyVisionModel($0.name) }) {
            return likely.name
        }
        return models.first?.name
    }

    public static func match(model name: String, in models: [Model]) -> Model? {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        if let exact = models.first(where: { $0.name.caseInsensitiveCompare(trimmed) == .orderedSame }) {
            return exact
        }
        if !trimmed.contains(":") {
            return models.first(where: { $0.name.caseInsensitiveCompare("\(trimmed):latest") == .orderedSame })
        }
        return nil
    }

    /// Clear plain-English explanation when the Local model cannot run as configured.
    public static func availabilityError(selectedModel: String, discovery: Discovery) -> String? {
        guard discovery.reachable else {
            return "Ollama is not running on this Mac. Start it (ollama serve), or switch to Demo."
        }
        guard !discovery.models.isEmpty else {
            return "No models are installed in Ollama. Pull qwen3.5:4b (ollama pull qwen3.5:4b), or switch to Demo."
        }
        let trimmed = selectedModel.trimmingCharacters(in: .whitespacesAndNewlines)
        let target = trimmed.isEmpty ? BrainLaunch.provider(named: "Local").defaultModel : trimmed
        guard let matched = match(model: target, in: discovery.models) else {
            let names = discovery.models.map(\.name).prefix(4).joined(separator: ", ")
            return "Model '\(target)' is not installed in Ollama (available: \(names)). Pick an installed model or switch to Demo."
        }
        if matched.supportsVision == false {
            return "Model '\(matched.name)' is text-only and cannot read screenshots. Pick qwen3.5:4b or switch to Demo."
        }
        return nil
    }

    public typealias Fetcher = @Sendable (URL) async -> (Int, Data)?

    public static func discover(baseURL: String?, fetch: Fetcher? = nil) async -> Discovery {
        let perform: Fetcher = fetch ?? { url in
            var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 0.8)
            req.httpMethod = "GET"
            let cfg = URLSessionConfiguration.ephemeral
            cfg.timeoutIntervalForRequest = 0.8
            cfg.timeoutIntervalForResource = 1.0
            let session = URLSession(configuration: cfg)
            defer { session.finishTasksAndInvalidate() }
            guard let (data, resp) = try? await session.data(for: req),
                  let http = resp as? HTTPURLResponse else { return nil }
            return (http.statusCode, data)
        }
        if let url = tagsURL(fromOllamaBaseURL: baseURL), let (status, data) = await perform(url) {
            if status == 200, let models = parseTags(data) {
                return Discovery(reachable: true, models: models)
            }
        }
        if let url = v1ModelsURL(fromOllamaBaseURL: baseURL), let (status, data) = await perform(url),
           status == 200, let models = parseV1Models(data) {
            return Discovery(reachable: true, models: models)
        }
        return Discovery(reachable: false, models: [])
    }
}
