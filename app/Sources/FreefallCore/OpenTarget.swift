import Foundation

/// An app, plain folder, web link or mail draft.
///
/// Pure: the file system is injected, so tests need no real apps. Paths
/// resolve only to existing plain folders (never a file, a package or a
/// program); names resolve to a well-known home folder ("downloads",
/// "desktop") or to `<name>.app` in the usual application folders,
/// case-insensitively. The client opens folders in Finder and apps with
/// NSWorkspace; nothing here launches anything.
public enum OpenTarget: Equatable, Sendable {
    case folder(path: String)
    case app(path: String)
    case link(url: URL, browser: URL?)

    public enum LinkError: String, Error {
        case scheme = "open_scheme_refused"
        case invalid = "open_invalid_url"
    }

    /// A refused scheme never falls through to an application lookup.
    public static func linkURL(_ name: String) throws -> URL? {
        let text = name.trimmingCharacters(in: .whitespaces)
        guard text.range(of: #"^[a-zA-Z][a-zA-Z0-9+.-]*:"#, options: .regularExpression) != nil else { return nil }
        let scheme = text.prefix { $0 != ":" }.lowercased()
        guard ["http", "https", "mailto"].contains(scheme) else { throw LinkError.scheme }
        guard text.count <= 200, !text.contains("\\"),
              let decoded = text.removingPercentEncoding,
              decoded.rangeOfCharacter(from: .controlCharacters) == nil,
              let url = URL(string: text, encodingInvalidCharacters: false),
              let parts = URLComponents(url: url, resolvingAgainstBaseURL: false),
              parts.user == nil, parts.password == nil else { throw LinkError.invalid }
        if scheme == "mailto" {
            guard parts.host == nil, parts.fragment == nil,
                  parts.percentEncodedPath.range(of: #"^[^@/:,;?&%]+@[\w.-]+$"#, options: .regularExpression) != nil,
                  (parts.queryItems ?? []).allSatisfy({ ["subject", "body"].contains($0.name.lowercased()) && $0.value != nil })
            else { throw LinkError.invalid }
        } else {
            guard let host = parts.percentEncodedHost, !host.isEmpty, !host.contains("%"),
                  parts.port.map({ (1...65535).contains($0) }) ?? true else { throw LinkError.invalid }
        }
        return url
    }

    /// Spoken folder names -> path under the home folder ("" = home itself),
    /// or an absolute path.
    public static let folders: [String: String] = [
        "home": "", "home folder": "", "desktop": "Desktop", "documents": "Documents", "downloads": "Downloads",
        "pictures": "Pictures", "music": "Music", "movies": "Movies", "public": "Public",
        "applications": "/Applications",
    ]

    public static func appDirectories(home: String) -> [String] {
        ["/Applications", "/Applications/Utilities", "/System/Applications", "/System/Applications/Utilities",
         home + "/Applications"]
    }

    /// Curated short names for common macOS apps -> canonical bundle/app names.
    /// Applied only when exact lookups miss and a single unambiguous target resolves.
    public static let appAliases: [String: [String]] = [
        "chrome": ["Google Chrome"],
        "chrome canary": ["Google Chrome Canary"],
        "vs code": ["Visual Studio Code"],
        "vscode": ["Visual Studio Code"],
        "code": ["Visual Studio Code"],
        "edge": ["Microsoft Edge"],
        "brave": ["Brave Browser"],
        "firefox": ["Firefox"],
        "word": ["Microsoft Word"],
        "excel": ["Microsoft Excel"],
        "powerpoint": ["Microsoft PowerPoint"],
        "outlook": ["Microsoft Outlook"],
        "teams": ["Microsoft Teams"],
        "iterm": ["iTerm"],
        "iterm2": ["iTerm"],
        "sublime": ["Sublime Text"],
        "settings": ["System Settings", "System Preferences"],
        "system preferences": ["System Preferences", "System Settings"],
    ]

    public static func aliasCandidates(for name: String) -> [String] {
        var key = name.trimmingCharacters(in: .whitespaces).lowercased()
        guard !key.isEmpty, !key.contains("/"), !key.hasPrefix("~") else { return [] }
        if key.hasSuffix(".app") { key.removeLast(4) }
        key = key.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        return appAliases[key] ?? []
    }

    public static func resolveExact(_ name: String, home: String, isFolder: (String) -> Bool,
                                    list: (String) -> [String], directories: [String]? = nil) -> OpenTarget? {
        let n = name.trimmingCharacters(in: .whitespaces)
        guard !n.isEmpty, !n.contains("\0") else { return nil }
        if n.hasPrefix("/") || n == "~" || n.hasPrefix("~/") {
            let raw = n.hasPrefix("~") ? home + n.dropFirst() : n
            let path = (raw as NSString).standardizingPath
            return isFolder(path) ? .folder(path: path) : nil
        }
        let low = n.lowercased()
        if let sub = folders[low] {
            let path = sub.hasPrefix("/") ? sub : sub.isEmpty ? home : home + "/" + sub
            if isFolder(path) { return .folder(path: path) }
        }
        guard !n.contains("/") else { return nil }
        let want = low.hasSuffix(".app") ? low : low + ".app"
        for dir in directories ?? appDirectories(home: home) {
            if let hit = list(dir).first(where: { $0.lowercased() == want }) { return .app(path: dir + "/" + hit) }
        }
        return nil
    }

    /// - Parameters:
    ///   - isFolder: true when `path` is an existing plain folder (not a package).
    ///   - list: the entry names of a directory.
    ///   - includeAliases: fall back to an unambiguous `appAliases` match after exact lookup misses.
    public static func resolve(_ name: String, home: String, isFolder: (String) -> Bool,
                               list: (String) -> [String], includeAliases: Bool = true) -> OpenTarget? {
        if let exact = resolveExact(name, home: home, isFolder: isFolder, list: list) {
            return exact
        }
        guard includeAliases else { return nil }
        var hits: [OpenTarget] = []
        var seen = Set<String>()
        for candidate in aliasCandidates(for: name) {
            if let hit = resolveExact(candidate, home: home, isFolder: isFolder, list: list),
               case .app(let path) = hit,
               seen.insert((path as NSString).standardizingPath).inserted {
                hits.append(hit)
            }
        }
        return hits.count == 1 ? hits[0] : nil
    }

    private static let knownBrowserAppNames: Set<String> = [
        "google chrome",
        "google chrome canary",
        "chromium",
        "safari",
        "safari technology preview",
        "brave browser",
        "microsoft edge",
        "firefox",
        "firefox developer edition",
        "firefox nightly",
        "mozilla firefox",
        "arc",
        "vivaldi",
        "opera",
        "orion",
        "zen",
        "zen browser",
        "duckduckgo",
        "waterfox",
        "librewolf",
        "floorp",
        "tor browser",
        "sigmaos",
        "dia",
        "comet",
        "thorium",
    ]

    /// True when a resolved `.app` bundle path identifies a known web browser.
    public static func isKnownBrowserApp(_ appPath: String) -> Bool {
        let base = URL(fileURLWithPath: appPath).deletingPathExtension().lastPathComponent
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        guard !base.isEmpty else { return false }
        return knownBrowserAppNames.contains(base)
    }
}
