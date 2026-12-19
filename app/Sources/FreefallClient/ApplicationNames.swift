import Foundation
import FreefallCore

/// Exact names published by the application, including those for locales
/// other than the current user's. No substring or frontmost-app fallback.
enum ApplicationNames {
    /// How a name matched a bundle. `identity`: its filename, bundle
    /// identifier, or a name in its own Info.plist. `localized`: only a
    /// translated name from one of its InfoPlist.strings.
    enum Match: Equatable { case identity, localized }

    static func match(_ query: String, url: URL) -> Match? {
        func equal(_ candidate: String?) -> Bool {
            candidate?.caseInsensitiveCompare(query) == .orderedSame
        }
        if equal(url.lastPathComponent) || equal(url.deletingPathExtension().lastPathComponent) { return .identity }
        guard let bundle = Bundle(url: url) else { return nil }
        if equal(bundle.bundleIdentifier) { return .identity }
        let keys = ["CFBundleDisplayName", "CFBundleName"]
        if keys.contains(where: { equal(bundle.infoDictionary?[$0] as? String) }) { return .identity }
        for key in keys {
            for tag in bundle.localizations {
                let value: String?
                if #available(macOS 15.4, *), tag != "Base" {
                    value = bundle.localizedString(forKey: key, value: nil, table: "InfoPlist",
                                                   localizations: [Locale.Language(identifier: tag)])
                } else {
                    value = bundle.url(forResource: tag, withExtension: "lproj")
                        .flatMap { Bundle(url: $0) }?.localizedString(forKey: key, value: nil, table: "InfoPlist")
                }
                if value != key, equal(value) { return .localized }
            }
        }
        return nil
    }

    static func matches(_ query: String, url: URL) -> Bool { match(query, url: url) != nil }

    /// Fallback when the ordinary filename and running-app lookups miss.
    /// A localized name never wins over another app's identity: when any
    /// bundle matches by filename, bundle identifier or Info.plist name, only
    /// those count. Two matches at the deciding level resolve to nothing.
    static func installed(_ name: String, directories: [String] = OpenTarget.appDirectories(
        home: FileManager.default.homeDirectoryForCurrentUser.path
    )) -> OpenTarget? {
        let fm = FileManager.default
        let query = name.trimmingCharacters(in: .whitespaces)
        guard !query.isEmpty, !query.contains("/"), !query.hasPrefix("~") else { return nil }
        var identity: [URL] = [], localized: [URL] = []
        for dir in directories {
            let urls = (try? fm.contentsOfDirectory(at: URL(fileURLWithPath: dir), includingPropertiesForKeys: nil)) ?? []
            for url in urls where url.pathExtension.lowercased() == "app" {
                switch match(query, url: url) {
                case .identity?: identity.append(url)
                case .localized?: localized.append(url)
                case nil: break
                }
            }
        }
        let hits = identity.isEmpty ? localized : identity
        guard hits.count == 1, let url = hits.first else { return nil }
        return .app(path: url.path)
    }

    /// Resolve a target across exact filesystem/folder/running/bundle-metadata lookups
    /// first, falling back to an unambiguous curated alias in `OpenTarget.appAliases`
    /// only when every exact check returns nil.
    static func resolveApp(
        _ name: String,
        home: String = FileManager.default.homeDirectoryForCurrentUser.path,
        isFolder: (String) -> Bool,
        list: (String) -> [String] = { (try? FileManager.default.contentsOfDirectory(atPath: $0)) ?? [] },
        directories: [String] = OpenTarget.appDirectories(home: FileManager.default.homeDirectoryForCurrentUser.path),
        runningURL: (String) -> URL? = { Apps.find($0)?.bundleURL }
    ) -> OpenTarget? {
        func exact(_ query: String) -> OpenTarget? {
            if let target = OpenTarget.resolveExact(query, home: home, isFolder: isFolder, list: list,
                                                    directories: directories) {
                return target
            }
            let trimmed = query.trimmingCharacters(in: .whitespaces)
            guard !trimmed.hasPrefix("/"), !trimmed.hasPrefix("~") else { return nil }
            if let url = runningURL(trimmed) { return .app(path: url.path) }
            return installed(trimmed, directories: directories)
        }
        if let hit = exact(name) { return hit }
        var hits: [OpenTarget] = []
        var seen = Set<String>()
        for candidate in OpenTarget.aliasCandidates(for: name) {
            if let hit = exact(candidate),
               case .app(let path) = hit,
               seen.insert(URL(fileURLWithPath: path).standardizedFileURL.path).inserted {
                hits.append(hit)
            }
        }
        return hits.count == 1 ? hits[0] : nil
    }
}
