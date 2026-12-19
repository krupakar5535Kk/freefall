import Foundation
import Testing
@testable import FreefallCore

/// `open "name"`: the line instant commands send for "open Safari" and
/// "open the Downloads folder" (src/freefall/instant.py).
@Suite struct OpenCommandTests {
    @Test func parses() throws {
        #expect(CommandParser.parse("open \"Safari\"")?.command == .open(target: "Safari"))
        #expect(CommandParser.parse("open \"~/Projects\"")?.command == .open(target: "~/Projects"))
        #expect(CommandParser.parse("open \"\"")?.command == nil)
        #expect(CommandParser.parse("Open the app and click Send") == nil)  // prose
        let c = Command.open(target: "Safari")
        #expect(c.verb == "open" && c.isMutating && c.point == nil)
        var held = HeldState()
        #expect(try EventPlanner.plan(c, mapping: nil, held: &held).isEmpty)  // no input events
    }

    let home = "/Homes/me"
    let folders: Set<String> = ["/Homes/me", "/Homes/me/Downloads", "/Homes/me/Desktop", "/Homes/me/Projects", "/Applications"]
    let apps: [String: [String]] = [
        "/Applications": ["Safari.app", "Visual Studio Code.app", "Google Chrome.app", "Notes.txt"],
        "/System/Applications": ["System Settings.app", "Notes.app", "iTerm.app"],
        "/System/Applications/Utilities": ["Terminal.app"],
    ]

    func resolve(_ name: String) -> OpenTarget? {
        OpenTarget.resolve(name, home: home, isFolder: { folders.contains($0) }, list: { apps[$0] ?? [] })
    }

    @Test func resolvesFoldersAndApps() {
        #expect(resolve("downloads") == .folder(path: "/Homes/me/Downloads"))
        #expect(resolve("Desktop") == .folder(path: "/Homes/me/Desktop"))
        #expect(resolve("home") == .folder(path: "/Homes/me"))
        #expect(resolve("applications") == .folder(path: "/Applications"))
        #expect(resolve("~/Projects") == .folder(path: "/Homes/me/Projects"))
        #expect(resolve("~") == .folder(path: "/Homes/me"))
        #expect(resolve("safari") == .app(path: "/Applications/Safari.app"))
        #expect(resolve("visual studio code") == .app(path: "/Applications/Visual Studio Code.app"))
        #expect(resolve("System Settings") == .app(path: "/System/Applications/System Settings.app"))
        #expect(resolve("terminal.app") == .app(path: "/System/Applications/Utilities/Terminal.app"))
        #expect(resolve("Notes") == .app(path: "/System/Applications/Notes.app"))  // never Notes.txt
    }

    @Test func resolvesUnambiguousAppAliasesAndExactMatchWinsFirst() {
        #expect(resolve("Chrome") == .app(path: "/Applications/Google Chrome.app"))
        #expect(resolve("chrome.app") == .app(path: "/Applications/Google Chrome.app"))
        #expect(resolve("VS Code") == .app(path: "/Applications/Visual Studio Code.app"))
        #expect(resolve("Code") == .app(path: "/Applications/Visual Studio Code.app"))
        #expect(resolve("Term") == nil)  // never guesses ambiguously between Terminal and iTerm

        // Exact <name>.app must always win before alias fallback.
        let withExactCode: [String: [String]] = ["/Applications": ["Code.app", "Visual Studio Code.app"]]
        let exactHit = OpenTarget.resolve("Code", home: home, isFolder: { folders.contains($0) }, list: { withExactCode[$0] ?? [] })
        #expect(exactHit == .app(path: "/Applications/Code.app"))

        // If two candidate aliases both exist simultaneously, treat as ambiguous (nil).
        let bothSettings: [String: [String]] = ["/Applications": ["System Settings.app", "System Preferences.app"]]
        let ambig = OpenTarget.resolve("Settings", home: home, isFolder: { folders.contains($0) }, list: { bothSettings[$0] ?? [] })
        #expect(ambig == nil)
    }

    @Test func refusesFilesMissingThingsAndTraversal() {
        #expect(resolve("Nonexistent") == nil)
        #expect(resolve("") == nil)
        #expect(resolve("~/Projects/../../../etc") == nil)  // standardized, not a known folder
        #expect(resolve("/etc/passwd") == nil)  // only plain folders, never files
        #expect(resolve("~/Downloads/../Desktop") == .folder(path: "/Homes/me/Desktop"))
        #expect(resolve("Utilities/Terminal") == nil)  // app names have no slash
        #expect(resolve("~someone") == nil)
    }

    @Test func identifiesKnownBrowserAppsCaseInsensitively() {
        #expect(OpenTarget.isKnownBrowserApp("/Applications/Google Chrome.app"))
        #expect(OpenTarget.isKnownBrowserApp("/Applications/Safari.app"))
        #expect(OpenTarget.isKnownBrowserApp("/Applications/Brave Browser.app"))
        #expect(OpenTarget.isKnownBrowserApp("/Applications/Microsoft Edge.app"))
        #expect(OpenTarget.isKnownBrowserApp("/Applications/Firefox.app"))
        #expect(OpenTarget.isKnownBrowserApp("/Applications/Arc.app"))
        #expect(!OpenTarget.isKnownBrowserApp("/Applications/Notes.app"))
        #expect(!OpenTarget.isKnownBrowserApp("/Applications/Visual Studio Code.app"))
        #expect(!OpenTarget.isKnownBrowserApp(""))
    }
}
