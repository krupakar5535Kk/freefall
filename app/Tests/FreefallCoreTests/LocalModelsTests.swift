import Foundation
import Testing
@testable import FreefallCore

@Suite struct LocalModelsTests {
    @Test func localProviderDefaultsToQwen35() {
        let local = BrainLaunch.provider(named: "Local")
        #expect(local.vendor == "ollama")
        #expect(local.defaultModel == "qwen3.5:4b")
        #expect(BrainLaunch.spec(provider: "Local", model: "") == "ollama:qwen3.5:4b")
        #expect(BrainLaunch.effectiveMode(requested: .guide, provider: "Local", driveConsent: false) == .guide)
    }

    @Test func parsesOllamaTagsAndV1Models() {
        let tagsJSON = """
        {
          "models": [
            {"name": "qwen3:4b", "capabilities": ["completion", "tools", "thinking"]},
            {"name": "qwen3.5:4b", "capabilities": ["completion", "vision", "tools", "thinking"]}
          ]
        }
        """.data(using: .utf8)!
        let parsed = LocalModels.parseTags(tagsJSON)
        #expect(parsed == [
            LocalModels.Model(name: "qwen3:4b", supportsVision: false),
            LocalModels.Model(name: "qwen3.5:4b", supportsVision: true),
        ])
        #expect(LocalModels.preferredModel(in: parsed!) == "qwen3.5:4b")

        let v1JSON = #"{"data":[{"id":"qwen3:4b"},{"id":"qwen3.5:4b"}]}"#.data(using: .utf8)!
        let parsedV1 = LocalModels.parseV1Models(v1JSON)
        #expect(parsedV1?.map(\.name) == ["qwen3:4b", "qwen3.5:4b"])
        #expect(LocalModels.preferredModel(in: parsedV1!) == "qwen3.5:4b")
    }

    @Test func clearErrorsForUnavailableStoppedOrTextOnlyModels() {
        let down = LocalModels.Discovery(reachable: false, models: [])
        let downErr = LocalModels.availabilityError(selectedModel: "qwen3.5:4b", discovery: down)
        #expect(downErr?.contains("not running") == true && downErr?.contains("Demo") == true)

        let empty = LocalModels.Discovery(reachable: true, models: [])
        #expect(LocalModels.availabilityError(selectedModel: "qwen3.5:4b", discovery: empty)?.contains("No models") == true)

        let up = LocalModels.Discovery(reachable: true, models: [
            LocalModels.Model(name: "qwen3:4b", supportsVision: false),
            LocalModels.Model(name: "qwen3.5:4b", supportsVision: true),
        ])
        #expect(LocalModels.availabilityError(selectedModel: "qwen3.5:4b", discovery: up) == nil)

        let missingErr = LocalModels.availabilityError(selectedModel: "qwen2.5vl:7b", discovery: up)
        #expect(missingErr?.contains("not installed") == true && missingErr?.contains("Demo") == true)

        let textErr = LocalModels.availabilityError(selectedModel: "qwen3:4b", discovery: up)
        #expect(textErr?.contains("text-only") == true && textErr?.contains("qwen3.5:4b") == true)
    }

    @Test func passiveDiscoveryHandlesOfflineAndTagsWithoutStartingOllama() async {
        let dOffline = await LocalModels.discover(baseURL: "http://localhost:11434/v1") { _ in nil }
        #expect(dOffline == LocalModels.Discovery(reachable: false, models: []))

        let tagsData = #"{"models":[{"name":"qwen3.5:4b","capabilities":["completion","vision"]}]}"#.data(using: .utf8)!
        let dOnline = await LocalModels.discover(baseURL: "http://127.0.0.1:11434/v1") { url in
            #expect(url.absoluteString == "http://127.0.0.1:11434/api/tags")
            return (200, tagsData)
        }
        #expect(dOnline.reachable && dOnline.models.map(\.name) == ["qwen3.5:4b"])
    }
}
