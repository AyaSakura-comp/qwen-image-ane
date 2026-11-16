import UIKit

/// Glue between the editor UI and the edit pipeline. The pipeline needs three extra ANE stages next to the
/// text-to-image ones: VAE encoder (reference latents), Qwen3-VL vision encoder (image tokens for the text encoder)
/// and the DiT with reference tokens. Until their programs are in the model pack, `available` is false.
enum EditEngine {
    static func available(modelsDir: URL) -> Bool {
        let fm = FileManager.default
        return ["vae_enc", "vision"].allSatisfy { fm.fileExists(atPath: modelsDir.appendingPathComponent($0).appendingPathComponent("manifest.json").path) }
    }

    @MainActor
    static func run(model: GeneratorModel, image: UIImage, references: [UIImage], instruction: String, done: @escaping (UIImage) -> Void) {
        model.editNote = "編輯引擎尚未接上"
    }
}
