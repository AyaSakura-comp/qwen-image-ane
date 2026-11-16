import UIKit
import QwenImageCore

/// Glue between the editor UI and the edit pipeline (QwenImagePipeline.edit: vision encoder, text encoder with image
/// tokens, VAE encoder, DiT reference prefix, VAE decoder — all on the ANE).
enum EditEngine {
    static func available(modelsDir: URL) -> Bool {
        guard let d = try? Data(contentsOf: modelsDir.appendingPathComponent("qimage.json")),
              let cfg = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any] else { return false }
        let fm = FileManager.default
        // the text encoder for edits is "te_edit" if present, else "te" (its programs carry the chunked-prefill procedure)
        return ["vision", "te_edit", "vae_enc"].allSatisfy { k in
            guard let sub = cfg[k] as? String ?? (k == "te_edit" ? cfg["te"] as? String : nil) else { return false }
            return fm.fileExists(atPath: modelsDir.appendingPathComponent(sub).appendingPathComponent("manifest.json").path)
        }
    }

    @MainActor
    static func run(model: GeneratorModel, image: UIImage, references: [UIImage], instruction: String, done: @escaping (UIImage) -> Void) {
        guard let cg = image.cgImage else { return }
        model.runEdit(cg: cg, instruction: instruction, done: done)
    }
}
