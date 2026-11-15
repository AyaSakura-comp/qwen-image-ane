import SwiftUI
import QwenImageCore
import Photos
import UIKit

@main
struct QwenImageApp: App {
    @StateObject private var model = GeneratorModel()
    var body: some Scene {
        WindowGroup {
            ContentView().environmentObject(model)
                .task { model.handleLaunchArguments() }
        }
    }
}

struct SizePreset: Hashable, Identifiable {
    let name: String, width: Int, height: Int
    var id: String { name }
    static let all: [SizePreset] = [
        SizePreset(name: "1080p 3:2 (1632×1088)", width: 1632, height: 1088),
        SizePreset(name: "2:3 portrait (1088×1632)", width: 1088, height: 1632),
        SizePreset(name: "3:2 small (768×512)", width: 768, height: 512),
        SizePreset(name: "1:1 (1024×1024)", width: 1024, height: 1024),
        SizePreset(name: "1:1 (512×512)", width: 512, height: 512),
    ]
}

let defaultPrompt = "anime illustration, a cheerful bunny girl with long silver hair, fluffy white rabbit ears and big red eyes, wearing an oversized pastel pink hoodie with a carrot pattern, holding a cup of tea, sitting by a sunny window with cherry blossoms outside, soft lighting, highly detailed, vibrant colors, 2D anime style"

@MainActor
final class GeneratorModel: ObservableObject {
    @Published var prompt = defaultPrompt
    @Published var size = SizePreset.all[0]
    @Published var seed: UInt64 = 42
    @Published var running = false
    @Published var stage = ""
    @Published var fraction = 0.0
    @Published var elapsed = 0.0
    @Published var image: UIImage?
    @Published var log: [String] = []
    @Published var savedURL: URL?

    let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    var modelsDir: URL { docs.appendingPathComponent("models") }
    var modelsPresent: Bool { FileManager.default.fileExists(atPath: modelsDir.appendingPathComponent("qimage.json").path) }
    private var timer: Timer?
    private var started = Date()

    func note(_ s: String) {
        log.append(s)
        print("QIMG \(s)")
        let line = "\(ISO8601DateFormatter().string(from: Date())) \(s)\n"
        let url = docs.appendingPathComponent("qimg-log.txt")
        if let h = try? FileHandle(forWritingTo: url) { h.seekToEndOfFile(); h.write(line.data(using: .utf8)!); try? h.close() }
        else { try? line.data(using: .utf8)!.write(to: url) }
    }

    func handleLaunchArguments() {
        let a = ProcessInfo.processInfo.arguments
        if let i = a.firstIndex(of: "--size"), i + 1 < a.count {
            let wh = a[i + 1].split(separator: "x").compactMap { Int($0) }
            if wh.count == 2 { size = SizePreset(name: "\(wh[0])×\(wh[1])", width: wh[0], height: wh[1]) }
        }
        if let i = a.firstIndex(of: "--seed"), i + 1 < a.count, let s = UInt64(a[i + 1]) { seed = s }
        if let i = a.firstIndex(of: "--prompt"), i + 1 < a.count { prompt = a[i + 1] }
        if a.contains("--auto-generate") { generate(exitAfter: a.contains("--exit-after")) }
    }

    func generate(exitAfter: Bool = false) {
        guard !running else { return }
        guard modelsPresent else { note("models missing: copy them to Documents/models"); return }
        running = true; image = nil; savedURL = nil; fraction = 0; stage = "Starting"
        started = Date()
        UIApplication.shared.isIdleTimerDisabled = true
        timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            Task { @MainActor in if let s = self { s.elapsed = Date().timeIntervalSince(s.started) } }
        }
        let prompt = self.prompt, size = self.size, seed = self.seed
        let models = modelsDir
        let runtime = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("runtime")
        note("generate \(size.width)x\(size.height) seed \(seed) thermal=\(ProcessInfo.processInfo.thermalState.rawValue)")
        let thread = Thread { [weak self] in
            var opts = QwenImagePipeline.Options()
            opts.width = size.width; opts.height = size.height; opts.seed = seed
            opts.resident = false; opts.prefetch = 2
            do {
                let pipe = try QwenImagePipeline(modelsDir: models, runtimeDir: runtime)
                var lastStage = ""
                let r = try pipe.generate(prompt: prompt, options: opts) { s, f in
                    Task { @MainActor in
                        guard let self else { return }
                        self.stage = s; self.fraction = f
                        if s != lastStage { lastStage = s; self.note(String(format: "[%5.1f%%] %@ (t=%.0fs)", f * 100, s, Date().timeIntervalSince(self.started))) }
                    }
                }
                let cg = makeImage(r.rgba, width: r.width, height: r.height)
                let url = models.deletingLastPathComponent().appendingPathComponent("outputs", isDirectory: true)
                try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
                let file = url.appendingPathComponent("qimg_\(r.width)x\(r.height)_s\(seed)_\(Int(Date().timeIntervalSince1970)).png")
                if let cg { try? writePNG(cg, to: file) }
                let t = r.timings.sorted { $0.key < $1.key }.map { String(format: "%@ %.1fs", $0.key, $0.value) }.joined(separator: ", ")
                Task { @MainActor in
                    guard let self else { return }
                    if let cg { self.image = UIImage(cgImage: cg) }
                    self.savedURL = file
                    self.note("QIMG_STATUS done \(r.width)x\(r.height) in \(String(format: "%.1f", r.timings["total"] ?? 0))s (\(r.promptTokens) tokens): \(t)")
                    self.finish(exitAfter: exitAfter)
                }
            } catch {
                Task { @MainActor in
                    guard let self else { return }
                    self.note("ERROR \(error.localizedDescription)")
                    self.finish(exitAfter: exitAfter)
                }
            }
        }
        thread.stackSize = 16 << 20
        thread.qualityOfService = .userInitiated
        thread.start()
    }

    private func finish(exitAfter: Bool) {
        running = false
        timer?.invalidate(); timer = nil
        elapsed = Date().timeIntervalSince(started)
        UIApplication.shared.isIdleTimerDisabled = false
        if exitAfter { DispatchQueue.main.asyncAfter(deadline: .now() + 1) { exit(0) } }
    }

    func saveToPhotos() {
        guard let file = savedURL else { return }
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else { return }
            PHPhotoLibrary.shared().performChanges({
                PHAssetCreationRequest.forAsset().addResource(with: .photo, fileURL: file, options: nil)
            }) { ok, err in
                Task { @MainActor in self.note(ok ? "saved to Photos" : "Photos error: \(err?.localizedDescription ?? "?")") }
            }
        }
    }
}
