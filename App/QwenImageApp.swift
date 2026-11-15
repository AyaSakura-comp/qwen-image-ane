import SwiftUI
import QwenImageCore
import Photos
import UIKit

@main
struct QwenImageApp: App {
    @StateObject private var model = GeneratorModel()
    init() { JobRunner.shared.register() }
    var body: some Scene {
        WindowGroup {
            ContentView().environmentObject(model)
                .task { model.onLaunch() }
        }
    }
}

struct SizePreset: Hashable, Identifiable {
    let name: String, width: Int, height: Int
    var id: String { name }
    static let all: [SizePreset] = [
        SizePreset(name: "1080p 3:2 (1632×1088)", width: 1632, height: 1088),
        SizePreset(name: "720p 3:2 (1088×720)", width: 1088, height: 720),
        SizePreset(name: "720p 16:9 (1280×720)", width: 1280, height: 720),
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
    @Published var jobTitle = ""
    @Published var stage = ""
    @Published var fraction = 0.0
    @Published var elapsed = 0.0
    @Published var background = false
    @Published var image: UIImage?
    @Published var log: [String] = []
    @Published var savedURL: URL?
    @Published var cacheLine = "ANE programs: not checked"
    @Published var prepared = false

    let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    /// Models: read straight from the app bundle when it ships the weights (AppModels/with_weights) — no copy, the
    /// bundle is the only copy on the phone; otherwise Documents/models (small bundle + weights pushed from the Mac).
    var bundleModels: URL? { Bundle.main.url(forResource: "AppModels", withExtension: nil) }
    var docsModels: URL { docs.appendingPathComponent("models") }
    var modelsDir: URL { bundleHasWeights ? bundleModels! : docsModels }
    /// prepared.json and other writable state
    var stateDir: URL { docsModels }
    var runtimeDir: URL { FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("runtime") }
    var modelsPresent: Bool { FileManager.default.fileExists(atPath: modelsDir.appendingPathComponent("qimage.json").path) }
    private var timer: Timer?
    private var started = Date()
    private var currentJob: BackgroundJob?
    private var exitAfter = false

    func note(_ s: String) {
        log.append(s)
        print("QIMG \(s)")
        let line = "\(ISO8601DateFormatter().string(from: Date())) \(s)\n"
        let url = docs.appendingPathComponent("qimg-log.txt")
        if let h = try? FileHandle(forWritingTo: url) { h.seekToEndOfFile(); h.write(line.data(using: .utf8)!); try? h.close() }
        else { try? line.data(using: .utf8)!.write(to: url) }
    }

    /// Models shipped inside the app (AppModels/, made by Tools/make_app_bundle.sh) are cloned into Documents/models
    /// (APFS clone: no extra space) once per bundle build, so the engine and Prepare see one directory. Weight files
    /// pushed from the Mac or already compiled-and-deleted are left alone.
    /// The app bundle carries the weights too (make_app_bundle.sh --with-weights): keep the (free, cloned) weight files
    /// after Prepare so a purged aned cache can always be rebuilt on the phone without the Mac.
    var bundleHasWeights: Bool {
        Bundle.main.url(forResource: "AppModels", withExtension: nil).map {
            FileManager.default.fileExists(atPath: $0.appendingPathComponent("with_weights").path) } ?? false
    }

    func installBundledModels() {
        guard let src = bundleModels,
              let id = try? String(contentsOf: src.appendingPathComponent("bundle_id.txt"), encoding: .utf8) else { return }
        let fm = FileManager.default
        if bundleHasWeights {
            // read in place from the bundle: drop any Documents copies of the stage folders (they would double the space)
            var freed = 0
            for sub in (try? fm.contentsOfDirectory(atPath: docsModels.path)) ?? [] where sub != "prepared.json" {
                let u = docsModels.appendingPathComponent(sub)
                if let e = fm.enumerator(at: u, includingPropertiesForKeys: [.fileSizeKey]) {
                    for case let f as URL in e { freed += (try? f.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0) ?? 0 }
                }
                try? fm.removeItem(at: u)
            }
            if freed > 0 { note(String(format: "removed %.2f GB of Documents model copies (models are read from the app bundle)", Double(freed) / 1e9)) }
            return
        }
        let marker = docsModels.appendingPathComponent(".bundle_id")
        if (try? String(contentsOf: marker, encoding: .utf8)) == id { return }
        var n = 0, bytes = 0
        let en = fm.enumerator(at: src, includingPropertiesForKeys: [.isDirectoryKey, .fileSizeKey])
        while let u = en?.nextObject() as? URL {
            let rel = String(u.path.dropFirst(src.path.count + 1))
            if rel == "bundle_id.txt" || rel == "with_weights" { continue }
            let dst = docsModels.appendingPathComponent(rel)
            let rv = try? u.resourceValues(forKeys: [.isDirectoryKey, .fileSizeKey])
            if rv?.isDirectory == true { try? fm.createDirectory(at: dst, withIntermediateDirectories: true); continue }
            if rel == "qimage.json" || rel.hasSuffix("manifest.json") || !fm.fileExists(atPath: dst.path) {
                try? fm.removeItem(at: dst)
                if (try? fm.copyItem(at: u, to: dst)) != nil { n += 1; bytes += rv?.fileSize ?? 0 }
            }
        }
        try? id.write(to: marker, atomically: true, encoding: .utf8)
        note(String(format: "installed %d bundled model files (%.2f GB, cloned)", n, Double(bytes) / 1e9))
    }

    func onLaunch() {
        try? FileManager.default.createDirectory(at: docsModels, withIntermediateDirectories: true)
        installBundledModels()
        if modelsPresent, let p = try? ANEPreparer(modelsDir: modelsDir, stateDir: stateDir), let r = p.lastReport {
            prepared = r.failed == 0
            cacheLine = "Prepared \(r.total) programs (\(r.compiled) compiled, \(r.cached) cached) on \(r.date.formatted(date: .abbreviated, time: .shortened))"
        } else if modelsPresent {
            cacheLine = "ANE programs not prepared yet (one-time precompile)"
        }
        let a = ProcessInfo.processInfo.arguments
        if let i = a.firstIndex(of: "--size"), i + 1 < a.count {
            let wh = a[i + 1].split(separator: "x").compactMap { Int($0) }
            if wh.count == 2 { size = SizePreset(name: "\(wh[0])×\(wh[1])", width: wh[0], height: wh[1]) }
        }
        if let i = a.firstIndex(of: "--seed"), i + 1 < a.count, let s = UInt64(a[i + 1]) { seed = s }
        if let i = a.firstIndex(of: "--prompt"), i + 1 < a.count { prompt = a[i + 1] }
        exitAfter = a.contains("--exit-after")
        note("launch: \(storageLine())")
        if a.contains("--purge") {
            let dir = modelsDir
            JobRunner.thread { [weak self] in
                let r = ANEPreparer.purgeAll(modelsDir: dir)
                Task { @MainActor in
                    guard let self else { return }
                    self.note("QIMG_PURGED \(r.purged)/\(r.total) programs from aned's cache (\(r.dirs.joined(separator: ", "))); \(self.storageLine())")
                    self.prepared = false; self.cacheLine = "ANE cache purged — run Prepare"
                    if self.exitAfter { exit(0) }
                }
            }
        }
        else if a.contains("--diag") || a.contains("--status") { checkCache() }
        else if a.contains("--prepare") { prepare(thenGenerate: a.contains("--auto-generate")) }
        else if a.contains("--auto-generate") { generate() }
        else { checkCache(exitWhenDone: false) }
    }

    func storageLine() -> String {
        let v = try? docs.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey,
                                                   .volumeAvailableCapacityForOpportunisticUsageKey, .volumeTotalCapacityKey])
        func gb(_ x: Int64?) -> String { String(format: "%.1f GB", Double(x ?? 0) / 1e9) }
        return "storage free \(gb(v?.volumeAvailableCapacity.map(Int64.init))) (important \(gb(v?.volumeAvailableCapacityForImportantUsage)), opportunistic \(gb(v?.volumeAvailableCapacityForOpportunisticUsage))) of \(gb(v?.volumeTotalCapacity.map(Int64.init)))"
    }

    // MARK: - jobs

    private func begin(_ title: String) {
        running = true; jobTitle = title; fraction = 0; stage = "Starting"; started = Date()
        UIApplication.shared.isIdleTimerDisabled = true
        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            Task { @MainActor in if let s = self { s.elapsed = Date().timeIntervalSince(s.started) } }
        }
    }

    private func end(_ job: BackgroundJob, success: Bool, last: Bool = true) {
        job.finish(success: success)
        currentJob = nil
        guard last else { return }
        running = false
        timer?.invalidate(); timer = nil
        elapsed = Date().timeIntervalSince(started)
        UIApplication.shared.isIdleTimerDisabled = false
        if exitAfter { DispatchQueue.main.asyncAfter(deadline: .now() + 1) { exit(0) } }
    }

    func cancel() { currentJob?.cancelled = true; note("cancel requested") }

    /// Fast cache check by the precomputed hashes (no weight files read).
    func checkCache(exitWhenDone: Bool = true) {
        guard modelsPresent, !running else { if exitAfter && exitWhenDone { exit(0) }; return }
        cacheLine = "Checking ANE cache…"
        let dir = modelsDir, st = stateDir
        JobRunner.thread { [weak self] in
            let t0 = Date()
            let prep = try? ANEPreparer(modelsDir: dir, stateDir: st)
            let r = prep?.status()
            let missing = prep?.missing().count ?? 0
            Task { @MainActor in
                guard let self, let r else { return }
                self.prepared = r.cached == r.total
                self.cacheLine = r.cached == r.total ? "Precompiled: \(r.total)/\(r.total) ANE programs ready (load only)"
                    : missing > 0 ? "\(r.cached)/\(r.total) compiled; \(missing) were purged by iOS — re-push their weights from the Mac"
                    : "\(r.cached)/\(r.total) compiled — run Prepare once"
                self.note(String(format: "QIMG_CACHE %d/%d compiled, %d need re-push (checked in %.1fs)", r.cached, r.total, missing, Date().timeIntervalSince(t0)))
                if self.exitAfter && exitWhenDone { exit(0) }
            }
        }
    }

    /// One-time precompile of every ANE program into aned's cache (later runs only load them).
    func prepare(thenGenerate: Bool = false) {
        guard !running, modelsPresent else { return }
        begin("Preparing ANE programs")
        let dir = modelsDir, keepWeights = bundleHasWeights, st = stateDir
        JobRunner.shared.start(title: "Preparing Neural Engine", subtitle: "Compiling programs (one time)",
                               onMode: { bg in Task { @MainActor in self.background = bg } }) { [weak self] job in
            Task { @MainActor in self?.currentJob = job }
            do {
                let prep = try ANEPreparer(modelsDir: dir, stateDir: st)
                var lastName = ""
                let r = try prep.prepare(deleteWeights: !keepWeights, shouldCancel: { job.cancelled }) { i, n, name in
                    let f = Double(i) / Double(max(n, 1))
                    job.report(title: "Preparing Neural Engine", stage: "\(i)/\(n) \(name)", fraction: f)
                    Task { @MainActor in
                        guard let self else { return }
                        self.stage = "\(i)/\(n) \(name)"; self.fraction = f
                        if name != lastName, i % 8 == 0 || i == n { lastName = name; self.note(String(format: "prepare %d/%d (t=%.0fs)", i, n, Date().timeIntervalSince(self.started))) }
                    }
                }
                Task { @MainActor in
                    guard let self else { return }
                    self.prepared = r.failed == 0
                    self.cacheLine = "Prepared \(r.total) programs (\(r.compiled) compiled, \(r.cached) cached)"
                    self.note(String(format: "QIMG_PREPARED total=%d compiled=%d cached=%d failed=%d freed=%.1fGB in %.0fs %@", r.total, r.compiled, r.cached, r.failed, Double(r.freedBytes) / 1e9, r.seconds, r.errors.prefix(3).joined(separator: "; ")))
                    self.note("after prepare: \(self.storageLine())")
                    self.end(job, success: r.failed == 0, last: !thenGenerate)
                    // generate even if some programs failed: missing ones are compiled on the fly
                    if thenGenerate { self.running = false; self.generate(force: true) }
                }
            } catch {
                Task { @MainActor in
                    guard let self else { return }
                    self.note("ERROR prepare: \(error.localizedDescription)")
                    self.end(job, success: false)
                }
            }
        }
    }

    func generate(force: Bool = false) {
        guard !running else { return }
        guard modelsPresent else { note("models missing: copy them to Documents/models"); return }
        if !prepared && !force { prepare(thenGenerate: true); return }
        begin("Generating"); image = nil; savedURL = nil
        let prompt = self.prompt, size = self.size, seed = self.seed
        let models = modelsDir, runtime = runtimeDir, docsDir = docs
        _ = AppActivity.shared   // start observing foreground/background on the main thread
        note("generate \(size.width)x\(size.height) seed \(seed) thermal=\(ProcessInfo.processInfo.thermalState.rawValue)")
        JobRunner.shared.start(title: "Generating image", subtitle: "\(size.width)×\(size.height) on the Neural Engine",
                               onMode: { bg in Task { @MainActor in self.background = bg; self.note(bg ? "running as a background task" : "running in the foreground") } }) { [weak self] job in
            Task { @MainActor in self?.currentJob = job }
            var opts = QwenImagePipeline.Options()
            opts.width = size.width; opts.height = size.height; opts.seed = seed
            opts.resident = false; opts.prefetch = 2
            opts.shouldCancel = { job.cancelled }
            opts.gpuAllowed = { AppActivity.shared.foreground }   // GPU attention only while in the foreground
            do {
                let pipe = try QwenImagePipeline(modelsDir: models, runtimeDir: runtime)
                var lastStage = ""
                let r = try pipe.generate(prompt: prompt, options: opts) { s, f in
                    job.report(title: "Generating image", stage: s, fraction: f)
                    Task { @MainActor in
                        guard let self else { return }
                        self.stage = s; self.fraction = f
                        if s != lastStage { lastStage = s; self.note(String(format: "[%5.1f%%] %@ (t=%.0fs)", f * 100, s, Date().timeIntervalSince(self.started))) }
                    }
                }
                let cg = makeImage(r.rgba, width: r.width, height: r.height)
                let outDir = docsDir.appendingPathComponent("outputs", isDirectory: true)
                try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
                let file = outDir.appendingPathComponent("qimg_\(r.width)x\(r.height)_s\(seed)_\(Int(Date().timeIntervalSince1970)).png")
                if let cg { try? writePNG(cg, to: file) }
                let t = r.timings.sorted { $0.key < $1.key }.map { String(format: "%@ %.1fs", $0.key, $0.value) }.joined(separator: ", ")
                Task { @MainActor in
                    guard let self else { return }
                    if let cg { self.image = UIImage(cgImage: cg) }
                    self.savedURL = file
                    self.note("QIMG_STATUS done \(r.width)x\(r.height) in \(String(format: "%.1f", r.timings["total"] ?? 0))s (\(r.promptTokens) tokens): \(t)")
                    self.end(job, success: true)
                }
            } catch {
                Task { @MainActor in
                    guard let self else { return }
                    self.note("ERROR \(error.localizedDescription)")
                    self.end(job, success: false)
                }
            }
        }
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
