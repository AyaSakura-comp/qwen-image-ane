import SwiftUI
import QwenImageCore
import GemmaPrompt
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
    var note: String = ""
    var id: String { "\(width)x\(height)" }
    var detail: String { "\(width)×\(height)" + (note.isEmpty ? "" : " · \(note)") }
    static let all: [SizePreset] = [
        SizePreset(name: "720p 橫", width: 1088, height: 720, note: "~1.5 分"),
        SizePreset(name: "720p 直", width: 720, height: 1088, note: "~1.5 分"),
        SizePreset(name: "720p 16:9", width: 1280, height: 720, note: "~2 分"),
        SizePreset(name: "方形", width: 1024, height: 1024, note: "~2 分"),
        SizePreset(name: "1080p 橫", width: 1632, height: 1088, note: "~6 分"),
        SizePreset(name: "1080p 直", width: 1088, height: 1632, note: "~6 分"),
        SizePreset(name: "小 3:2", width: 768, height: 512, note: "~40 秒"),
    ]
}

let defaultPrompt = "anime illustration, a cheerful bunny girl with long silver hair, fluffy white rabbit ears and big red eyes, wearing an oversized pastel pink hoodie with a carrot pattern, holding a cup of tea, sitting by a sunny window with cherry blossoms outside, soft lighting, highly detailed, vibrant colors, 2D anime style"

@MainActor
final class GeneratorModel: ObservableObject {
    @Published var prompt = defaultPrompt
    /// Rewrite the prompt with Gemma 4 E2B (on the ANE) into the detailed Qwen-Image prompt style before generating.
    @Published var enhance = true
    @Published var enhancedPrompt = ""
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
    /// 0 = create, 1 = gallery
    @Published var tab = 0
    @Published var lastItem: HistoryItem?
    lazy var history = HistoryStore(dir: docs.appendingPathComponent("outputs", isDirectory: true))
    let editState = EditState()
    /// GPU (Metal) takes part of the edit's attention, overlapped with the ANE (foreground only)
    /// A16: the GPU is slower than the ANE for the edit's attention and slows the ANE down (24.5 vs 14.6 s/step), so
    /// edits run ANE-only unless --gpu.
    var editUsesGPU: Bool { ProcessInfo.processInfo.arguments.contains("--gpu") }
    /// reference image area relative to the output: 0.25 keeps fidelity (Mac A/B) and cuts the attention keys by ~40%
    var editRefArea: Double {
        let a = ProcessInfo.processInfo.arguments
        if let i = a.firstIndex(of: "--ref-area"), i + 1 < a.count, let v = Double(a[i + 1]) { return v }
        return 0.25
    }
    @Published var editNote: String?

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

    /// Bytes under a directory (diagnostics).
    func duBytes(_ u: URL) -> Int {
        var n = 0
        if let e = FileManager.default.enumerator(at: u, includingPropertiesForKeys: [.totalFileAllocatedSizeKey]) {
            for case let f as URL in e { n += (try? f.resourceValues(forKeys: [.totalFileAllocatedSizeKey]).totalFileAllocatedSize ?? 0) ?? 0 }
        }
        return n
    }

    /// Disk use of the app's own folders, and cleanup of compile leftovers in tmp (source copies written for aned;
    /// a compiled program loads from aned's cache without them).
    func diskReport(clean: Bool) {
        let fm = FileManager.default
        let tmp = URL(fileURLWithPath: NSTemporaryDirectory())
        let lib = fm.urls(for: .libraryDirectory, in: .userDomainMask)[0]
        var parts = [("tmp", tmp), ("Documents", docs), ("Library", lib)].map { String(format: "%@ %.2f GB", $0.0, Double(duBytes($0.1)) / 1e9) }
        if let b = bundleModels { parts.append(String(format: "bundle models %.2f GB", Double(duBytes(b)) / 1e9)) }
        note("disk: " + parts.joined(separator: ", "))
        if clean {
            var freed = 0
            for sub in (try? fm.contentsOfDirectory(atPath: tmp.path)) ?? [] {
                let u = tmp.appendingPathComponent(sub); freed += duBytes(u); try? fm.removeItem(at: u)
            }
            if freed > 1_000_000 { note(String(format: "cleaned %.2f GB of tmp compile leftovers", Double(freed) / 1e9)) }
        }
    }

    func onLaunch() {
        // phase timings (qkv / attention / post / copy) are always recorded: they are kept with every image
        setenv("QIMG_PROFILE", "1", 1)
        if ProcessInfo.processInfo.arguments.contains("--gallery") { tab = 2 }
        if ProcessInfo.processInfo.arguments.contains("--editor") { tab = 1 }
        if let i = ProcessInfo.processInfo.arguments.firstIndex(of: "--max-steps"), i + 1 < ProcessInfo.processInfo.arguments.count {
            setenv("QIMG_MAX_STEPS", ProcessInfo.processInfo.arguments[i + 1], 1)   // profiling runs
        }
        if let i = ProcessInfo.processInfo.arguments.firstIndex(of: "--ane-attn-chunks"), i + 1 < ProcessInfo.processInfo.arguments.count {
            setenv("QIMG_ANE_ATTN_CHUNKS", ProcessInfo.processInfo.arguments[i + 1], 1)   // GPU/ANE attention split
        }
        // screenshots / demos: open Documents/edit_in.png in the editor with one sample circle
        if let demo = ["--edit-demo", "--edit-demo-page"].first(where: ProcessInfo.processInfo.arguments.contains),
           let img = UIImage(contentsOfFile: docs.appendingPathComponent("edit_in.png").path) {
            tab = 1
            editState.load(img)
            editState.marks = [Mark(kind: .ellipse, points: [CGPoint(x: 0.12, y: 0.83), CGPoint(x: 0.31, y: 0.99)], color: .red, width: 0.008)]
            editState.instruction = "把圈起來的杯子換成一隻白色小貓"
            editState.markup = demo == "--edit-demo"
        }
        // show the latest creation on the create tab
        if image == nil, let it = history.items.first, let img = UIImage(contentsOfFile: history.url(it).path) {
            image = img; lastItem = it
            if let p = SizePreset.all.first(where: { $0.width == it.width && $0.height == it.height }) { size = p }
        }
        diskReport(clean: !ProcessInfo.processInfo.arguments.contains("--keep-tmp"))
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
        if a.contains("--probe") {
            // compile cost (free-space delta) and per-720p-block eval time of each program in Documents/models/probe_a16
            let dir = docsModels.appendingPathComponent("probe_a16")
            JobRunner.thread { [weak self] in
                guard let self, let m = try? StageManifest(dir: dir) else { return }
                for name in m.programs.keys.sorted() {
                    let e = m.programs[name]!
                    guard let mil = try? String(contentsOf: dir.appendingPathComponent(e.mil), encoding: .utf8) else { continue }
                    let w = e.bin.flatMap { try? Data(contentsOf: dir.appendingPathComponent($0), options: .alwaysMapped) }
                    if e.bin != nil && w == nil { continue }
                    let h = ANEProgramHashes(mil: mil, weights: w)
                    // never purge a program the real pack uses (an identical probe would share its cache entry)
                    let inPack = (try? ANEPreparer(modelsDir: self.modelsDir, stateDir: self.stateDir))?.items
                        .contains { ($0.entry.hashes?["hex"] as? String) == (h["hex"] as? String) } ?? false
                    if !inPack { ANEPurgeCompiled(mil: mil, hashes: h) }
                    Thread.sleep(forTimeInterval: 1)
                    let f0 = self.freeBytes(), t0 = Date()
                    var line = name
                    do {
                        let p = try Program(entry: e, dir: dir)
                        let tc = Date().timeIntervalSince(t0)
                        Thread.sleep(forTimeInterval: 2)
                        let f1 = self.freeBytes()
                        line += String(format: ": weights %.0f MB, compiled +%.0f MB, compile %.1fs;", Double(w?.count ?? 0) / 1e6, Double(f0 - f1) / 1e6, tc)
                        for pr in e.procs {
                            let C = pr.inputs[0].shape[1]
                            let n = name.components(separatedBy: "__n").count > 1 ? Int(name.components(separatedBy: "__n").last!) ?? 1 : 3072 / max(C, 1)
                            try p.eval(pr.name)
                            var best = 1e9
                            for _ in 0..<3 {
                                let t = Date(); for _ in 0..<n { try p.eval(pr.name) }; best = min(best, Date().timeIntervalSince(t))
                            }
                            line += String(format: " %@ %.1f ms (%dx%d)", pr.name, best * 1e3, n, C)
                        }
                    } catch { line += " ERROR \(error.localizedDescription)" }
                    if !inPack { ANEPurgeCompiled(mil: mil, hashes: h) }
                    Task { @MainActor in self.note("QIMG_PROBE " + line) }
                }
                Task { @MainActor in self.note("QIMG_PROBE done; \(self.storageLine())"); if self.exitAfter { DispatchQueue.main.asyncAfter(deadline: .now() + 1) { exit(0) } } }
            }
        }
        else if a.contains("--purge") || a.contains("--purge-stale") {
            let dir = modelsDir, stale = a.contains("--purge-stale")
            JobRunner.thread { [weak self] in
                let r = ANEPreparer.purgeAll(modelsDir: dir, onlyStale: stale)
                Task { @MainActor in
                    guard let self else { return }
                    self.note("QIMG_PURGED \(r.purged)/\(r.total) programs from aned's cache (\(r.dirs.joined(separator: ", "))); \(self.storageLine())")
                    self.prepared = false; self.cacheLine = "ANE cache purged — run Prepare"
                    if self.exitAfter { exit(0) }
                }
            }
        }
        else if a.contains("--diag") || a.contains("--status") { checkCache() }
        else if a.contains("--auto-edit") {
            // test: edit Documents/edit_in.png (already at an edit size) with --prompt as the instruction
            if let img = UIImage(contentsOfFile: docs.appendingPathComponent("edit_in.png").path)?.cgImage {
                runEdit(cg: img, instruction: prompt) { [weak self] _ in self?.note("auto-edit done") }
            } else { note("auto-edit: Documents/edit_in.png missing") }
        }
        else if a.contains("--auto-edit-photo") {
            // test: the full photo flow on Documents/edit_photo.jpg: mark an ellipse (--ellipse x0,y0,x1,y1 as photo
            // fractions), crop + resize, edit, composite back into the full-resolution photo
            if let img = UIImage(contentsOfFile: docs.appendingPathComponent("edit_photo.jpg").path) {
                editState.load(img); editState.markup = false
                let e = (a.firstIndex(of: "--ellipse").map { a[$0 + 1] } ?? "0.12,0.84,0.31,0.995").split(separator: ",").compactMap { Double($0) }
                editState.marks = [Mark(kind: .ellipse, points: [CGPoint(x: e[0], y: e[1]), CGPoint(x: e[2], y: e[3])], color: .red, width: 0.008)]
                editState.instruction = prompt
                if let ann = editState.annotatedCropped() {
                    edit(image: ann, references: [], instruction: prompt, composite: editState.compositor(input: ann)) { [weak self] r in
                        self?.note("auto-edit-photo done: \(Int(r.size.width))x\(Int(r.size.height))")
                    }
                }
            } else { note("auto-edit-photo: Documents/edit_photo.jpg missing") }
        }
        else if a.contains("--prepare") { prepare(thenGenerate: a.contains("--auto-generate")) }
        else if a.contains("--auto-generate") { generate() }
        else { checkCache(exitWhenDone: false) }
    }

    func freeBytes() -> Int64 {
        Int64((try? docs.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity) ?? 0)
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
                // never fill the phone: stop compiling when free space drops under 2.5 GB (aned's compiled programs on the A16
                // take ~2-3x the LUT4 weight size, and a full disk makes ANECCompile fail and iOS purge the cache)
                let lowSpace: () -> Bool = {
                    let v = try? URL(fileURLWithPath: NSHomeDirectory()).resourceValues(forKeys: [.volumeAvailableCapacityKey])
                    return Int64(v?.volumeAvailableCapacity ?? 0) < 2_500_000_000
                }
                let r = try prep.prepare(deleteWeights: !keepWeights, shouldCancel: { job.cancelled || lowSpace() }) { i, n, name in
                    let f = Double(i) / Double(max(n, 1))
                    job.report(title: "Preparing Neural Engine", stage: "\(i)/\(n) \(name)", fraction: f)
                    Task { @MainActor in
                        guard let self else { return }
                        self.stage = "\(i)/\(n) \(name)"; self.fraction = f
                        if name != lastName { lastName = name; self.note(String(format: "prepare %d/%d %@ (t=%.0fs) free %.2f GB", i, n, name, Date().timeIntervalSince(self.started), Double(self.freeBytes()) / 1e9)) }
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

    /// Gemma files: shipped in the app (AppModels/gemma) or pushed to Documents/models/gemma.
    var gemmaDir: URL? {
        for base in [bundleModels, docsModels].compactMap({ $0 }) {
            let d = base.appendingPathComponent("gemma")
            if FileManager.default.fileExists(atPath: d.appendingPathComponent("gemma-4-E2B_q4_0-it.gguf").path) { return d }
        }
        return nil
    }

    /// Runs on the job thread: returns the enhanced prompt (or the original one if Gemma is unavailable / fails).
    /// Gemma timings of the current job (written on the job thread, read when the job finishes).
    final class Box: @unchecked Sendable { private let l = NSLock(); private var v: [String: Double] = [:]
        func set(_ x: [String: Double]) { l.lock(); v = x; l.unlock() }
        func get() -> [String: Double] { l.lock(); defer { l.unlock() }; return v } }
    nonisolated let gemmaTimings = Box()

    nonisolated func enhancePrompt(_ prompt: String, gemma: URL, job: BackgroundJob,
                                   ui: @escaping (String, String) -> Void) -> String {
        let cache = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("gemma-ane")
        do {
            ui("Loading Gemma (prompt enhancer)", "")
            let tl = Date()
            let pe = try PromptEnhancer(ggufURL: gemma.appendingPathComponent("gemma-4-E2B_q4_0-it.gguf"),
                                        drafterDir: gemma.appendingPathComponent("assistant"), cacheDir: cache,
                                        progress: { ui("Gemma: \($0)", "") })
            let loadS = Date().timeIntervalSince(tl)
            ui("Enhancing prompt", "")
            let r = try pe.enhance(prompt, onText: { ui("Enhancing prompt", $0) }, shouldCancel: { job.cancelled })
            pe.release()
            ui(String(format: "enhanced in %.1fs (%d tokens) — %@", r.seconds, r.tokens, pe.loadReport), r.prompt)
            gemmaTimings.set(["gemma_load": loadS, "gemma_enhance": r.seconds, "gemma_tok_s": Double(r.tokens) / max(r.seconds, 1e-3)])
            return r.prompt
        } catch {
            ui("prompt enhancer unavailable: \(error.localizedDescription) — using the prompt as typed", "")
            return prompt
        }
    }

    func generate(force: Bool = false) {
        guard !running else { return }
        guard modelsPresent else { note("models missing: copy them to Documents/models"); return }
        if !prepared && !force { prepare(thenGenerate: true); return }
        begin("Generating"); image = nil; savedURL = nil
        let rawPrompt = self.prompt, size = self.size, seed = self.seed
        let thermal0 = ProcessInfo.processInfo.thermalState.rawValue
        let models = modelsDir, runtime = runtimeDir, docsDir = docs
        let gemma = (enhance && !ProcessInfo.processInfo.arguments.contains("--no-enhance")) ? gemmaDir : nil
        enhancedPrompt = ""
        _ = AppActivity.shared   // start observing foreground/background on the main thread
        note("generate \(size.width)x\(size.height) seed \(seed) thermal=\(ProcessInfo.processInfo.thermalState.rawValue)")
        JobRunner.shared.start(title: "Generating image", subtitle: "\(size.width)×\(size.height) on the Neural Engine",
                               onMode: { bg in Task { @MainActor in self.background = bg; self.note(bg ? "running as a background task" : "running in the foreground") } }) { [weak self] job in
            Task { @MainActor in self?.currentJob = job }
            var opts = QwenImagePipeline.Options()
            opts.width = size.width; opts.height = size.height; opts.seed = seed
            opts.resident = false; opts.prefetch = 2
            opts.shouldCancel = { job.cancelled }
            job.onExpire = { fg in
                Task { @MainActor in
                    self?.note(fg ? "iOS ended the background task (app in the foreground): continuing"
                                  : "iOS ended the background task: continuing; if iOS pauses the app, it resumes when you open it")
                }
            }
            opts.waitToRetry = { err in
                Task { @MainActor in
                    self?.note("step interrupted (\(err.localizedDescription)); waiting for the app to be in the foreground to redo it")
                    self?.stage = "已暫停：回到 App 會從這一步繼續"
                }
                let ok = job.waitForForeground()
                if ok { Task { @MainActor in self?.note("resuming") } }
                return ok
            }
            // ANE-optimized path (all networks on the Neural Engine). --gpu enables the GPU-attention hybrid
            // (foreground only).
            opts.gpuAttention = ProcessInfo.processInfo.arguments.contains("--gpu")
            opts.gpuAllowed = { AppActivity.shared.foreground }
            var prompt = rawPrompt
            self?.gemmaTimings.set([:])
            if let gemma {
                prompt = self?.enhancePrompt(rawPrompt, gemma: gemma, job: job) { stage, text in
                    job.report(title: "Generating image", stage: "Enhancing prompt", fraction: text.isEmpty ? 0.002 : min(0.01, 0.002 + Double(text.count) / 60000))
                    Task { @MainActor in
                        guard let self else { return }
                        if !text.isEmpty { self.enhancedPrompt = text }
                        if stage != self.stage { self.stage = stage; if !stage.hasPrefix("Enhancing") { self.note(stage) } }
                    }
                } ?? rawPrompt
                Task { @MainActor in self?.note("prompt: \(prompt)") }
            }
            if job.cancelled { Task { @MainActor in self?.note("Cancelled"); if let s = self { s.end(job, success: false) } }; return }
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
                var timings = r.timings
                for (k, v) in self?.gemmaTimings.get() ?? [:] { timings[k] = v }
                timings["thermal_end"] = Double(ProcessInfo.processInfo.thermalState.rawValue)
                let item = HistoryItem(file: file.lastPathComponent, prompt: rawPrompt,
                                       enhancedPrompt: prompt == rawPrompt ? nil : prompt,
                                       width: r.width, height: r.height, seed: seed, seconds: r.timings["total"], date: Date(),
                                       timings: timings, thermalStart: thermal0)
                let t = r.timings.sorted { $0.key < $1.key }.map { String(format: "%@ %.1fs", $0.key, $0.value) }.joined(separator: ", ")
                Task { @MainActor in
                    guard let self else { return }
                    if let cg { self.image = UIImage(cgImage: cg) }
                    self.savedURL = file
                    if cg != nil { self.history.add(item); self.lastItem = item }
                    self.note("QIMG_STATUS done \(r.width)x\(r.height) in \(String(format: "%.1f", r.timings["total"] ?? 0))s (\(r.promptTokens) tokens): \(t)")
                    self.end(job, success: true)
                }
            } catch {
                Task { @MainActor in
                    guard let self else { return }
                    let cancelled = error.localizedDescription.contains("cancelled")
                    self.note(cancelled ? "Cancelled (Cancel was tapped)"
                                        : "ERROR \(error.localizedDescription)")
                    if cancelled { self.stage = "已取消" }
                    self.end(job, success: false)
                }
            }
        }
    }

    /// Open an earlier creation in the editor.
    func openInEditor(_ it: HistoryItem) {
        if let img = UIImage(contentsOfFile: history.url(it).path) { editState.load(img) }
        tab = 1
    }

    /// Edit `image` (photo with the user's annotations drawn in) following `instruction`, optionally with extra
    /// reference photos. Runs the Qwen-Image-2.1 edit path on the ANE once its engine (VAE encoder, Qwen3-VL vision
    /// encoder, reference tokens in the DiT) is installed.
    func edit(image: UIImage, references: [UIImage], instruction: String, composite: ((CGImage) -> CGImage?)? = nil,
              done: @escaping (UIImage) -> Void) {
        guard !running else { return }
        guard EditEngine.available(modelsDir: modelsDir) else {
            editNote = "編輯引擎（VAE 編碼器、視覺編碼器）還在移植到 ANE，完成後會自動啟用"
            note("edit requested (\(Int(image.size.width))x\(Int(image.size.height)), \(references.count) refs): engine not installed yet")
            return
        }
        editNote = nil
        guard let cg = image.cgImage else { return }
        runEdit(cg: cg, instruction: instruction, composite: composite, done: done)
    }

    /// Runs an edit as a background-capable job; the result also goes to the gallery.
    func runEdit(cg: CGImage, instruction: String, composite: ((CGImage) -> CGImage?)? = nil, done: @escaping (UIImage) -> Void) {
        guard !running else { return }
        begin("Editing")
        let models = modelsDir, runtime = runtimeDir, docsDir = docs, seed = self.seed
        let w = cg.width, h = cg.height, gpu = editUsesGPU, refArea = editRefArea
        _ = AppActivity.shared
        note("edit \(w)x\(h): \(instruction)")
        JobRunner.shared.start(title: "Editing image", subtitle: "\(w)×\(h) on the Neural Engine",
                               onMode: { bg in Task { @MainActor in self.background = bg } }) { [weak self] job in
            Task { @MainActor in self?.currentJob = job }
            var opts = QwenImagePipeline.Options()
            opts.width = w; opts.height = h; opts.seed = seed
            opts.resident = false; opts.prefetch = 2
            opts.shouldCancel = { job.cancelled }
            opts.waitToRetry = { _ in job.waitForForeground() }
            opts.gpuAttention = gpu
            opts.gpuAllowed = { AppActivity.shared.foreground }
            opts.editRefArea = refArea
            do {
                let pipe = try QwenImagePipeline(modelsDir: models, runtimeDir: runtime)
                var last = ""
                let r = try pipe.edit(image: cg, instruction: instruction, options: opts) { s, f in
                    job.report(title: "Editing image", stage: s, fraction: f)
                    Task { @MainActor in
                        guard let self else { return }
                        self.stage = s; self.fraction = f
                        if s != last { last = s; self.note(String(format: "[%5.1f%%] %@ (t=%.0fs)", f * 100, s, Date().timeIntervalSince(self.started))) }
                    }
                }
                let modelOut = makeImage(r.rgba, width: r.width, height: r.height)
                // full-resolution photo with the edit composited in (marked edits), else the model output
                let tc = Date()
                let out = modelOut.flatMap { m in composite?(m) ?? m }
                let compositeSeconds = Date().timeIntervalSince(tc)
                let outDir = docsDir.appendingPathComponent("outputs", isDirectory: true)
                try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
                let big = (out?.width ?? 0) * (out?.height ?? 0) > 2_000_000
                let file = outDir.appendingPathComponent("qimg_\(r.width)x\(r.height)_s\(seed)_\(Int(Date().timeIntervalSince1970)).\(big ? "jpg" : "png")")
                if let out {
                    if big, let d = UIImage(cgImage: out).jpegData(compressionQuality: 0.92) { try? d.write(to: file) }
                    else { try? writePNG(out, to: file) }
                }
                var tm = r.timings; tm["composite"] = compositeSeconds
                let item = HistoryItem(file: file.lastPathComponent, prompt: "✏️ " + instruction, enhancedPrompt: nil,
                                       width: out?.width ?? r.width, height: out?.height ?? r.height, seed: seed,
                                       seconds: r.timings["total"], date: Date(), timings: tm, thermalStart: nil)
                Task { @MainActor in
                    guard let self else { return }
                    if let out { done(UIImage(cgImage: out)); self.history.add(item) }
                    self.note(String(format: "QIMG_EDIT done %dx%d in %.1fs", r.width, r.height, r.timings["total"] ?? 0))
                    self.end(job, success: true)
                }
            } catch {
                Task { @MainActor in
                    self?.note("ERROR edit: \(error.localizedDescription)")
                    self?.editNote = error.localizedDescription
                    if let s = self { s.end(job, success: false) }
                }
            }
        }
    }

    /// Fill the create tab with an earlier image's prompt, seed and size.
    func reuse(_ it: HistoryItem) {
        if !it.prompt.isEmpty { prompt = it.prompt }
        seed = it.seed
        if let p = SizePreset.all.first(where: { $0.width == it.width && $0.height == it.height }) { size = p }
        else if it.width > 0 { size = SizePreset(name: "\(it.width)×\(it.height)", width: it.width, height: it.height) }
        tab = 0
    }

    func saveToPhotos(_ url: URL? = nil) {
        guard let file = url ?? savedURL else { return }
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
