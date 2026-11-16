import Foundation
import ANERuntime

/// Precompilation: every ANE program of the three stages is compiled once into aned's model cache, so generation
/// only *loads* programs. aned marks its cache purgeable (disk pressure / its GC may drop entries); generation then
/// recompiles the missing programs on the fly, and `status()` / `prepare()` show and repair the cache.
public struct PrepareReport: Codable {
    public var total = 0, cached = 0, compiled = 0, failed = 0
    public var freedBytes = 0
    public var pending = 0
    public var seconds = 0.0
    public var date = Date()
    public var errors: [String] = []
}

public final class ANEPreparer {
    public struct Item { public let stage: String; public let dir: URL; public let entry: ProgramEntry }
    public let items: [Item]
    let markerURL: URL

    /// stateDir: where prepared.json goes (default modelsDir; must be writable — not the app bundle).
    public init(modelsDir: URL, stateDir: URL? = nil) throws {
        let cfgData = try Data(contentsOf: modelsDir.appendingPathComponent("qimage.json"))
        let cfg = (try JSONSerialization.jsonObject(with: cfgData) as? [String: Any]) ?? [:]
        var items: [Item] = []
        // vae_enc / vision / te_edit: image-editing stages (optional packs; attention programs are compiled at run time)
        for (key, def) in [("te", "te_lut8"), ("dit", "dit_lut8"), ("vae", "vae_lut8"), ("vae_enc", "vae_enc"), ("vision", "vision"), ("te_edit", "")]
            where !(key == "te_edit" && (cfg["te_edit"] == nil || (cfg["te_edit"] as? String) == (cfg["te"] as? String))) {
            let dir = modelsDir.appendingPathComponent(cfg[key] as? String ?? def)
            guard let m = try? StageManifest(dir: dir) else { continue }   // stage not pushed yet
            for name in m.programs.keys.sorted() {
                // what the engine actually loads: TE layers; DiT blocks, io, text attention; VAE tile programs
                if key == "dit", name.hasPrefix("attn_"), name != (m.dict("attn")[String(m.int("lp") ?? 256)] as? String) { continue }
                if key == "vae", !name.hasPrefix("vae512_") { continue }
                if key == "vision", !name.hasPrefix("vis_") { continue }
                items.append(Item(stage: key, dir: dir, entry: m.programs[name]!))
            }
        }
        self.items = items
        markerURL = (stateDir ?? modelsDir).appendingPathComponent("prepared.json")
    }

    public var lastReport: PrepareReport? {
        guard let d = try? Data(contentsOf: markerURL) else { return nil }
        let dec = JSONDecoder(); dec.dateDecodingStrategy = .iso8601
        return try? dec.decode(PrepareReport.self, from: d)
    }

    static func isCompiled(_ it: Item) -> Bool {
        guard let mil = try? String(contentsOf: it.dir.appendingPathComponent(it.entry.mil), encoding: .utf8) else { return false }
        if let h = it.entry.hashes { return ANEProgram.isCompiledMIL(mil, hashes: h) }   // instant, no weight file
        let w = it.entry.bin.flatMap { try? Data(contentsOf: it.dir.appendingPathComponent($0), options: .alwaysMapped) }
        return ANEProgram.isCompiledMIL(mil, weights: w)
    }

    static func weightsPresent(_ it: Item) -> Bool {
        guard let b = it.entry.bin else { return true }
        return FileManager.default.fileExists(atPath: it.dir.appendingPathComponent(b).path)
    }

    /// Programs neither compiled nor recompilable (weights deleted): these need their .bin pushed again.
    public func missing() -> [Item] { items.filter { !ANEPreparer.isCompiled($0) && !ANEPreparer.weightsPresent($0) } }

    /// Cache check only (hashes each program's MIL + weights; nothing is loaded or compiled).
    public func status(progress: ((Int, Int) -> Void)? = nil) -> PrepareReport {
        var r = PrepareReport(total: items.count)
        let t0 = Date()
        for (i, it) in items.enumerated() {
            if ANEPreparer.isCompiled(it) { r.cached += 1 }
            progress?(i + 1, items.count)
        }
        r.seconds = Date().timeIntervalSince(t0)
        return r
    }

    /// Compile every program that is not in aned's cache (compile + load + unload). progress(done, total, name)
    /// deleteWeights: after a program is compiled (and verified by hash), delete its weight file so the device keeps
    /// only the compiled program (needs manifest hashes; programs without hashes keep their weights).
    public func prepare(deleteWeights: Bool = false, shouldCancel: (() -> Bool)? = nil,
                        progress: ((Int, Int, String) -> Void)? = nil) throws -> PrepareReport {
        var r = PrepareReport(total: items.count)
        let t0 = Date()
        for (i, it) in items.enumerated() {
            if shouldCancel?() == true { throw QIError.input("cancelled") }
            progress?(i, items.count, "\(it.stage) \(it.entry.name)")
            var ok = ANEPreparer.isCompiled(it)
            if !ok && !ANEPreparer.weightsPresent(it) { r.pending += 1; continue }   // not pushed (or purged): skip
            if ok { r.cached += 1 } else {
                do {
                    try autoreleasepool { _ = try Program(entry: it.entry, dir: it.dir) }   // compiled into aned's cache, then unloaded
                    r.compiled += 1
                    ok = true
                } catch {
                    r.failed += 1; r.errors.append("\(it.entry.name): \(error.localizedDescription)")
                }
            }
            if ok, deleteWeights, it.entry.hashes != nil, let b = it.entry.bin, ANEPreparer.isCompiled(it) {
                let u = it.dir.appendingPathComponent(b)
                if let sz = (try? FileManager.default.attributesOfItem(atPath: u.path))?[.size] as? Int {
                    try? FileManager.default.removeItem(at: u)
                    r.freedBytes += sz
                }
            }
        }
        progress?(items.count, items.count, "done")
        r.seconds = Date().timeIntervalSince(t0)
        r.date = Date()
        let enc = JSONEncoder(); enc.dateEncodingStrategy = .iso8601; enc.outputFormatting = .prettyPrinted
        try? enc.encode(r).write(to: markerURL)
        return r
    }
}

extension ANEPreparer {
    /// Remove every compiled program listed in any stage manifest under modelsDir from aned's cache (also stale stages
    /// no longer named in qimage.json). aned keeps compiled programs outside the app container, so deleting the app does
    /// not free them; this does. Returns (programs with hashes, removed or absent afterwards).
    public static func purgeAll(modelsDir: URL, onlyStale: Bool = false) -> (total: Int, purged: Int, dirs: [String]) {
        let fm = FileManager.default
        var total = 0, purged = 0, dirs: [String] = []
        for sub in ((try? fm.contentsOfDirectory(atPath: modelsDir.path)) ?? []).sorted() where !onlyStale || sub.hasPrefix("stale_") {
            let dir = modelsDir.appendingPathComponent(sub)
            guard let m = try? StageManifest(dir: dir) else { continue }
            dirs.append(sub)
            for e in m.programs.values {
                guard let h = e.hashes,
                      let mil = try? String(contentsOf: dir.appendingPathComponent(e.mil), encoding: .utf8) else { continue }
                total += 1
                if ANEProgram.purgeCompiledMIL(mil, hashes: h) { purged += 1 }
            }
        }
        if !onlyStale { try? fm.removeItem(at: modelsDir.appendingPathComponent("prepared.json")) }
        return (total, purged, dirs)
    }
}

/// {hex, weights_hash, per_file_hashes} for a program (aned's compiled-model cache identity).
public func ANEProgramHashes(mil: String, weights: Data?) -> [String: Any] {
    (ANEProgram.hashes(forMIL: mil, weights: weights) as? [String: Any]) ?? [:]
}

/// Number of real ANE compiles in this process (cache misses).
public var aneCompileCount: Int { Int(ane_rt_compile_count()) }

/// Remove one compiled program from aned's cache (YES when it is gone afterwards).
@discardableResult
public func ANEPurgeCompiled(mil: String, hashes: [String: Any]) -> Bool { ANEProgram.purgeCompiledMIL(mil, hashes: hashes) }
