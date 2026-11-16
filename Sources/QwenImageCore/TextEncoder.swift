import Foundation

/// token_embd rows kept as raw GGUF Q4_K blocks (mmapped) and dequantised per token.
public final class Q4KEmbedding {
    let data: Data
    let rows: Int, rowBytes: Int, dim: Int

    public init(url: URL, rows: Int, rowBytes: Int, dim: Int) throws {
        data = try Data(contentsOf: url, options: .alwaysMapped)
        self.rows = rows; self.rowBytes = rowBytes; self.dim = dim
        guard data.count == rows * rowBytes, dim % 256 == 0, rowBytes == dim / 256 * 144 else {
            throw QIError.badModel("embedding file size \(data.count) != \(rows) x \(rowBytes)")
        }
    }

    /// ggml dequantize_row_q4_K
    public func row(_ token: Int, into y: UnsafeMutablePointer<Float>) {
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            let base = raw.baseAddress!.advanced(by: token * rowBytes).assumingMemoryBound(to: UInt8.self)
            for blk in 0..<(dim / 256) {
                let b = base + blk * 144
                let d = Float(Float16(bitPattern: UInt16(b[0]) | UInt16(b[1]) << 8))
                let dmin = Float(Float16(bitPattern: UInt16(b[2]) | UInt16(b[3]) << 8))
                let sc = b + 4, qs = b + 16
                func scaleMin(_ j: Int) -> (Float, Float) {
                    if j < 4 { return (Float(sc[j] & 63), Float(sc[j + 4] & 63)) }
                    return (Float((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)), Float((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)))
                }
                let out = y + blk * 256
                for j in 0..<4 {
                    let (s1, m1) = scaleMin(2 * j), (s2, m2) = scaleMin(2 * j + 1)
                    let d1 = d * s1, mm1 = dmin * m1, d2 = d * s2, mm2 = dmin * m2
                    let q = qs + 32 * j
                    for l in 0..<32 {
                        out[64 * j + l] = d1 * Float(q[l] & 0xF) - mm1
                        out[64 * j + 32 + l] = d2 * Float(q[l] >> 4) - mm2
                    }
                }
            }
        }
    }
}

public let NEG_MASK: Float16 = -10000

/// rotate-half RoPE tables [S, 128] (cos, sin) for positions p0 ..< p0 + n (rows >= n are zero).
func ropeNeox(n: Int, S: Int, theta: Double, p0: Int) -> ([Float16], [Float16]) {
    var c = [Float16](repeating: 0, count: S * 128), s = c
    for i in 0..<n {
        for k in 0..<64 {
            let f = Double(p0 + i) / pow(theta, Double(2 * k) / 128)
            c[i * 128 + k] = Float16(cos(f)); c[i * 128 + 64 + k] = Float16(cos(f))
            s[i * 128 + k] = Float16(sin(f)); s[i * 128 + 64 + k] = Float16(sin(f))
        }
    }
    return (c, s)
}

/// Loads programs one at a time (optionally prefetching ahead on a background queue) and releases them after use,
/// so stages larger than the device's memory can run (iPhone: 7 GB of LUT8 weights on a 6 GB phone).
final class ProgramStream {
    let manifest: StageManifest
    let names: [String]
    let ahead: Int
    let pool: SurfacePool
    let except: Set<String>
    private var slots: [Int: Program] = [:]
    private var errors: [Int: Error] = [:]
    private var pending: Set<Int> = []
    private let lock = NSCondition()
    private let queue = DispatchQueue(label: "qimg.program-loader", qos: .userInitiated)
    let resident: Bool
    var loadSeconds = 0.0
    /// time get() blocked waiting for a load (prefetch not far enough ahead)
    var waitSeconds = 0.0
    var cachedCount = 0

    /// resident: keep everything loaded after first use (enough memory, e.g. a 16 GB Mac).
    init(manifest: StageManifest, names: [String], ahead: Int, resident: Bool, pool: SurfacePool, except: Set<String> = []) {
        self.manifest = manifest; self.names = names; self.ahead = ahead; self.resident = resident
        self.pool = pool; self.except = except
    }

    private func request(_ i: Int) {
        guard i < names.count else { return }
        lock.lock()
        if slots[i] != nil || pending.contains(i) { lock.unlock(); return }
        pending.insert(i)
        lock.unlock()
        queue.async { [self] in
            let t0 = Date()
            var p: Program? = nil
            var err: Error? = nil
            do {
                p = try Program(entry: try manifest.entry(names[i]), dir: manifest.dir)
                p!.bindAll(pool, except: except)
            } catch { err = error }
            lock.lock()
            pending.remove(i)
            if let p { slots[i] = p; if p.loadedFromCache { cachedCount += 1 } }
            if let err { errors[i] = err }
            loadSeconds += Date().timeIntervalSince(t0)
            lock.broadcast()
            lock.unlock()
        }
    }

    /// Program i (waits for it), and schedules the next `ahead` programs.
    func get(_ i: Int) throws -> Program {
        request(i)
        for k in 1...max(1, ahead) { request((i + k) % names.count) }
        lock.lock(); defer { lock.unlock() }
        if slots[i] == nil && errors[i] == nil {
            let t0 = Date()
            while slots[i] == nil && errors[i] == nil { lock.wait() }
            waitSeconds += Date().timeIntervalSince(t0)   // compute stalled on a program load
        }
        if let e = errors[i] { throw e }
        return slots[i]!
    }

    func done(_ i: Int) {
        guard !resident else { return }
        lock.lock(); slots[i] = nil; lock.unlock()
    }

    func preloadAll() throws { for i in 0..<names.count { _ = try get(i) } }
    /// Forget failed loads (and, with `dropLoaded`, loaded programs) so they are loaded again (retry after iOS
    /// suspended the app mid-step).
    func reset(dropLoaded: Bool) {
        lock.lock(); errors.removeAll(); if dropLoaded { slots.removeAll() }; lock.unlock()
    }
    func releaseAll() { lock.lock(); slots.removeAll(); lock.unlock() }
}

/// Qwen3-VL-8B text decoder on the ANE (36 layer programs; the fixed system prompt's K/V are baked in).
public final class TextEncoder {
    let m: StageManifest
    let tok: QwenTokenizer
    let emb: Q4KEmbedding
    public let maxTokens: Int
    let prefixIds: [Int32]
    let theta: Double
    public var shouldCancel: (() -> Bool)? = nil

    public init(dir: URL) throws {
        m = try StageManifest(dir: dir)
        tok = try QwenTokenizer(url: dir.appendingPathComponent("tokenizer.json"))
        let e = m.dict("embed")
        emb = try Q4KEmbedding(url: dir.appendingPathComponent(e["file"] as? String ?? "embed_q4k.bin"),
                               rows: (e["rows"] as? NSNumber)?.intValue ?? 151936,
                               rowBytes: (e["row_bytes"] as? NSNumber)?.intValue ?? 2304, dim: 4096)
        maxTokens = m.int("lp") ?? 256
        prefixIds = m.ints("prefix_ids").map { Int32($0) }
        theta = m.double("rope_theta") ?? 5e6
    }

    public var layerNames: [String] { m.programs.keys.filter { $0.hasPrefix("te_l") }.sorted() }

    /// Token ids of the user part of the T2I template (after the baked system prompt).
    public func userTokens(_ prompt: String) -> [Int32] {
        let p = prompt.isEmpty ? " " : prompt
        var ids = tok.encode("<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n")
        if ids.count > maxTokens { ids = Array(ids.prefix(maxTokens - 5)) + Array(ids.suffix(5)) }
        return ids
    }

    /// Full template ids (system + user) — for checking against the converter's prefix.
    public func templateTokens(_ prompt: String, system: String) -> [Int32] {
        tok.encode("<|im_start|>system\n\(system)<|im_end|>\n<|im_start|>user\n\(prompt)<|im_end|>\n<|im_start|>assistant\n")
    }

    /// Returns [L, 4096] embeddings (fp32 row-major) for the prompt.
    public func encode(_ prompt: String, resident: Bool, progress: ((Int, Int) -> Void)? = nil) throws -> (emb: [Float], L: Int, seconds: Double) {
        let t0 = Date()
        let u = userTokens(prompt)
        let L = u.count, S = maxTokens, P = prefixIds.count, H = 4096
        var h = [Float16](repeating: 0, count: S * H)
        var row = [Float](repeating: 0, count: H)
        for (i, t) in u.enumerated() {
            row.withUnsafeMutableBufferPointer { emb.row(Int(t), into: $0.baseAddress!) }
            for k in 0..<H { h[i * H + k] = Float16(row[k]) }
        }
        let pool = SurfacePool()
        let names = layerNames
        let stream = ProgramStream(manifest: m, names: names, ahead: resident ? 1 : 2, resident: resident, pool: pool)
        let (c, s) = ropeNeox(n: L, S: S, theta: theta, p0: P)
        var mask = [Float16](repeating: 0, count: 4 * S * (P + S))
        for r in 0..<(4 * S) {
            let q = r % S
            for k in (q + 1)..<max(q + 1, S) where k < S { mask[r * (P + S) + P + k] = NEG_MASK }
        }
        var cur = h
        for i in 0..<names.count {
            if shouldCancel?() == true { throw QIError.input("cancelled") }
            let p = try stream.get(i)
            p["p0_prefill", "d_cos"].write(c); p["p0_prefill", "e_sin"].write(s); p["p0_prefill", "j_mask"].write(mask)
            p["p0_prefill", "a_h"].write(cur)
            try p.eval("p0_prefill")
            cur.withUnsafeMutableBufferPointer { p["p0_prefill", "o_h"].read($0.baseAddress!) }
            stream.done(i)
            progress?(i + 1, names.count)
        }
        if !resident { stream.releaseAll() }
        var out = [Float](repeating: 0, count: L * H)
        for i in 0..<(L * H) { out[i] = Float(cur[i]) }
        return (out, L, Date().timeIntervalSince(t0))
    }
}
