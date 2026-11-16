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

// MARK: - Image editing (Qwen-Image-2.1 edit template, vision tokens, M-RoPE, DeepStack, chunked prefill)

public struct EditTokens {
    public let ids: [Int32]          // user part (after the 14 baked system tokens)
    public let visionStart: Int      // index (in ids) of the first <|image_pad|>
    public let V: Int, gh: Int, gw: Int   // vision tokens = merged grid gh x gw (H/32, W/32)
    public var rows: Int { ids.count }
}

extension TextEncoder {
    /// <|im_start|>user\n<image1><|vision_start|>[V x <|image_pad|>]<|vision_end|>{instruction}<|im_end|>\n<|im_start|>assistant\n
    public func editTokens(instruction: String, gh: Int, gw: Int) -> EditTokens {
        let head = tok.encode("<|im_start|>user\n<image1>")
        let V = gh * gw
        let tail = tok.encode((instruction.isEmpty ? " " : instruction) + "<|im_end|>\n<|im_start|>assistant\n")
        let ids = head + [151652] + [Int32](repeating: 151655, count: V) + [151653] + tail
        return EditTokens(ids: ids, visionStart: head.count + 1, V: V, gh: gh, gw: gw)
    }

    /// Interleaved M-RoPE tables (rotate-half layout, [n, 128]) for 3D positions (t, h, w): frequency j uses h if
    /// j%3==1 && j<60, w if j%3==2 && j<60, else t (Qwen3-VL, sections [24, 20, 20]).
    func mropeTables(_ pos: [(Int, Int, Int)], rows: Int) -> ([Float16], [Float16]) {
        var c = [Float16](repeating: 0, count: rows * 128), s = c
        for (i, p) in pos.enumerated() {
            for j in 0..<64 {
                let q = (j % 3 == 1 && j < 60) ? p.1 : (j % 3 == 2 && j < 60) ? p.2 : p.0
                let a = Double(q) * pow(theta, -2.0 * Double(j) / 128.0)
                c[i * 128 + j] = Float16(cos(a)); c[i * 128 + 64 + j] = c[i * 128 + j]
                s[i * 128 + j] = Float16(sin(a)); s[i * 128 + 64 + j] = s[i * 128 + j]
            }
        }
        return (c, s)
    }

    /// Context rows [tokens.rows, 4096] for an edit. vision: [V, 4096] merger output; deepstack: 3 x [V, 4096] added at
    /// the vision rows after layers 0, 1, 2. Uses the p1_chunk procedure (256 rows per eval, earlier rows' K/V as input).
    public func encodeEdit(_ t: EditTokens, vision: [Float], deepstack: [[Float]], resident: Bool,
                           progress: ((Int, Int) -> Void)? = nil) throws -> (ctx: [Float], seconds: Double) {
        let t0 = Date()
        let H = 4096, SC = 256, P = prefixIds.count, n = t.rows
        let nc = (n + SC - 1) / SC
        // input embeddings, vision rows replaced
        var h = [Float16](repeating: 0, count: nc * SC * H)
        var row = [Float](repeating: 0, count: H)
        for (i, id) in t.ids.enumerated() {
            if i >= t.visionStart && i < t.visionStart + t.V {
                let v = i - t.visionStart
                for k in 0..<H { h[i * H + k] = Float16(vision[v * H + k]) }
            } else {
                row.withUnsafeMutableBufferPointer { emb.row(Int(id), into: $0.baseAddress!) }
                for k in 0..<H { h[i * H + k] = Float16(row[k]) }
            }
        }
        // M-RoPE positions (sequence index counts the 14 system tokens)
        var pos: [(Int, Int, Int)] = []
        var p = P
        for i in 0..<n {
            if i == t.visionStart {
                let s0 = p
                for r in 0..<t.gh { for c in 0..<t.gw { pos.append((s0, s0 + r, s0 + c)) } }
                p = s0 + max(t.gh, t.gw)
            }
            if i >= t.visionStart && i < t.visionStart + t.V { continue }
            pos.append((p, p, p)); p += 1
        }
        let (cosT, sinT) = mropeTables(pos, rows: nc * SC)
        let names = layerNames
        guard let e0 = m.programs[names[0]], let pc = e0.procs.first(where: { $0.name == "p1_chunk" }) else {
            throw QIError.badModel("text encoder has no chunked-prefill procedure (rebuild with QIMG_TE_TC)")
        }
        let TC = pc.inputs[1].shape[2], NKV = 8, HD = 128
        guard (nc - 1) * SC <= TC else { throw QIError.input("prompt too long for the edit text encoder (\(n) tokens)") }
        let pool = SurfacePool()
        let stream = ProgramStream(manifest: m, names: names, ahead: resident ? 1 : 2, resident: resident, pool: pool)
        let T = P + TC + SC
        var kc = [Float16](repeating: 0, count: NKV * TC * HD), vc = kc
        var mask = [Float16](repeating: 0, count: 4 * SC * T)
        for (li, _) in names.enumerated() {
            if shouldCancel?() == true { throw QIError.input("cancelled") }
            let pr = try stream.get(li)
            for c in 0..<nc {
                // mask: system keys valid; cache rows < c*SC valid; chunk keys causal
                for r in 0..<(4 * SC) {
                    let q = r % SC
                    for k in 0..<TC { mask[r * T + P + k] = k < c * SC ? 0 : NEG_MASK }
                    for k in 0..<SC { mask[r * T + P + TC + k] = k <= q ? 0 : NEG_MASK }
                }
                h.withUnsafeBufferPointer { pr["p1_chunk", "a_h"].write($0.baseAddress! + c * SC * H) }
                pr["p1_chunk", "b_kc"].write(kc); pr["p1_chunk", "c_vc"].write(vc)
                cosT.withUnsafeBufferPointer { pr["p1_chunk", "d_cos"].write($0.baseAddress! + c * SC * HD) }
                sinT.withUnsafeBufferPointer { pr["p1_chunk", "e_sin"].write($0.baseAddress! + c * SC * HD) }
                pr["p1_chunk", "j_mask"].write(mask)
                try pr.eval("p1_chunk")
                h.withUnsafeMutableBufferPointer { pr["p1_chunk", "o_h"].read($0.baseAddress! + c * SC * H) }
                if c + 1 < nc {
                    let ok = pr["p1_chunk", "o_k"].readArray(), ov = pr["p1_chunk", "o_v"].readArray()
                    for hh in 0..<NKV {
                        for r in 0..<SC {
                            let dst = (hh * TC + c * SC + r) * HD, src = (hh * SC + r) * HD
                            for d in 0..<HD { kc[dst + d] = ok[src + d]; vc[dst + d] = ov[src + d] }
                        }
                    }
                }
            }
            if li < deepstack.count {   // DeepStack: add vision features after layers 0, 1, 2
                let ds = deepstack[li]
                for v in 0..<t.V {
                    let i = t.visionStart + v
                    for k in 0..<H { h[i * H + k] = Float16(Float(h[i * H + k]) + ds[v * H + k]) }
                }
            }
            stream.done(li)
            progress?(li + 1, names.count)
        }
        if !resident { stream.releaseAll() }
        var out = [Float](repeating: 0, count: n * H)
        for i in 0..<(n * H) { out[i] = Float(h[i]) }
        return (out, Date().timeIntervalSince(t0))
    }
}
