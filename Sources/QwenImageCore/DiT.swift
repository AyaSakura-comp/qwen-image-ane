import Foundation

/// Deterministic N(0, 1) samples (SplitMix64 + Box-Muller).
struct GaussianRNG {
    var s: UInt64
    init(seed: UInt64) { s = seed &+ 0x9E37_79B9_7F4A_7C15 }
    mutating func nextU64() -> UInt64 {
        s &+= 0x9E37_79B9_7F4A_7C15
        var z = s
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func uniform() -> Double { (Double(nextU64() >> 11) + 0.5) / Double(1 << 53) }
    mutating func normals(_ n: Int) -> [Float] {
        var out = [Float](repeating: 0, count: n)
        var i = 0
        while i < n {
            let r = sqrt(-2 * log(uniform())), t = 2 * Double.pi * uniform()
            out[i] = Float(r * cos(t)); if i + 1 < n { out[i + 1] = Float(r * sin(t)) }
            i += 2
        }
        return out
    }
}

/// 3-axis RoPE angles (frame, height, width) of Qwen-Image-2.1 for L text tokens followed by an h x w image.
func ditAngles(L: Int, h: Int, w: Int) -> [[Double]] {
    let axes = [16, 56, 56]
    func freqs(_ dim: Int) -> [Double] { (0..<(dim / 2)).map { 1.0 / pow(10000.0, Double(2 * $0) / Double(dim)) } }
    let f = axes.map(freqs)
    var rows: [[Double]] = []
    rows.reserveCapacity(L + h * w)
    func row(_ a: Int, _ b: Int, _ c: Int) -> [Double] {
        f[0].map { Double(a) * $0 } + f[1].map { Double(b) * $0 } + f[2].map { Double(c) * $0 }
    }
    for i in 0..<L { rows.append(row(i, i, i)) }
    for y in -(h - h / 2)..<(h / 2) { for x in -(w - w / 2)..<(w / 2) { rows.append(row(L, y, x)) } }
    return rows
}

/// cos/sin tables [n, 128] in the rotate-half layout used by the converted q/k weights.
func cosSin(_ ang: ArraySlice<[Double]>, rows n: Int) -> ([Float16], [Float16]) {
    var c = [Float16](repeating: 0, count: n * 128), s = c
    for (i, a) in ang.enumerated() {
        for k in 0..<64 {
            c[i * 128 + k] = Float16(cos(a[k])); c[i * 128 + 64 + k] = c[i * 128 + k]
            s[i * 128 + k] = Float16(sin(a[k])); s[i * 128 + 64 + k] = s[i * 128 + k]
        }
    }
    return (c, s)
}

/// Weight-free attention of one query chunk (C rows) against exactly T keys (no mask), compiled at runtime per prompt length.
/// Softmax is spelled out instead of using the fused softmax op (which costs ~3 extra DRAM passes over the [32,C,T] scores):
/// keys are split into KB blocks; per block: s = q k^T, m = rowmax, e = exp(s - m), u = e V, l = e @ ones (row sums on the
/// matmul unit), then an exact online-softmax combine o = sum_b w_b u_b / sum_b w_b l_b with w_b = exp(m_b - max_b m_b).
/// KB = 1 is the plain explicit form. Exact rewrite (cos 0.99999 vs fp32, same as the softmax op).
func attentionMIL(C: Int, T: Int, KB: Int = 1) -> String {
    let hdr = "program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3500.14.1\"}, {\"coremlc-version\", \"3500.32.1\"}})]\n{\n"
    let tb = (0..<KB).map { T / KB + ($0 < T % KB ? 1 : 0) }
    func ty(_ s: [Int]) -> String { "tensor<fp16, [\(s.map(String.init).joined(separator: ", "))]>" }
    var L: [String] = []
    L.append("bool bF = const()[name = string(\"bF\"), val = bool(false)];")
    L.append("bool bT = const()[name = string(\"bT\"), val = bool(true)];")
    L.append("tensor<int32, [1]> ax = const()[name = string(\"ax\"), val = tensor<int32, [1]>([-1])];")
    L.append("fp16 one = const()[name = string(\"one\"), val = fp16(0x1p+0)];")
    L.append("tensor<int32, [4]> pm = const()[name = string(\"pm\"), val = tensor<int32, [4]>([0, 2, 1, 3])];")
    L.append("tensor<int32, [3]> sh = const()[name = string(\"sh\"), val = tensor<int32, [3]>([1, \(C), 4096])];")
    var ks = ["b_k"], vs = ["c_v"]
    if KB > 1 {
        L.append("int32 a2 = const()[name = string(\"a2\"), val = int32(2)];")
        L.append("tensor<int32, [\(KB)]> tb = const()[name = string(\"tb\"), val = tensor<int32, [\(KB)]>([\(tb.map(String.init).joined(separator: ", "))])];")
        ks = (0..<KB).map { "k\($0)" }; vs = (0..<KB).map { "v\($0)" }
        for (nm, src, parts) in [("k", "b_k", ks), ("v", "c_v", vs)] {
            let lhs = zip(parts, tb).map { "\(ty([1, 32, $1, 128])) \($0)" }.joined(separator: ", ")
            L.append("\(lhs) = split(axis = a2, split_sizes = tb, x = \(src))[name = string(\"\(nm)0\")];")
        }
    }
    for i in 0..<KB {
        let t = tb[i]
        L.append("tensor<int32, [4]> os\(i) = const()[name = string(\"os\(i)\"), val = tensor<int32, [4]>([1, 32, \(t), 1])];")
        L.append("\(ty([1, 32, C, t])) s\(i) = matmul(transpose_x = bF, transpose_y = bT, x = a_q, y = \(ks[i]))[name = string(\"s\(i)\")];")
        L.append("\(ty([1, 32, C, 1])) m\(i) = reduce_max(axes = ax, keep_dims = bT, x = s\(i))[name = string(\"m\(i)\")];")
        L.append("\(ty([1, 32, C, t])) d\(i) = sub(x = s\(i), y = m\(i))[name = string(\"d\(i)\")];")
        L.append("\(ty([1, 32, C, t])) e\(i) = exp(x = d\(i))[name = string(\"e\(i)\")];")
        L.append("\(ty([1, 32, C, 128])) u\(i) = matmul(transpose_x = bF, transpose_y = bF, x = e\(i), y = \(vs[i]))[name = string(\"u\(i)\")];")
        L.append("\(ty([1, 32, t, 1])) n\(i) = fill(shape = os\(i), value = one)[name = string(\"n\(i)\")];")
        L.append("\(ty([1, 32, C, 1])) l\(i) = matmul(transpose_x = bF, transpose_y = bF, x = e\(i), y = n\(i))[name = string(\"l\(i)\")];")
    }
    if KB == 1 {
        L.append("\(ty([1, 32, C, 128])) o = real_div(x = u0, y = l0)[name = string(\"o\")];")
    } else {
        let cs = [1, 32, C, KB]
        L.append("int32 a3 = const()[name = string(\"a3\"), val = int32(3)];")
        L.append("bool il = const()[name = string(\"il\"), val = bool(false)];")
        L.append("\(ty(cs)) mc = concat(axis = a3, interleave = il, values = (\((0..<KB).map { "m\($0)" }.joined(separator: ", "))))[name = string(\"mc\")];")
        L.append("\(ty([1, 32, C, 1])) mm = reduce_max(axes = ax, keep_dims = bT, x = mc)[name = string(\"mm\")];")
        L.append("\(ty(cs)) wd = sub(x = mc, y = mm)[name = string(\"wd\")];")
        L.append("\(ty(cs)) w = exp(x = wd)[name = string(\"w\")];")
        L.append("\(ty(cs)) lc = concat(axis = a3, interleave = il, values = (\((0..<KB).map { "l\($0)" }.joined(separator: ", "))))[name = string(\"lc\")];")
        L.append("\(ty(cs)) wl = mul(x = w, y = lc)[name = string(\"wl\")];")
        L.append("\(ty([1, 32, C, 1])) ls = reduce_sum(axes = ax, keep_dims = bT, x = wl)[name = string(\"ls\")];")
        L.append("tensor<int32, [\(KB)]> ones = const()[name = string(\"ones\"), val = tensor<int32, [\(KB)]>([\(Array(repeating: "1", count: KB).joined(separator: ", "))])];")
        let lhs = (0..<KB).map { "\(ty([1, 32, C, 1])) w\($0)" }.joined(separator: ", ")
        L.append("\(lhs) = split(axis = a3, split_sizes = ones, x = w)[name = string(\"w0\")];")
        var acc = "a0"
        L.append("\(ty([1, 32, C, 128])) a0 = mul(x = u0, y = w0)[name = string(\"a0\")];")
        for i in 1..<KB {
            L.append("\(ty([1, 32, C, 128])) p\(i) = mul(x = u\(i), y = w\(i))[name = string(\"p\(i)\")];")
            L.append("\(ty([1, 32, C, 128])) a\(i)x = add(x = \(acc), y = p\(i))[name = string(\"a\(i)x\")];")
            acc = "a\(i)x"
        }
        L.append("\(ty([1, 32, C, 128])) o = real_div(x = \(acc), y = ls)[name = string(\"o\")];")
    }
    L.append("\(ty([1, C, 32, 128])) ot = transpose(perm = pm, x = o)[name = string(\"ot\")];")
    L.append("\(ty([1, C, 4096])) o_o = reshape(shape = sh, x = ot)[name = string(\"o_o\")];")
    return hdr + "    func p0_attn<ios18>(\(ty([1, 32, C, 128])) a_q, \(ty([1, 32, T, 128])) b_k, \(ty([1, 32, T, 128])) c_v) {\n"
        + L.map { "        " + $0 }.joined(separator: "\n") + "\n    } -> (o_o);\n}\n"
}

public struct DiTTimings {
    public var load = 0.0, text = 0.0, denoise = 0.0, perStep: [Double] = []
    /// per-phase seconds inside the image blocks (QIMG_PROFILE=1): qkv, attn, post, copy
    public var phase: [String: Double] = [:]
}
let QIMG_PROFILE = ProcessInfo.processInfo.environment["QIMG_PROFILE"] != nil
@inline(__always) func tick() -> UInt64 { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) }

/// Qwen-Image-2.1 DiT on the ANE: 32 block programs (p0_qkv / p1_post), txt_in / img_in / final, shared attention.
public final class DiTRunner {
    let m: StageManifest
    public let Lp: Int, C: Int
    let sigmas: [Float]
    let mod: [Float], so: [Float]
    let H = 4096, NH = 32, HD = 128
    let pool = SurfacePool()
    let blocks: ProgramStream
    let txtIn: Program, imgIn: Program, final: Program, attnText: Program
    var attnImage: [Int: Program] = [:]
    let runtimeDir: URL
    public var timings = DiTTimings()
    public var shouldCancel: (() -> Bool)? = nil
    /// Called when a denoise step fails (e.g. the ANE request was aborted because iOS suspended the app): block until
    /// it is sensible to retry (app back in the foreground) and return true to redo the step from its start, or false
    /// to give up. Steps are pure functions of the latents at their start, so completed steps are never redone.
    public var waitToRetry: ((Error) -> Bool)? = nil
    public private(set) var retries = 0
    /// Image-block attention on the GPU (ANE/GPU hybrid: qkv/post on the ANE, MPSGraph SDPA on the GPU, overlapped).
    /// Default on when a Metal device exists (macOS 15 / iOS 18); QIMG_GPU_ATTN=0 forces the ANE-only path.
    /// May be switched between runs (e.g. off while an iOS app is in the background without GPU entitlement);
    /// polled per step via `gpuAllowed`, and a failing GPU step is redone on the ANE.
    public var useGPUAttention: Bool
    public var gpuAllowed: (() -> Bool)? = nil
    private var gpuObj: AnyObject? = nil
    public private(set) var gpuName: String? = nil

    /// resident: keep all 32 block programs loaded (Mac); otherwise stream them with `ahead` prefetch (iPhone).
    public init(dir: URL, resident: Bool, ahead: Int = 2, runtimeDir: URL, gpuAttention: Bool = true) throws {
        let env = ProcessInfo.processInfo.environment["QIMG_GPU_ATTN"]
        useGPUAttention = env.map { $0 != "0" } ?? gpuAttention
        m = try StageManifest(dir: dir)
        Lp = m.int("lp") ?? 256; C = m.int("chunk") ?? 128
        sigmas = m.doubles("sigmas").map { Float($0) }
        func f32(_ n: String) throws -> [Float] {
            let d = try Data(contentsOf: dir.appendingPathComponent(n))
            return d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        mod = try f32("mod_table.f32"); so = try f32("scale_out_table.f32")
        self.runtimeDir = runtimeDir
        try FileManager.default.createDirectory(at: runtimeDir, withIntermediateDirectories: true)
        let t0 = Date()
        txtIn = try Program(entry: m.entry("txt_in"), dir: dir)
        imgIn = try Program(entry: m.entry("img_in"), dir: dir)
        final = try Program(entry: m.entry("final"), dir: dir)
        guard let an = m.dict("attn")[String(Lp)] as? String else { throw QIError.badModel("no text attention program") }
        attnText = try Program(entry: m.entry(an), dir: dir)
        for p in [txtIn, imgIn, final, attnText] { p.bindAll(pool) }
        let names = m.programs.keys.filter { $0.hasPrefix("dit_b") }.sorted()
        blocks = ProgramStream(manifest: m, names: names, ahead: ahead, resident: resident, pool: pool)
        if resident { try blocks.preloadAll() }
        timings.load = Date().timeIntervalSince(t0)
    }

    public var blockCount: Int { blocks.names.count }

    /// Image attention over CA = r * C query rows per eval with KB key blocks. 720p bench (one block, 3072 x 3140):
    /// softmax op C=128 96 ms; explicit C=256 KB=1 70 ms; C=512 KB=2 64.5 ms (larger chunks reuse K/V, the
    /// key split keeps each [32,512,1570] score block at the size where the elementwise passes stay fast).
    func imageAttention(T: Int, chunks n: Int) throws -> Program {
        // Query rows per eval: the largest r <= 6 dividing the chunk count (r*C rows; A16/M4 sweet spot 512-768 rows).
        // Key blocks of <= ~2200 keys (A16 sweep, T = 6282: 640 rows x 3 blocks 190 ms vs 128 x 4 239 ms per block).
        let r = [6, 5, 4, 3, 2, 1].first { n % $0 == 0 && $0 * C <= 768 } ?? 1
        let CA = r * C
        var KB = max(r == 1 ? 1 : 2, (T + 2199) / 2200)
        if let e = ProcessInfo.processInfo.environment["QIMG_ATTN_KB"], let k = Int(e) { KB = k }
        return try imageAttention(T: T, rows: CA, KB: KB)
    }
    func imageAttention(T: Int, rows CA: Int, KB: Int) throws -> Program {
        if let p = attnImage[T * 100_000 + CA * 10 + KB] { return p }
        let name = "attn_c\(CA)_t\(T)_kb\(KB)"
        try attentionMIL(C: CA, T: T, KB: KB).write(to: runtimeDir.appendingPathComponent(name + ".mil"), atomically: true, encoding: .utf8)
        let e = ProgramEntry(name: name, mil: name + ".mil", bin: nil, procs: [ProcSpec(name: "p0_attn",
            inputs: [TensorSpec(name: "a_q", shape: [1, NH, CA, HD]), TensorSpec(name: "b_k", shape: [1, NH, T, HD]),
                     TensorSpec(name: "c_v", shape: [1, NH, T, HD])],
            outputs: [TensorSpec(name: "o_o", shape: [1, CA, H])])], weightBytes: 0)
        let p = try Program(entry: e, dir: runtimeDir)
        p.bindAll(pool)
        attnImage[T * 100_000 + CA * 10 + KB] = p
        return p
    }

    func setMod(_ p: Program, row: Int) {
        let r = Array(mod[(row * 4 * H)..<((row + 1) * 4 * H)])
        p["p0_qkv", "f_s1"].write(r[0..<H].map { 1 + $0 })
        p["p1_post", "g_g1"].write(r[H..<(2 * H)].map { tanh($0) })
        p["p1_post", "h_s2"].write(r[(2 * H)..<(3 * H)].map { 1 + $0 })
        p["p1_post", "i_g2"].write(r[(3 * H)..<(4 * H)].map { tanh($0) })
        final["p0_main", "k_so"].write(so[(row * H)..<((row + 1) * H)].map { 1 + $0 })
    }

    /// One block over all rows of x (chunks of C). K/V of the first kvRows rows go to keys/values from row k0.
    func layer(_ p: Program, x: inout [Float16], cos: [Float16], sin: [Float16], attn: Program, k0: Int, kvRows: Int,
               mask: [Float16]?, maskCols: Int) throws {
        let n = x.count / (C * H)
        let KT = attn["p0_attn", "b_k"], VT = attn["p0_attn", "c_v"]
        precondition(KT.contiguous && VT.contiguous)
        let T = KT.spec.shape[2]
        var qs = [Float16](repeating: 0, count: n * NH * C * HD)
        let qkvK = p["p0_qkv", "o0_k"], qkvV = p["p0_qkv", "o1_v"], qkvQ = p["p0_qkv", "o2_q"]
        var tq: UInt64 = 0, ta: UInt64 = 0, tp: UInt64 = 0, tc: UInt64 = 0
        for c in 0..<n {
            var t0 = tick()
            x.withUnsafeBufferPointer { p["p0_qkv", "a_x"].write($0.baseAddress! + c * C * H) }
            cos.withUnsafeBufferPointer { p["p0_qkv", "d_cos"].write($0.baseAddress! + c * C * HD) }
            sin.withUnsafeBufferPointer { p["p0_qkv", "e_sin"].write($0.baseAddress! + c * C * HD) }
            var t1 = tick(); tc += t1 - t0
            try p.eval("p0_qkv")
            t0 = tick(); tq += t0 - t1
            let nr = min(C, kvRows - c * C)
            if nr > 0 {
                for h in 0..<NH {
                    memcpy(KT.f16 + (h * T + k0 + c * C) * HD, qkvK.f16 + h * C * HD, nr * HD * 2)
                    memcpy(VT.f16 + (h * T + k0 + c * C) * HD, qkvV.f16 + h * C * HD, nr * HD * 2)
                }
            }
            qs.withUnsafeMutableBufferPointer { qkvQ.read($0.baseAddress! + c * NH * C * HD) }
            t1 = tick(); tc += t1 - t0
        }
        let AQ = attn["p0_attn", "a_q"], AO = attn["p0_attn", "o_o"]
        let CA = AQ.spec.shape[2], r = CA / C   // query rows per attention eval (r chunks of C)
        precondition(n % r == 0 && (r == 1 || (AQ.contiguous && AO.contiguous)))
        for ca in 0..<(n / r) {
            var t0 = tick()
            if r == 1 {
                qs.withUnsafeBufferPointer { AQ.write($0.baseAddress! + ca * NH * C * HD) }
            } else {
                // qs holds [chunk][head][C][HD]; a_q wants [head][r*C][HD]
                qs.withUnsafeBufferPointer { src in
                    for j in 0..<r { for h in 0..<NH {
                        memcpy(AQ.f16 + (h * CA + j * C) * HD, src.baseAddress! + ((ca * r + j) * NH + h) * C * HD, C * HD * 2)
                    } }
                }
            }
            if let mask { mask.withUnsafeBufferPointer { attn["p0_attn", "j_mask"].write($0.baseAddress! + ca * C * maskCols) } }
            var t1 = tick(); tc += t1 - t0
            try attn.eval("p0_attn")
            t0 = tick(); ta += t0 - t1
            for j in 0..<r {
                let c = ca * r + j
                x.withUnsafeBufferPointer { p["p1_post", "a_x"].write($0.baseAddress! + c * C * H) }
                if r == 1 { p["p1_post", "b_o"].write(AO.f16) } else { p["p1_post", "b_o"].write(AO.f16 + j * C * H) }
                t1 = tick(); tc += t1 - t0
                try p.eval("p1_post")
                t0 = tick(); tp += t0 - t1
                x.withUnsafeMutableBufferPointer { p["p1_post", "o_x"].read($0.baseAddress! + c * C * H) }
                let t2 = tick(); tc += t2 - t0; t0 = t2
            }
        }
        if QIMG_PROFILE && mask == nil {
            for (k, v) in [("qkv", tq), ("attn", ta), ("post", tp), ("copy", tc)] { timings.phase[k, default: 0] += Double(v) / 1e9 }
        }
    }

    /// Denoise: returns latents [S, 64] (row-major h x w tokens).
    public func run(emb: [Float], L Lin: Int, width: Int, height: Int, seed: UInt64,
                    progress: ((String, Double) -> Void)? = nil) throws -> [Float] {
        let L = min(Lin, Lp)
        let hh = height / 16, ww = width / 16, S = hh * ww
        let Sp = (S + C - 1) / C * C, T = L + S
        let ang = ditAngles(L: L, h: hh, w: ww)
        let nb = blockCount
        // ---- text prefix (t = 0 modulation, causal), per-block K/V kept for all steps
        let t1 = Date()
        let (tc, ts) = cosSin(ang[0..<L], rows: Lp)
        var tm = [Float16](repeating: 0, count: Lp * Lp)
        for r in 0..<Lp { for k in 0..<Lp where k > r || k >= L { tm[r * Lp + k] = NEG_MASK } }
        var e16 = [Float16](repeating: 0, count: Lp * H)
        for i in 0..<(L * H) { e16[i] = Float16(emb[i]) }
        txtIn["p0_main", "a_e"].write(e16)
        try txtIn.eval("p0_main")
        var x = txtIn["p0_main", "o_x"].readArray()
        var txtKV: [([Float16], [Float16])] = []
        let KTt = attnText["p0_attn", "b_k"], VTt = attnText["p0_attn", "c_v"]
        for b in 0..<nb {
            if shouldCancel?() == true { throw QIError.input("cancelled") }
            let p = try blocks.get(b)
            if b == 0 { setMod(p, row: 0) }
            try layer(p, x: &x, cos: tc, sin: ts, attn: attnText, k0: 0, kvRows: Lp, mask: tm, maskCols: Lp)
            var k = [Float16](repeating: 0, count: NH * L * HD), v = k
            for h in 0..<NH {
                k.withUnsafeMutableBufferPointer { _ = memcpy($0.baseAddress! + h * L * HD, KTt.f16 + h * Lp * HD, L * HD * 2) }
                v.withUnsafeMutableBufferPointer { _ = memcpy($0.baseAddress! + h * L * HD, VTt.f16 + h * Lp * HD, L * HD * 2) }
            }
            txtKV.append((k, v))
            blocks.done(b)
            progress?("text prefix", 0.03 * Double(b + 1) / Double(nb))   // the prefix is ~3% of the DiT work
        }
        timings.text = Date().timeIntervalSince(t1)
        let (ic, isn) = cosSin(ang[L..<(L + S)], rows: Sp)
        return try denoise(L: L, S: S, ic: ic, isn: isn, txtKV: txtKV, seed: seed, progress: progress)
    }

    /// Image editing (Qwen-Image-2.1): the prefix is the text context with the vision slots replaced by the reference
    /// image's VAE-latent tokens; it runs once with t = 0 (text causal, reference bidirectional inside itself) and its
    /// per-block K/V are cached; then the target is denoised exactly like text-to-image against that prefix.
    /// ctx: text-encoder rows [R, 4096] (user part); vision slots at visionStart ..< visionStart + V (ignored);
    /// ref: normalised reference latents [hr * wr, 64] (hr = refH / 16), with hr * wr == 4 * V.
    public func runEdit(ctx: [Float], rows R: Int, visionStart vs: Int, V: Int, ref: [Float], hr: Int, wr: Int,
                        width: Int, height: Int, seed: UInt64, progress: ((String, Double) -> Void)? = nil) throws -> [Float] {
        let nR = hr * wr, A = vs, B = R - vs - V
        precondition(nR == 4 * V && B >= 0 && A + B <= Lp)
        let Pn = A + nR + B, Pp = (Pn + C - 1) / C * C
        let hh = height / 16, ww = width / 16, S = hh * ww
        let nb = blockCount, t1 = Date()
        // positions (frame, row, col): text (p,p,p); reference image frame p with centred rows/cols, then p += max(hr, wr)
        let ax = [16, 56, 56]
        func freqs(_ d: Int) -> [Double] { (0..<(d / 2)).map { 1.0 / pow(10000.0, Double(2 * $0) / Double(d)) } }
        let f = ax.map(freqs)
        func row(_ a: Int, _ b: Int, _ c: Int) -> [Double] { f[0].map { Double(a) * $0 } + f[1].map { Double(b) * $0 } + f[2].map { Double(c) * $0 } }
        var ang: [[Double]] = []
        var p = 0
        for _ in 0..<A { ang.append(row(p, p, p)); p += 1 }
        for y in -(hr - hr / 2)..<(hr / 2) { for x in -(wr - wr / 2)..<(wr / 2) { ang.append(row(p, y, x)) } }
        p += max(hr, wr)
        for _ in 0..<B { ang.append(row(p, p, p)); p += 1 }
        let tgtFrame = p
        var tang: [[Double]] = []
        for y in -(hh - hh / 2)..<(hh / 2) { for x in -(ww - ww / 2)..<(ww / 2) { tang.append(row(tgtFrame, y, x)) } }
        // prefix embeddings: txt_in on the text rows (row-wise), img_in on the reference latents
        var e16 = [Float16](repeating: 0, count: Lp * H)
        for i in 0..<A { for k in 0..<H { e16[i * H + k] = Float16(ctx[i * H + k]) } }
        for i in 0..<B { for k in 0..<H { e16[(A + i) * H + k] = Float16(ctx[(vs + V + i) * H + k]) } }
        txtIn["p0_main", "a_e"].write(e16)
        try txtIn.eval("p0_main")
        let tx = txtIn["p0_main", "o_x"].readArray()
        var x = [Float16](repeating: 0, count: Pp * H)
        x.withUnsafeMutableBufferPointer { d in tx.withUnsafeBufferPointer { s in
            _ = memcpy(d.baseAddress!, s.baseAddress!, A * H * 2)
            _ = memcpy(d.baseAddress! + (A + nR) * H, s.baseAddress! + A * H, B * H * 2)
        } }
        var refp = [Float16](repeating: 0, count: ((nR + C - 1) / C) * C * 64)
        for j in 0..<(nR * 64) { refp[j] = Float16(ref[j]) }
        for ch in 0..<((nR + C - 1) / C) {
            refp.withUnsafeBufferPointer { imgIn["p0_main", "a_z"].write($0.baseAddress! + ch * C * 64) }
            try imgIn.eval("p0_main")
            let o = imgIn["p0_main", "o_x"].readArray()
            let rows = min(C, nR - ch * C)
            x.withUnsafeMutableBufferPointer { d in o.withUnsafeBufferPointer { s in
                _ = memcpy(d.baseAddress! + (A + ch * C) * H, s.baseAddress!, rows * H * 2)
            } }
        }
        // prefix mask: text causal; reference rows see everything up to the end of the reference
        var pm = [Float16](repeating: NEG_MASK, count: Pp * Pp)
        for r in 0..<Pp {
            let lim = r >= Pn ? 0 : (r >= A && r < A + nR) ? A + nR - 1 : r
            for k in 0...lim { pm[r * Pp + k] = 0 }
        }
        let (pc, ps) = cosSin(ang[0..<Pn], rows: Pp)
        let pa = try prefixAttention(T: Pp)
        let KTp = pa["p0_attn", "b_k"], VTp = pa["p0_attn", "c_v"]
        var kv: [([Float16], [Float16])] = []
        for b in 0..<nb {
            if shouldCancel?() == true { throw QIError.input("cancelled") }
            let pr = try blocks.get(b)
            if b == 0 { setMod(pr, row: 0) }
            try layer(pr, x: &x, cos: pc, sin: ps, attn: pa, k0: 0, kvRows: Pp, mask: pm, maskCols: Pp)
            var k = [Float16](repeating: 0, count: NH * Pn * HD), v = k
            for h in 0..<NH {
                k.withUnsafeMutableBufferPointer { _ = memcpy($0.baseAddress! + h * Pn * HD, KTp.f16 + h * Pp * HD, Pn * HD * 2) }
                v.withUnsafeMutableBufferPointer { _ = memcpy($0.baseAddress! + h * Pn * HD, VTp.f16 + h * Pp * HD, Pn * HD * 2) }
            }
            kv.append((k, v))
            blocks.done(b)
            progress?("reference prefix", 0.10 * Double(b + 1) / Double(nb))
        }
        timings.text = Date().timeIntervalSince(t1)
        let Sp = (S + C - 1) / C * C
        let (ic, isn) = cosSin(tang[0..<S], rows: Sp)
        return try denoise(L: Pn, S: S, ic: ic, isn: isn, txtKV: kv, seed: seed) { s, f in progress?(s, 0.10 + 0.90 * f) }
    }

    /// Masked attention over T prefix keys (query chunk C), compiled at runtime.
    func prefixAttention(T: Int) throws -> Program {
        let name = "attn_c\(C)_t\(T)_mask"
        let hdr = "program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3500.14.1\"}, {\"coremlc-version\", \"3500.32.1\"}})]\n{\n"
        let mil = hdr + """
            func p0_attn<ios18>(tensor<fp16, [1, 32, \(C), 128]> a_q, tensor<fp16, [1, 32, \(T), 128]> b_k, tensor<fp16, [1, 32, \(T), 128]> c_v, tensor<fp16, [1, 1, \(C), \(T)]> j_mask) {
                bool bF = const()[name = string("bF"), val = bool(false)];
                bool bT = const()[name = string("bT"), val = bool(true)];
                int32 ax = const()[name = string("ax"), val = int32(-1)];
                tensor<int32, [4]> pm = const()[name = string("pm"), val = tensor<int32, [4]>([0, 2, 1, 3])];
                tensor<int32, [3]> sh = const()[name = string("sh"), val = tensor<int32, [3]>([1, \(C), 4096])];
                tensor<fp16, [1, 32, \(C), \(T)]> s = matmul(transpose_x = bF, transpose_y = bT, x = a_q, y = b_k)[name = string("s")];
                tensor<fp16, [1, 32, \(C), \(T)]> sm = add(x = s, y = j_mask)[name = string("sm")];
                tensor<fp16, [1, 32, \(C), \(T)]> a = softmax(axis = ax, x = sm)[name = string("a")];
                tensor<fp16, [1, 32, \(C), 128]> o = matmul(transpose_x = bF, transpose_y = bF, x = a, y = c_v)[name = string("o")];
                tensor<fp16, [1, \(C), 32, 128]> ot = transpose(perm = pm, x = o)[name = string("ot")];
                tensor<fp16, [1, \(C), 4096]> o_o = reshape(shape = sh, x = ot)[name = string("o_o")];
            } -> (o_o);
        }

        """
        try mil.write(to: runtimeDir.appendingPathComponent(name + ".mil"), atomically: true, encoding: .utf8)
        let e = ProgramEntry(name: name, mil: name + ".mil", bin: nil, procs: [ProcSpec(name: "p0_attn",
            inputs: [TensorSpec(name: "a_q", shape: [1, NH, C, HD]), TensorSpec(name: "b_k", shape: [1, NH, T, HD]),
                     TensorSpec(name: "c_v", shape: [1, NH, T, HD]), TensorSpec(name: "j_mask", shape: [1, 1, C, T])],
            outputs: [TensorSpec(name: "o_o", shape: [1, C, H])])], weightBytes: 0)
        let pr = try Program(entry: e, dir: runtimeDir)
        pr.bindAll(pool)
        return pr
    }

    /// 8 Euler steps over the fixed Turbo schedule: the target tokens attend to the cached prefix K/V (txtKV, L rows per
    /// block) plus their own. ic/isn: target RoPE tables. Returns latents [S, 64].
    func denoise(L: Int, S: Int, ic: [Float16], isn: [Float16], txtKV: [([Float16], [Float16])], seed: UInt64,
                 progress: ((String, Double) -> Void)?) throws -> [Float] {
        let Sp = (S + C - 1) / C * C, T = L + S, nb = blockCount
        var hybrid: AnyObject? = nil
        if #available(macOS 15.0, iOS 18.0, *), useGPUAttention {
            hybrid = try makeHybrid(n: Sp / C, T: T, L: L, S: S, cos: ic, sin: isn)
        }
        var ai: Program? = nil   // ANE image attention (only built when the ANE path runs)
        var rng = GaussianRNG(seed: seed)
        var lat = rng.normals(S * 64)
        if let nf = ProcessInfo.processInfo.environment["QIMG_NOISE_FILE"],   // tests: start from a given noise [S, 64]
           let d = try? Data(contentsOf: URL(fileURLWithPath: nf)), d.count == S * 64 * 4 {
            lat = d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        let t2 = Date()
        var nsteps = sigmas.count - 1
        if let m = ProcessInfo.processInfo.environment["QIMG_MAX_STEPS"].flatMap({ Int($0) }) { nsteps = min(nsteps, m) }  // timing only
        timings.perStep = []
        for i in 0..<nsteps {
            let tsStart = Date()
            var latp = [Float16](repeating: 0, count: Sp * 64)
            for j in 0..<(S * 64) { latp[j] = Float16(lat[j]) }
            let prog: (Int) -> Void = { (b: Int) in _ = progress?("step \(i + 1)/\(nsteps)", 0.03 + 0.97 * (Double(i) + Double(b + 1) / Double(nb)) / Double(nsteps)) }
            var v: [Float16]? = nil
            if #available(macOS 15.0, iOS 18.0, *), let hb = hybrid as? HybridBuffers, gpuAllowed?() ?? true {
                do {
                    v = try stepHybrid(row: i + 1, latp: latp, hb: hb, txtKV: txtKV, progress: prog)
                } catch QIError.gpu(let msg) {
                    FileHandle.standardError.write("qimg: GPU attention failed (\(msg)); step \(i + 1) redone on the ANE\n".data(using: .utf8)!)
                    hb.gpu.drain()
                    hybrid = nil
                }
            }
            var attempt = 0
            while v == nil {
                do {
                    if ai == nil { ai = try imageAttention(T: T, chunks: Sp / C) }
                    v = try stepANE(row: i + 1, latp: latp, ai: ai!, L: L, S: S, T: T, cos: ic, sin: isn, txtKV: txtKV, progress: prog)
                } catch {
                    if shouldCancel?() == true { throw error }
                    attempt += 1
                    guard attempt <= 5, let w = waitToRetry, w(error) else { throw error }
                    retries += 1
                    blocks.reset(dropLoaded: true)
                }
            }
            let dt = sigmas[i + 1] - sigmas[i]
            for j in 0..<(S * 64) { lat[j] += dt * Float(v![j]) }
            timings.perStep.append(Date().timeIntervalSince(tsStart))
        }
        timings.denoise = Date().timeIntervalSince(t2)
        return lat
    }


    /// One denoise step, ANE only (image attention program `ai`); returns the velocity [Sp, 64].
    func stepANE(row: Int, latp: [Float16], ai: Program, L: Int, S: Int, T: Int, cos ic: [Float16], sin isn: [Float16],
                 txtKV: [([Float16], [Float16])], progress: (Int) -> Void) throws -> [Float16] {
        let Sp = latp.count / 64, nb = blockCount
        let KT = ai["p0_attn", "b_k"], VT = ai["p0_attn", "c_v"]
        var x = [Float16](repeating: 0, count: Sp * H)
        for ch in 0..<(Sp / C) {
            latp.withUnsafeBufferPointer { imgIn["p0_main", "a_z"].write($0.baseAddress! + ch * C * 64) }
            try imgIn.eval("p0_main")
            x.withUnsafeMutableBufferPointer { imgIn["p0_main", "o_x"].read($0.baseAddress! + ch * C * H) }
        }
        for b in 0..<nb {
            if shouldCancel?() == true { throw QIError.input("cancelled") }
            let p = try blocks.get(b)
            if b == 0 { setMod(p, row: row) }
            for h in 0..<NH {
                txtKV[b].0.withUnsafeBufferPointer { _ = memcpy(KT.f16 + h * T * HD, $0.baseAddress! + h * L * HD, L * HD * 2) }
                txtKV[b].1.withUnsafeBufferPointer { _ = memcpy(VT.f16 + h * T * HD, $0.baseAddress! + h * L * HD, L * HD * 2) }
            }
            try layer(p, x: &x, cos: ic, sin: isn, attn: ai, k0: L, kvRows: S, mask: nil, maskCols: 0)
            blocks.done(b)
            progress(b)
        }
        var v = [Float16](repeating: 0, count: Sp * 64)
        for ch in 0..<(Sp / C) {
            x.withUnsafeBufferPointer { final["p0_main", "a_x"].write($0.baseAddress! + ch * C * H) }
            try final.eval("p0_main")
            v.withUnsafeMutableBufferPointer { final["p0_main", "o_v"].read($0.baseAddress! + ch * C * 64) }
        }
        return v
    }

    /// Buffers of the hybrid path for one image size; nil (-> ANE path) when the GPU or a needed layout is missing.
    func makeHybrid(n: Int, T: Int, L: Int, S: Int, cos ic: [Float16], sin isn: [Float16]) throws -> AnyObject? {
        guard #available(macOS 15.0, iOS 18.0, *) else { return nil }
        if gpuObj == nil { gpuObj = GPUAttention(C: C) }
        guard let g = gpuObj as? GPUAttention else { return nil }
        gpuName = g.name
        let p = try blocks.get(0)
        let gpuViews = [p["p0_qkv", "a_x"], p["p0_qkv", "o0_k"], p["p0_qkv", "o1_v"], p["p0_qkv", "o2_q"], p["p1_post", "a_x"],
                        p["p1_post", "b_o"], p["p1_post", "o_x"], imgIn["p0_main", "o_x"], final["p0_main", "a_x"]]
        if let bad = gpuViews.first(where: { !$0.contiguous }) {
            FileHandle.standardError.write("qimg: \(bad.spec.name) has a padded ANE layout; GPU attention off\n".data(using: .utf8)!)
            return nil
        }
        let hb = try HybridBuffers(gpu: g, n: n, C: C, T: T, L: L, S: S, cosView: p["p0_qkv", "d_cos"], sinView: p["p0_qkv", "e_sin"])
        for c in 0..<n {
            ic.withUnsafeBufferPointer { ANEView(rebasing: p["p0_qkv", "d_cos"], to: hb.CS[c].ptr).write($0.baseAddress! + c * C * HD) }
            isn.withUnsafeBufferPointer { ANEView(rebasing: p["p0_qkv", "e_sin"], to: hb.SN[c].ptr).write($0.baseAddress! + c * C * HD) }
        }
        if hb.aneChunks > 0 {
            let ai = try imageAttention(T: T, rows: 4 * C, KB: 2)
            guard ai["p0_attn", "a_q"].contiguous, ai["p0_attn", "o_o"].contiguous, ai["p0_attn", "b_k"].contiguous else {
                FileHandle.standardError.write("qimg: padded ANE attention layout; GPU attention off\n".data(using: .utf8)!)
                return nil
            }
            hb.aneAttn = ai
        }
        g.prepare(T: T, groups: hb.groups)
        return hb
    }

    /// One denoise step of the ANE/GPU hybrid. Per block b: the ANE waits for the GPU attention of chunk c, runs
    /// p1_post(b, c) and right away p0_qkv(b+1, c); the GPU copies that chunk's K/V into the next block's K/V buffer
    /// (double-buffered) and, once the ANE finished block b, runs all attention chunks of block b+1 while the ANE
    /// works through post/qkv. x, q, k, v and the attention output stay in per-chunk IOSurfaces (no CPU copies).
    @available(macOS 15.0, iOS 18.0, *)
    func stepHybrid(row: Int, latp: [Float16], hb: HybridBuffers, txtKV: [([Float16], [Float16])],
                    progress: (Int) -> Void) throws -> [Float16] {
        let g = hb.gpu, n = hb.n, T = hb.T, L = hb.L, S = hb.S, nb = blockCount, key = "h\(hb.id)"
        var tq: UInt64 = 0, ta: UInt64 = 0, tp: UInt64 = 0, tc: UInt64 = 0, tn: UInt64 = 0
        let c0 = n - hb.aneChunks   // chunks c0..<n: attention on the ANE (4 per eval), the rest on the GPU
        for c in 0..<n {
            latp.withUnsafeBufferPointer { imgIn["p0_main", "a_z"].write($0.baseAddress! + c * C * 64) }
            let r = try imgIn.cachedRequest("\(key)/in/\(c)") { try imgIn.request("p0_main", outputs: ["o_x": hb.X[0][c].surf]) }
            try imgIn.eval(request: r, "p0_main")
        }
        func qkv(_ p: Program, _ s: Int, _ c: Int) throws {
            let r = try p.cachedRequest("\(key)/q\(s)/\(c)") {
                try p.request("p0_qkv", inputs: ["a_x": hb.X[s][c].surf, "d_cos": hb.CS[c].surf, "e_sin": hb.SN[c].surf],
                              outputs: ["o0_k": hb.KC[c].surf, "o1_v": hb.VC[c].surf, "o2_q": hb.QC[c].surf])
            }
            let t0 = tick(); try p.eval(request: r, "p0_qkv"); tq += tick() - t0
        }
        func post(_ p: Program, _ s: Int, _ c: Int) throws {
            let r = try p.cachedRequest("\(key)/p\(s)/\(c)") {
                try p.request("p1_post", inputs: ["a_x": hb.X[s][c].surf, "b_o": hb.OC[c].surf], outputs: ["o_x": hb.X[1 - s][c].surf])
            }
            let t0 = tick(); try p.eval(request: r, "p1_post"); tp += tick() - t0
        }
        func putText(_ b: Int) {   // text K/V rows 0..<L of block b (the buffer's previous user, block b-2, is done)
            let t0 = tick()
            let kd = hb.KV[b & 1][0].f16, vd = hb.KV[b & 1][1].f16
            for h in 0..<NH {
                txtKV[b].0.withUnsafeBufferPointer { _ = memcpy(kd + h * T * HD, $0.baseAddress! + h * L * HD, L * HD * 2) }
                txtKV[b].1.withUnsafeBufferPointer { _ = memcpy(vd + h * T * HD, $0.baseAddress! + h * L * HD, L * HD * 2) }
            }
            tc += tick() - t0
        }
        func gather(_ b: Int, _ c: Int) {
            g.gather(kc: hb.KC[c], vc: hb.VC[c], kd: hb.KV[b & 1][0], vd: hb.KV[b & 1][1], T: T, row0: L + c * C, nr: min(C, S - c * C))
        }
        func aneAttend(_ b: Int, _ c: Int) throws {   // chunks c..<c+4 on the ANE (K/V gathers are complete: an
            let ai = hb.aneAttn!                           // earlier GPU chunk, queued after them, was waited for)
            let t0 = tick()
            let AQ = ai["p0_attn", "a_q"].f16, AO = ai["p0_attn", "o_o"].f16, CA = 4 * C
            for j in 0..<4 { for h in 0..<NH { memcpy(AQ + (h * CA + j * C) * HD, hb.QC[c + j].f16 + h * C * HD, C * HD * 2) } }
            let r = try ai.cachedRequest("\(key)/a\(b & 1)") {
                try ai.request("p0_attn", inputs: ["b_k": hb.KV[b & 1][0].surf, "c_v": hb.KV[b & 1][1].surf])
            }
            try ai.eval(request: r, "p0_attn")
            for j in 0..<4 { memcpy(hb.OC[c + j].ptr, AO + j * C * H, C * H * 2) }
            tn += tick() - t0
        }
        func attend(_ b: Int) -> [UInt64] {   // event value per GPU chunk (chunks of one group share it)
            var ev: [UInt64] = [], c = 0
            for G in hb.groups {
                let e = g.attention(q: Array(hb.QC[c..<(c + G)]), k: hb.KV[b & 1][0], v: hb.KV[b & 1][1], o: Array(hb.OC[c..<(c + G)]), T: T)
                ev += Array(repeating: e, count: G); c += G
            }
            return ev
        }
        var p = try blocks.get(0)
        setMod(p, row: row)
        putText(0)
        for c in 0..<n { try qkv(p, 0, c); gather(0, c) }
        var ev = attend(0)
        for b in 0..<nb {
            if shouldCancel?() == true { g.drain(); throw QIError.input("cancelled") }
            let pn: Program? = b + 1 < nb ? try blocks.get(b + 1) : nil
            if pn != nil { putText(b + 1) }
            let s = b & 1
            for c in 0..<n {
                if c < c0 {
                    let t0 = tick(); try g.wait(ev[c]); ta += tick() - t0
                } else if (c - c0) % 4 == 0 {
                    try aneAttend(b, c)
                }
                try post(p, s, c)
                if let pn { try qkv(pn, 1 - s, c); gather(b + 1, c) }
            }
            if pn != nil { ev = attend(b + 1) }
            blocks.done(b)
            if let pn { p = pn }
            progress(b)
        }
        var v = [Float16](repeating: 0, count: n * C * 64)
        for c in 0..<n {
            let r = try final.cachedRequest("\(key)/out/\(c)") { try final.request("p0_main", inputs: ["a_x": hb.X[nb & 1][c].surf]) }
            try final.eval(request: r, "p0_main")
            v.withUnsafeMutableBufferPointer { final["p0_main", "o_v"].read($0.baseAddress! + c * C * 64) }
        }
        if QIMG_PROFILE {
            for (k, v) in [("qkv", tq), ("attn", ta), ("post", tp), ("copy", tc), ("attn_ane", tn)] { timings.phase[k, default: 0] += Double(v) / 1e9 }
            let (gs, es) = g.takeStats()
            timings.phase["gpu_busy", default: 0] += gs; timings.phase["gpu_encode", default: 0] += es
        }
        return v
    }

    public var blockLoadSeconds: Double { blocks.loadSeconds }
    public var blockWaitSeconds: Double { blocks.waitSeconds }
    public func release() { blocks.releaseAll(); attnImage.removeAll() }
}

/// Per-chunk IOSurface/MTLBuffer set of the hybrid path for one image size (n chunks of C rows, T keys).
@available(macOS 15.0, iOS 18.0, *)
final class HybridBuffers {
    static var counter = 0
    let id: Int
    let gpu: GPUAttention
    let n: Int, T: Int, L: Int, S: Int
    let X: [[SharedSurface]]                 // [2][n] block input/output ping-pong (x stays in surfaces all step)
    let CS: [SharedSurface], SN: [SharedSurface]
    let KC: [SharedSurface], VC: [SharedSurface], QC: [SharedSurface], OC: [SharedSurface]
    let KV: [[SharedSurface]]                // [2][k, v] attention K/V [32][T][128], double-buffered across blocks
    /// GPU attention dispatch sizes in chunks: the first chunk alone (the ANE waits on it at every block start),
    /// then groups of QIMG_GPU_GROUP chunks (default 1: on the M4 larger groups lengthen the ANE waits more than the saved K/V traffic helps).
    let groups: [Int]
    /// Trailing chunks whose attention runs on the ANE (multiple of 4) when the GPU alone would be the bottleneck
    /// (long sequences: GPU SDPA cost grows with T and slows down next to the ANE). QIMG_ANE_ATTN_CHUNKS overrides.
    let aneChunks: Int
    var aneAttn: Program? = nil

    init(gpu: GPUAttention, n: Int, C: Int, T: Int, L: Int, S: Int, cosView: ANEView, sinView: ANEView) throws {
        HybridBuffers.counter += 1
        id = HybridBuffers.counter
        self.gpu = gpu; self.n = n; self.T = T; self.L = L; self.S = S
        let dev = gpu.device
        func mk(_ bytes: Int) throws -> SharedSurface {
            guard let s = SharedSurface(bytes: bytes, device: dev) else { throw QIError.gpu("cannot wrap an IOSurface as MTLBuffer") }
            return s
        }
        func list(_ bytes: Int) throws -> [SharedSurface] { try (0..<n).map { _ in try mk(bytes) } }
        let xb = C * 4096 * 2, hb = 32 * C * 128 * 2, kvb = 32 * T * 128 * 2
        X = [try list(xb), try list(xb)]
        CS = try list(cosView.storageBytes); SN = try list(sinView.storageBytes)
        KC = try list(hb); VC = try list(hb); QC = try list(hb); OC = try list(xb)
        KV = [[try mk(kvb), try mk(kvb)], [try mk(kvb), try mk(kvb)]]
        let env = ProcessInfo.processInfo.environment
        // balance A = n (g - l) / (g + a), M4 numbers measured while both units run: GPU ~1.55e-3*T ms per chunk,
        // ANE qkv+post ~5 ms per chunk, ANE attention ~1.2e-3*T ms per chunk plus the extra GPU slowdown it causes
        // (shared DRAM bandwidth) ~1.4e-3*T. 720p (T 3140): 0; 1080p (T 7016, 55 chunks): 8 (sweep: A 0/4/8/12/16/24
        // -> 20.3/18.2/19.1/18.4/19.7/20.8 s/step).
        let g = 1.55e-3 * Double(T), l = 5.0, a = 2.6e-3 * Double(T)
        let est = Int(Double(n) * max(0, g - l) / (g + a) / 4) * 4
        let A = min(Int(env["QIMG_ANE_ATTN_CHUNKS"] ?? "").map { $0 / 4 * 4 } ?? est, (n - 1) / 4 * 4)
        aneChunks = max(0, A)
        let G = max(1, Int(env["QIMG_GPU_GROUP"] ?? "") ?? 1)
        var gs = [1], left = n - aneChunks - 1
        while left > 0 { gs.append(min(G, left)); left -= min(G, left) }
        groups = gs
    }
}
