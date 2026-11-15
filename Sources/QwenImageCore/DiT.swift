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

    /// resident: keep all 32 block programs loaded (Mac); otherwise stream them with `ahead` prefetch (iPhone).
    public init(dir: URL, resident: Bool, ahead: Int = 2, runtimeDir: URL) throws {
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
        let (CA, KB) = n % 4 == 0 ? (4 * C, 2) : n % 2 == 0 ? (2 * C, 1) : (C, 1)
        if let p = attnImage[T * 100_000 + CA] { return p }
        let name = "attn_c\(CA)_t\(T)_kb\(KB)"
        try attentionMIL(C: CA, T: T, KB: KB).write(to: runtimeDir.appendingPathComponent(name + ".mil"), atomically: true, encoding: .utf8)
        let e = ProgramEntry(name: name, mil: name + ".mil", bin: nil, procs: [ProcSpec(name: "p0_attn",
            inputs: [TensorSpec(name: "a_q", shape: [1, NH, CA, HD]), TensorSpec(name: "b_k", shape: [1, NH, T, HD]),
                     TensorSpec(name: "c_v", shape: [1, NH, T, HD])],
            outputs: [TensorSpec(name: "o_o", shape: [1, CA, H])])], weightBytes: 0)
        let p = try Program(entry: e, dir: runtimeDir)
        p.bindAll(pool)
        attnImage[T * 100_000 + CA] = p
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
            progress?("text prefix", Double(b + 1) / Double(nb))
        }
        timings.text = Date().timeIntervalSince(t1)
        // ---- 8 Euler steps over the fixed Turbo schedule
        let ai = try imageAttention(T: T, chunks: Sp / C)
        let KT = ai["p0_attn", "b_k"], VT = ai["p0_attn", "c_v"]
        let (ic, isn) = cosSin(ang[L..<(L + S)], rows: Sp)
        var rng = GaussianRNG(seed: seed)
        var lat = rng.normals(S * 64)
        let t2 = Date()
        let nsteps = sigmas.count - 1
        timings.perStep = []
        for i in 0..<nsteps {
            let tsStart = Date()
            var latp = [Float16](repeating: 0, count: Sp * 64)
            for j in 0..<(S * 64) { latp[j] = Float16(lat[j]) }
            x = [Float16](repeating: 0, count: Sp * H)
            for ch in 0..<(Sp / C) {
                latp.withUnsafeBufferPointer { imgIn["p0_main", "a_z"].write($0.baseAddress! + ch * C * 64) }
                try imgIn.eval("p0_main")
                x.withUnsafeMutableBufferPointer { imgIn["p0_main", "o_x"].read($0.baseAddress! + ch * C * H) }
            }
            for b in 0..<nb {
                if shouldCancel?() == true { throw QIError.input("cancelled") }
                let p = try blocks.get(b)
                if b == 0 { setMod(p, row: i + 1) }
                for h in 0..<NH {
                    txtKV[b].0.withUnsafeBufferPointer { _ = memcpy(KT.f16 + h * T * HD, $0.baseAddress! + h * L * HD, L * HD * 2) }
                    txtKV[b].1.withUnsafeBufferPointer { _ = memcpy(VT.f16 + h * T * HD, $0.baseAddress! + h * L * HD, L * HD * 2) }
                }
                try layer(p, x: &x, cos: ic, sin: isn, attn: ai, k0: L, kvRows: S, mask: nil, maskCols: 0)
                blocks.done(b)
                progress?("step \(i + 1)/\(nsteps)", (Double(i) + Double(b + 1) / Double(nb)) / Double(nsteps))
            }
            var v = [Float16](repeating: 0, count: Sp * 64)
            for ch in 0..<(Sp / C) {
                x.withUnsafeBufferPointer { final["p0_main", "a_x"].write($0.baseAddress! + ch * C * H) }
                try final.eval("p0_main")
                v.withUnsafeMutableBufferPointer { final["p0_main", "o_v"].read($0.baseAddress! + ch * C * 64) }
            }
            let dt = sigmas[i + 1] - sigmas[i]
            for j in 0..<(S * 64) { lat[j] += dt * Float(v[j]) }
            timings.perStep.append(Date().timeIntervalSince(tsStart))
        }
        timings.denoise = Date().timeIntervalSince(t2)
        return lat
    }

    public var blockLoadSeconds: Double { blocks.loadSeconds }
    public func release() { blocks.releaseAll(); attnImage.removeAll() }
}
