import Foundation
import CoreGraphics

/// Weight-free vision attention: CA query rows (pre-scaled by 1/sqrt(hd)) against T keys, explicit softmax with the
/// keys split in KB blocks combined flash-style (fewer fp16 accumulations per block: KB 4 at T 3128 is 7x more
/// accurate than KB 1 at the same speed). Text identical to Tools/qimg/convert_vision.py attention_mil (vw=None), so
/// both share aned's compile cache. M4, T 3128, CA 256, KB 4: 37 ms per layer (~1.2 TFLOPS; hd 72 and 16 heads make
/// the exp/max passes relatively heavy; a ones-column in V instead of e@ones was slower, 40.6 ms).
func visionAttentionMIL(C: Int, T: Int, KB: Int, NH: Int = 16, HD: Int = 72) -> String {
    let hdr = "program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3500.14.1\"}, {\"coremlc-version\", \"3500.32.1\"}})]\n{\n"
    let tb = (0..<KB).map { T / KB + ($0 < T % KB ? 1 : 0) }
    func ty(_ s: [Int]) -> String { "tensor<fp16, [\(s.map(String.init).joined(separator: ", "))]>" }
    var L: [String] = []
    L.append("bool bF = const()[name = string(\"bF\"), val = bool(false)];")
    L.append("bool bT = const()[name = string(\"bT\"), val = bool(true)];")
    L.append("tensor<int32, [1]> ax = const()[name = string(\"ax\"), val = tensor<int32, [1]>([-1])];")
    L.append("fp16 one = const()[name = string(\"one\"), val = fp16(0x1p+0)];")
    L.append("tensor<int32, [4]> pm = const()[name = string(\"pm\"), val = tensor<int32, [4]>([0, 2, 1, 3])];")
    L.append("tensor<int32, [3]> sh = const()[name = string(\"sh\"), val = tensor<int32, [3]>([1, \(C), \(NH * HD)])];")
    var ks = ["b_k"], vs = ["c_v"]
    if KB > 1 {
        L.append("int32 a2 = const()[name = string(\"a2\"), val = int32(2)];")
        L.append("tensor<int32, [\(KB)]> tb = const()[name = string(\"tb\"), val = tensor<int32, [\(KB)]>([\(tb.map(String.init).joined(separator: ", "))])];")
        ks = (0..<KB).map { "k\($0)" }; vs = (0..<KB).map { "v\($0)" }
        for (nm, src, parts) in [("k", "b_k", ks), ("v", "c_v", vs)] {
            let lhs = zip(parts, tb).map { "\(ty([1, NH, $1, HD])) \($0)" }.joined(separator: ", ")
            L.append("\(lhs) = split(axis = a2, split_sizes = tb, x = \(src))[name = string(\"\(nm)0\")];")
        }
    }
    for i in 0..<KB {
        let t = tb[i]
        L.append("\(ty([1, NH, C, t])) s\(i) = matmul(transpose_x = bF, transpose_y = bT, x = a_q, y = \(ks[i]))[name = string(\"s\(i)\")];")
        L.append("\(ty([1, NH, C, 1])) m\(i) = reduce_max(axes = ax, keep_dims = bT, x = s\(i))[name = string(\"m\(i)\")];")
        L.append("\(ty([1, NH, C, t])) d\(i) = sub(x = s\(i), y = m\(i))[name = string(\"d\(i)\")];")
        L.append("\(ty([1, NH, C, t])) e\(i) = exp(x = d\(i))[name = string(\"e\(i)\")];")
        L.append("\(ty([1, NH, C, HD])) u\(i) = matmul(transpose_x = bF, transpose_y = bF, x = e\(i), y = \(vs[i]))[name = string(\"u\(i)\")];")
        L.append("tensor<int32, [4]> os\(i) = const()[name = string(\"os\(i)\"), val = tensor<int32, [4]>([1, \(NH), \(t), 1])];")
        L.append("\(ty([1, NH, t, 1])) n\(i) = fill(shape = os\(i), value = one)[name = string(\"n\(i)\")];")
        L.append("\(ty([1, NH, C, 1])) l\(i) = matmul(transpose_x = bF, transpose_y = bF, x = e\(i), y = n\(i))[name = string(\"l\(i)\")];")
    }
    if KB == 1 {
        L.append("\(ty([1, NH, C, HD])) o = real_div(x = u0, y = l0)[name = string(\"o\")];")
    } else {
        let cs = [1, NH, C, KB]
        L.append("int32 a3 = const()[name = string(\"a3\"), val = int32(3)];")
        L.append("bool il = const()[name = string(\"il\"), val = bool(false)];")
        L.append("\(ty(cs)) mc = concat(axis = a3, interleave = il, values = (\((0..<KB).map { "m\($0)" }.joined(separator: ", "))))[name = string(\"mc\")];")
        L.append("\(ty([1, NH, C, 1])) mm = reduce_max(axes = ax, keep_dims = bT, x = mc)[name = string(\"mm\")];")
        L.append("\(ty(cs)) wd = sub(x = mc, y = mm)[name = string(\"wd\")];")
        L.append("\(ty(cs)) w = exp(x = wd)[name = string(\"w\")];")
        L.append("tensor<int32, [\(KB)]> ones = const()[name = string(\"ones\"), val = tensor<int32, [\(KB)]>([\(Array(repeating: "1", count: KB).joined(separator: ", "))])];")
        let lhs = (0..<KB).map { "\(ty([1, NH, C, 1])) w\($0)" }.joined(separator: ", ")
        L.append("\(lhs) = split(axis = a3, split_sizes = ones, x = w)[name = string(\"w0\")];")
        L.append("\(ty(cs)) lc = concat(axis = a3, interleave = il, values = (\((0..<KB).map { "l\($0)" }.joined(separator: ", "))))[name = string(\"lc\")];")
        L.append("\(ty(cs)) wl = mul(x = w, y = lc)[name = string(\"wl\")];")
        L.append("\(ty([1, NH, C, 1])) ls = reduce_sum(axes = ax, keep_dims = bT, x = wl)[name = string(\"ls\")];")
        L.append("\(ty([1, NH, C, HD])) a0 = mul(x = u0, y = w0)[name = string(\"a0\")];")
        var acc = "a0"
        for i in 1..<KB {
            L.append("\(ty([1, NH, C, HD])) p\(i) = mul(x = u\(i), y = w\(i))[name = string(\"p\(i)\")];")
            L.append("\(ty([1, NH, C, HD])) a\(i)x = add(x = \(acc), y = p\(i))[name = string(\"a\(i)x\")];")
            acc = "a\(i)x"
        }
        L.append("\(ty([1, NH, C, HD])) o = real_div(x = \(acc), y = ls)[name = string(\"o\")];")
    }
    L.append("\(ty([1, C, NH, HD])) ot = transpose(perm = pm, x = o)[name = string(\"ot\")];")
    L.append("\(ty([1, C, NH * HD])) o_o = reshape(shape = sh, x = ot)[name = string(\"o_o\")];")
    return hdr + "    func p0_attn<ios18>(\(ty([1, NH, C, HD])) a_q, \(ty([1, NH, T, HD])) b_k, \(ty([1, NH, T, HD])) c_v) {\n"
        + L.map { "        " + $0 }.joined(separator: "\n") + "\n    } -> (o_o);\n}\n"
}

/// Qwen3-VL-8B vision encoder (mmproj) on the ANE: RGB image -> LLM image embeddings + 3 DeepStack feature sets.
/// Pack: Tools/qimg/convert_vision.py (manifest kind "vision"): vis_embed, vis_l00..26 (p0_qkv / p1_post), vis_dsNN
/// (DeepStack mergers after blocks 8/16/24), vis_merger, pos_embed.f32; attention is compiled at run time per token
/// count. Sequence rows are in 2x2 merge-block order, so every 4 rows become one LLM token.
public final class VisionEncoder {
    public struct Output {
        /// [tokens, 4096] row-major: image embeddings that replace the <|image_pad|> tokens.
        public let embeds: [Float]
        /// 3 x [tokens, 4096]: added to the LLM hidden state after decoder layers 0, 1, 2 at the image positions.
        public let deepstack: [[Float]]
        public let tokens: Int
        /// patch grid (rows, cols) of 16-px patches; the LLM's image grid is (gridH / 2, gridW / 2).
        public let gridH: Int, gridW: Int
        public var timings: [String: Double]
    }

    let m: StageManifest
    public let C: Int, D: Int, NH: Int, HD: Int, OUT: Int, NL: Int, patch: Int, grid: Int
    let deepstack: [Int]
    let theta: Double
    let posTable: Data
    let runtimeDir: URL
    let pool = SurfacePool()
    let stream: ProgramStream
    let names: [String]
    var attn: [String: Program] = [:]
    /// query rows per attention eval and key blocks (env QIMG_VIS_ATTN="rows,kb")
    public var attnRows: Int, keyBlocks: Int
    public var shouldCancel: (() -> Bool)? = nil

    /// resident: keep all 32 programs loaded (~0.6 GB LUT8 / 1.2 GB fp16); otherwise stream with prefetch.
    public init(dir: URL, runtimeDir: URL, resident: Bool = true, ahead: Int = 2) throws {
        m = try StageManifest(dir: dir)
        guard (m.raw["kind"] as? String) == "vision" else { throw QIError.badModel("\(dir.lastPathComponent) is not a vision pack") }
        C = m.int("chunk") ?? 256; D = m.int("hidden") ?? 1152; NH = m.int("heads") ?? 16; HD = m.int("head_dim") ?? 72
        OUT = m.int("out_dim") ?? 4096; NL = m.int("layers") ?? 27; patch = m.int("patch") ?? 16; grid = m.int("pos_grid") ?? 48
        deepstack = m.ints("deepstack")
        theta = m.double("rope_theta") ?? 10000
        let pe = m.dict("pos_embed")
        posTable = try Data(contentsOf: dir.appendingPathComponent(pe["file"] as? String ?? "pos_embed.f32"), options: .alwaysMapped)
        guard posTable.count == grid * grid * D * 4 else { throw QIError.badModel("pos_embed.f32 has \(posTable.count) bytes") }
        self.runtimeDir = runtimeDir
        try FileManager.default.createDirectory(at: runtimeDir, withIntermediateDirectories: true)
        var order = ["vis_embed"]
        for i in 0..<NL {
            order.append(String(format: "vis_l%02d", i))
            if deepstack.contains(i) { order.append(String(format: "vis_ds%02d", i)) }
        }
        order.append("vis_merger")
        names = order
        stream = ProgramStream(manifest: m, names: order, ahead: ahead, resident: resident, pool: pool)
        let env = ProcessInfo.processInfo.environment["QIMG_VIS_ATTN"]?.split(separator: ",").compactMap { Int($0) } ?? []
        attnRows = env.count > 0 ? env[0] : 256
        keyBlocks = env.count > 1 ? env[1] : 4
        if resident { try stream.preloadAll() }
    }

    /// Qwen2/3-VL processor rule: sides rounded to multiples of 32, area kept in [minPixels, maxPixels].
    public static func smartResize(width w: Int, height h: Int, factor: Int = 32, minPixels: Int = 65536,
                                   maxPixels: Int = 16_777_216) -> (width: Int, height: Int) {
        var hb = max(factor, Int((Double(h) / Double(factor)).rounded()) * factor)
        var wb = max(factor, Int((Double(w) / Double(factor)).rounded()) * factor)
        if hb * wb > maxPixels {
            let beta = (Double(h * w) / Double(maxPixels)).squareRoot()
            hb = max(factor, Int(floor(Double(h) / beta / Double(factor))) * factor)
            wb = max(factor, Int(floor(Double(w) / beta / Double(factor))) * factor)
        } else if hb * wb < minPixels {
            let beta = (Double(minPixels) / Double(h * w)).squareRoot()
            hb = Int(ceil(Double(h) * beta / Double(factor))) * factor
            wb = Int(ceil(Double(w) * beta / Double(factor))) * factor
        }
        return (wb, hb)
    }

    /// LLM image tokens for an image of this size (both sides multiples of 32).
    public static func tokenCount(width: Int, height: Int) -> Int { (width / 32) * (height / 32) }

    /// Draw `image` into an RGB float buffer [height, width, 3] in [0, 1] (high-quality resampling).
    public static func rgb(_ image: CGImage, width: Int, height: Int) -> [Float] {
        var px = [UInt8](repeating: 0, count: width * height * 4)
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        px.withUnsafeMutableBytes { buf in
            let ctx = CGContext(data: buf.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                                space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
            ctx.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)   // transparent pixels composite over white (as sd.cpp)
            ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
            ctx.interpolationQuality = .high
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        }
        var out = [Float](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) { for c in 0..<3 { out[i * 3 + c] = Float(px[i * 4 + c]) / 255 } }
        return out
    }

    public func encode(image: CGImage, width: Int, height: Int) throws -> Output {
        try encode(rgb: VisionEncoder.rgb(image, width: width, height: height), width: width, height: height)
    }

    func attention(T: Int) throws -> Program {
        let CA = attnRows, KB = min(keyBlocks, max(1, T / 64))
        let name = "vattn_c\(CA)_t\(T)_kb\(KB)"
        if let p = attn[name] { return p }
        try visionAttentionMIL(C: CA, T: T, KB: KB, NH: NH, HD: HD).write(to: runtimeDir.appendingPathComponent(name + ".mil"),
                                                                        atomically: true, encoding: .utf8)
        let e = ProgramEntry(name: name, mil: name + ".mil", bin: nil, procs: [ProcSpec(name: "p0_attn",
            inputs: [TensorSpec(name: "a_q", shape: [1, NH, CA, HD]), TensorSpec(name: "b_k", shape: [1, NH, T, HD]),
                     TensorSpec(name: "c_v", shape: [1, NH, T, HD])],
            outputs: [TensorSpec(name: "o_o", shape: [1, CA, D])])], weightBytes: 0)
        let p = try Program(entry: e, dir: runtimeDir)
        attn[name] = p
        return p
    }

    /// rgb: [height, width, 3] in [0, 1]; width and height multiples of 32.
    public func encode(rgb: [Float], width: Int, height: Int) throws -> Output {
        guard width % (2 * patch) == 0, height % (2 * patch) == 0, rgb.count == width * height * 3 else {
            throw QIError.input("vision: image must be RGB with sides multiple of \(2 * patch) (got \(width)x\(height))")
        }
        let t0 = Date()
        var tm: [String: Double] = [:]
        let gh = height / patch, gw = width / patch, N = gh * gw
        let Np = (N + C - 1) / C * C
        let CA = attnRows, Na = (N + CA - 1) / CA * CA
        let PD = 3 * patch * patch
        // sequence position -> (row, col) in 2x2 merge-block order
        var rowOf = [Int](repeating: 0, count: N), colOf = rowOf
        do {
            var s = 0
            for bh in 0..<(gh / 2) { for bw in 0..<(gw / 2) { for ih in 0..<2 { for iw in 0..<2 {
                rowOf[s] = bh * 2 + ih; colOf[s] = bw * 2 + iw; s += 1
            } } } }
        }
        // patches [Np, 768] ((x - 0.5) / 0.5, flattened (c, y, x)); position embeddings [Np, D]; RoPE [Np, HD]
        var P = [Float16](repeating: 0, count: Np * PD)
        var pos = [Float16](repeating: 0, count: Np * D)
        var cs = [Float16](repeating: 0, count: Np * HD), sn = cs
        let half = HD / 2, nf = HD / 4
        let inv = (0..<nf).map { 1 / pow(theta, Double(2 * $0) / Double(half)) }
        let lin = { (n: Int, i: Int) -> Double in n == 1 ? 0 : Double(self.grid - 1) * Double(i) / Double(n - 1) }
        posTable.withUnsafeBytes { (tb: UnsafeRawBufferPointer) in
            let T = tb.bindMemory(to: Float.self)
            var acc = [Float](repeating: 0, count: D)
            for s in 0..<N {
                let r = rowOf[s], c = colOf[s]
                for ch in 0..<3 { for y in 0..<patch { for x in 0..<patch {
                    let v = rgb[((r * patch + y) * width + c * patch + x) * 3 + ch]
                    P[s * PD + (ch * patch + y) * patch + x] = Float16(v * 2 - 1)
                } } }
                let hp = lin(gh, r), wp = lin(gw, c)
                let hf = Int(hp.rounded(.down)), wf = Int(wp.rounded(.down))
                let hc = min(hf + 1, grid - 1), wc = min(wf + 1, grid - 1)
                let dh = Float(hp - Double(hf)), dw = Float(wp - Double(wf))
                let idx = [hf * grid + wf, hf * grid + wc, hc * grid + wf, hc * grid + wc]
                let wts = [(1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw]
                for k in 0..<D { acc[k] = 0 }
                for j in 0..<4 where wts[j] != 0 {
                    let base = idx[j] * D, wj = wts[j]
                    for k in 0..<D { acc[k] += T[base + k] * wj }
                }
                for k in 0..<D { pos[s * D + k] = Float16(acc[k]) }
                for k in 0..<nf {
                    let a = Double(r) * inv[k], b = Double(c) * inv[k]
                    for off in [0, half] {
                        cs[s * HD + off + k] = Float16(cos(a)); sn[s * HD + off + k] = Float16(sin(a))
                        cs[s * HD + off + nf + k] = Float16(cos(b)); sn[s * HD + off + nf + k] = Float16(sin(b))
                    }
                }
            }
        }
        tm["prep"] = Date().timeIntervalSince(t0)
        let at = try attention(T: N)
        tm["attn_compile"] = Date().timeIntervalSince(t0) - tm["prep"]!
        var ev: [String: UInt64] = [:]
        func run(_ p: Program, _ proc: String, _ key: String) throws {
            let a = tick(); try p.eval(proc); ev[key, default: 0] += tick() - a
        }
        var x = [Float16](repeating: 0, count: Np * D)
        var dsOut: [[Float]] = []
        var out: [Float] = []
        var K = [Float16](repeating: 0, count: NH * N * HD), V = K
        var Q = [Float16](repeating: 0, count: NH * Na * HD)
        var O = [Float16](repeating: 0, count: Np * D)
        var qc = [Float16](repeating: 0, count: NH * C * HD), qa = [Float16](repeating: 0, count: NH * CA * HD)
        let tl = Date()
        func merge(_ p: Program, _ proc: String) throws -> [Float] {
            var y = [Float16](repeating: 0, count: Np / 4 * OUT)
            for r in stride(from: 0, to: Np, by: C) {
                x.withUnsafeBufferPointer { p[proc, "a_x"].write($0.baseAddress! + r * D) }
                try run(p, proc, "merge")
                y.withUnsafeMutableBufferPointer { p[proc, "o_y"].read($0.baseAddress! + r / 4 * OUT) }
            }
            return y.prefix(N / 4 * OUT).map { Float($0) }
        }
        for (pi, name) in names.enumerated() {
            if shouldCancel?() == true { throw QIError.input("cancelled") }
            let p = try stream.get(pi)
            if name == "vis_embed" {
                for r in stride(from: 0, to: Np, by: C) {
                    P.withUnsafeBufferPointer { p["p0_embed", "a_p"].write($0.baseAddress! + r * PD) }
                    pos.withUnsafeBufferPointer { p["p0_embed", "b_pos"].write($0.baseAddress! + r * D) }
                    try run(p, "p0_embed", "embed")
                    x.withUnsafeMutableBufferPointer { p["p0_embed", "o_x"].read($0.baseAddress! + r * D) }
                }
            } else if name.hasPrefix("vis_l") {
                let (ok, ov, oq) = (p["p0_qkv", "o0_k"], p["p0_qkv", "o1_v"], p["p0_qkv", "o2_q"])
                for r in stride(from: 0, to: Np, by: C) {
                    x.withUnsafeBufferPointer { p["p0_qkv", "a_x"].write($0.baseAddress! + r * D) }
                    cs.withUnsafeBufferPointer { p["p0_qkv", "d_cos"].write($0.baseAddress! + r * HD) }
                    sn.withUnsafeBufferPointer { p["p0_qkv", "e_sin"].write($0.baseAddress! + r * HD) }
                    try run(p, "p0_qkv", "qkv")
                    let n = min(C, N - r)
                    guard n > 0 else { continue }
                    for (view, dst, T) in [(ok, 0, N), (ov, 1, N), (oq, 2, Na)] {
                        qc.withUnsafeMutableBufferPointer { view.read($0.baseAddress!) }
                        qc.withUnsafeBufferPointer { src in
                            func put(_ d: UnsafeMutablePointer<Float16>) {
                                for h in 0..<NH { (d + (h * T + r) * HD).update(from: src.baseAddress! + h * C * HD, count: n * HD) }
                            }
                            switch dst {
                            case 0: K.withUnsafeMutableBufferPointer { put($0.baseAddress!) }
                            case 1: V.withUnsafeMutableBufferPointer { put($0.baseAddress!) }
                            default: Q.withUnsafeMutableBufferPointer { put($0.baseAddress!) }
                            }
                        }
                    }
                }
                at["p0_attn", "b_k"].write(K); at["p0_attn", "c_v"].write(V)
                for r in stride(from: 0, to: Na, by: CA) {
                    Q.withUnsafeBufferPointer { q in qa.withUnsafeMutableBufferPointer { d in
                        for h in 0..<NH { (d.baseAddress! + h * CA * HD).update(from: q.baseAddress! + (h * Na + r) * HD, count: CA * HD) }
                    } }
                    at["p0_attn", "a_q"].write(qa)
                    try run(at, "p0_attn", "attn")
                    let mrows = min(CA, Np - r)
                    if mrows > 0 {
                        if mrows == CA {
                            O.withUnsafeMutableBufferPointer { at["p0_attn", "o_o"].read($0.baseAddress! + r * D) }
                        } else {
                            let t = at["p0_attn", "o_o"].readArray()
                            O.withUnsafeMutableBufferPointer { ($0.baseAddress! + r * D).update(from: t, count: mrows * D) }
                        }
                    }
                }
                for r in stride(from: 0, to: Np, by: C) {
                    x.withUnsafeBufferPointer { p["p1_post", "a_x"].write($0.baseAddress! + r * D) }
                    O.withUnsafeBufferPointer { p["p1_post", "b_o"].write($0.baseAddress! + r * D) }
                    try run(p, "p1_post", "post")
                    x.withUnsafeMutableBufferPointer { p["p1_post", "o_x"].read($0.baseAddress! + r * D) }
                }
            } else if name.hasPrefix("vis_ds") {
                dsOut.append(try merge(p, "p0_ds"))
            } else if name == "vis_merger" {
                out = try merge(p, "p0_merge")
            }
            stream.done(pi)
        }
        tm["layers"] = Date().timeIntervalSince(tl)
        for (k, v) in ev { tm["ane_" + k] = Double(v) / 1e9 }
        tm["total"] = Date().timeIntervalSince(t0)
        return Output(embeds: out, deepstack: dsOut, tokens: N / 4, gridH: gh, gridW: gw, timings: tm)
    }
}
