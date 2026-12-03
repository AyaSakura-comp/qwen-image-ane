import Foundation
import CoreGraphics

/// Text-to-image with Qwen-Image-2.1-Turbo, every network on the Apple Neural Engine.
/// models/qimage.json names the stage directories (te_lut8, dit_lut8, vae_lut8).
public final class QwenImagePipeline {
    public struct Options {
        public var width = 1632, height = 1088
        public var seed: UInt64 = 42
        /// Keep all programs of a stage loaded (needs ~7.5 GB free: Macs). false = stream programs (iPhone).
        public var resident = false
        public var prefetch = 2
        /// Image attention on the GPU, overlapped with the ANE (macOS 15 / iOS 18 with Metal; env QIMG_GPU_ATTN=0 = off).
        /// On iOS turn it off (or return false from gpuAllowed) while backgrounded without the continued-processing GPU entitlement.
        public var gpuAttention = true
        /// Polled before every denoise step; false runs that step ANE-only.
        public var gpuAllowed: (() -> Bool)? = nil
        /// Polled between programs; returning true aborts with QIError.input("cancelled").
        public var shouldCancel: (() -> Bool)? = nil
        /// A stage failed mid-way (iOS suspended the app and aborted the ANE request): block until it can be retried
        /// and return true to redo just that stage / denoise step, false to fail.
        public var waitToRetry: ((Error) -> Bool)? = nil
        /// Edits: area of the reference image relative to the output (1 = same size, as sd.cpp). Fewer reference
        /// tokens make every denoise step cheaper (attention keys = prefix + target); 0.25-0.5 trade a little fidelity
        /// in untouched areas for ~25-35% speed.
        public var editRefArea = 1.0
        public init() {}
    }

    public struct Result {
        public let rgba: [Float]      // [4, H, W] in [-1, 1]
        public let latents: [Float]
        public let width: Int, height: Int
        public let timings: [String: Double]
        public let promptTokens: Int
    }

    public let root: URL
    let teDir: URL, ditDir: URL, vaeDir: URL
    public let runtimeDir: URL

    public init(modelsDir: URL, runtimeDir: URL) throws {
        root = modelsDir
        self.runtimeDir = runtimeDir
        let cfgData = try Data(contentsOf: modelsDir.appendingPathComponent("qimage.json"))
        let cfg = (try JSONSerialization.jsonObject(with: cfgData) as? [String: Any]) ?? [:]
        teDir = modelsDir.appendingPathComponent(cfg["te"] as? String ?? "te_lut8")
        ditDir = modelsDir.appendingPathComponent(cfg["dit"] as? String ?? "dit_lut8")
        vaeDir = modelsDir.appendingPathComponent(cfg["vae"] as? String ?? "vae_lut8")
    }

    /// progress(stage, fraction 0...1 of the whole job)
    public func generate(prompt: String, options o: Options, progress progressIn: ((String, Double) -> Void)? = nil) throws -> Result {
        // progress only ever moves forward (iOS reads a falling value as a stalled background task)
        var maxF = 0.0
        let progress: (String, Double) -> Void = { s, f in maxF = max(maxF, f); progressIn?(s, maxF) }
        /// run a stage, retrying it after a failure if the caller allows (cancel always wins)
        func retrying<T>(_ body: () throws -> T) throws -> T {
            var n = 0
            while true {
                do { return try body() } catch {
                    n += 1
                    if o.shouldCancel?() == true || n > 5 { throw error }
                    guard let w = o.waitToRetry, w(error) else { throw error }
                }
            }
        }
        guard o.width % 16 == 0, o.height % 16 == 0 else { throw QIError.input("width/height must be multiples of 16") }
        var t: [String: Double] = [:]
        let T0 = Date()
        let compiles0 = aneCompileCount
        // stage weights in the progress bar: text 0.08, DiT 0.86, VAE 0.06
        progress("Loading text encoder", 0)
        let te = try TextEncoder(dir: teDir)
        te.shouldCancel = o.shouldCancel
        let (emb, L, tte) = try retrying { try te.encode(prompt, resident: o.resident) { i, n in
            progress("Text encoder \(i)/\(n)", 0.08 * Double(i) / Double(n))
        } }
        t["text_encoder"] = tte
        progress("Loading diffusion transformer", 0.08)
        let dit = try DiTRunner(dir: ditDir, resident: o.resident, ahead: o.prefetch,
                                runtimeDir: runtimeDir.appendingPathComponent("dit"), gpuAttention: o.gpuAttention)
        dit.gpuAllowed = o.gpuAllowed
        t["dit_load"] = dit.timings.load
        dit.shouldCancel = o.shouldCancel
        dit.waitToRetry = o.waitToRetry
        let lat = try retrying { try dit.run(emb: emb, L: L, width: o.width, height: o.height, seed: o.seed) { s, f in
            progress(s, 0.08 + 0.86 * f)
        } }
        t["retries"] = Double(dit.retries)
        t["dit_text"] = dit.timings.text
        t["denoise"] = dit.timings.denoise
        t["block_loads"] = dit.blockLoadSeconds
        t["block_wait"] = dit.blockWaitSeconds
        t["gpu_attention"] = dit.gpuName != nil ? 1 : 0
        for (i, s) in dit.timings.perStep.enumerated() { t["step\(i + 1)"] = s }
        for (k, v) in dit.timings.phase { t["phase_" + k] = v }
        dit.release()
        progress("VAE decoder", 0.94)
        let tv = Date()
        let vae = try VAEDecoder(dir: vaeDir)
        if o.shouldCancel?() == true { throw QIError.input("cancelled") }
        let img = try retrying { try vae.decode(lat: lat, width: o.width, height: o.height) { f in progress("VAE decoder", 0.94 + 0.06 * f) } }
        t["vae"] = Date().timeIntervalSince(tv)
        t["total"] = Date().timeIntervalSince(T0)
        t["ane_compiles"] = Double(aneCompileCount - compiles0)   // > 1 (the per-prompt attention) means the cache was purged
        progress("Done", 1)
        return Result(rgba: img, latents: lat, width: o.width, height: o.height, timings: t, promptTokens: L)
    }

    /// Edit from precomputed conditioning (tests): DiT edit prefix + denoise + VAE decode, PNG to `out`. Returns latents.
    public func editFromConditioning(ctx: [Float], rows: Int, visionStart: Int, V: Int, ref: [Float], hr: Int, wr: Int,
                                     width: Int, height: Int, seed: UInt64, resident: Bool, out: URL) throws -> [Float] {
        let dit = try DiTRunner(dir: ditDir, resident: resident, ahead: 2, runtimeDir: runtimeDir.appendingPathComponent("dit"),
                                gpuAttention: false)
        let t0 = Date()
        let lat = try dit.runEdit(ctx: ctx, rows: rows, visionStart: visionStart, V: V, ref: ref, hr: hr, wr: wr,
                                  width: width, height: height, seed: seed) { s, f in
            FileHandle.standardError.write("[\(String(format: "%5.1f", f * 100))%] \(s)\n".data(using: .utf8)!)
        }
        print(String(format: "DiT edit: prefix %.1fs, denoise %.1fs (%@), total %.1fs", dit.timings.text, dit.timings.denoise,
                     dit.timings.perStep.map { String(format: "%.1f", $0) }.joined(separator: " "), Date().timeIntervalSince(t0)))
        dit.release()
        let vae = try VAEDecoder(dir: vaeDir)
        let img = try vae.decode(lat: lat, width: width, height: height)
        try writePNG(makeImage(img, width: width, height: height)!, to: out)
        return lat
    }

    /// Image editing (Qwen-Image-2.1-Turbo): `image` is the picture to edit with the user's annotations (circles,
    /// strokes) drawn in, already at the output size (width x height, multiples of 32 that the VAE encoder pack has).
    /// Vision encoder -> text encoder (vision rows, M-RoPE, DeepStack) -> VAE encoder -> DiT edit -> VAE decoder.
    public func edit(image: CGImage, instruction: String, options o: Options,
                     progress progressIn: ((String, Double) -> Void)? = nil) throws -> Result {
        guard o.width % 32 == 0, o.height % 32 == 0 else { throw QIError.input("edit size must be a multiple of 32") }
        let cfgData = try Data(contentsOf: root.appendingPathComponent("qimage.json"))
        let cfg = (try JSONSerialization.jsonObject(with: cfgData) as? [String: Any]) ?? [:]
        func dir(_ k: String, _ d: String) -> URL { root.appendingPathComponent(cfg[k] as? String ?? d) }
        var maxF = 0.0
        let progress: (String, Double) -> Void = { s, f in maxF = max(maxF, f); progressIn?(s, maxF) }
        var t: [String: Double] = [:]
        let T0 = Date(), compiles0 = aneCompileCount
        func cancelled() throws { if o.shouldCancel?() == true { throw QIError.input("cancelled") } }
        // reference size: same area as the output by default, or scaled down (multiples of 32)
        let k = o.editRefArea.squareRoot()
        let rw = max(64, Int((Double(o.width) * k / 32).rounded()) * 32), rh = max(64, Int((Double(o.height) * k / 32).rounded()) * 32)
        var refImage = image
        if rw != image.width || rh != image.height {
            let c = CGContext(data: nil, width: rw, height: rh, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
            c.interpolationQuality = .high
            c.draw(image, in: CGRect(x: 0, y: 0, width: rw, height: rh))
            refImage = c.makeImage()!
        }
        t["ref_w"] = Double(rw); t["ref_h"] = Double(rh)
        // 1-2. vision encoder (Qwen3-VL ViT) and the text encoder with the image tokens. Scoped so both are released
        //      before the DiT loads: an 8-bit text encoder (6.9 GB) next to an 8-bit DiT (6.6 GB) swapped a 16 GB Mac
        //      until program files failed to open; on a phone it keeps the peak at the larger stage, not the sum.
        let (toks, ctx): (EditTokens, [Float]) = try {
            progress("Reading the image", 0.01)
            let tv = Date()
            let vision = try VisionEncoder(dir: dir("vision", "vision"), runtimeDir: runtimeDir.appendingPathComponent("vision"),
                                           resident: o.resident)
            vision.shouldCancel = o.shouldCancel
            let vo = try vision.encode(image: refImage, width: rw, height: rh)
            t["vision"] = Date().timeIntervalSince(tv)
            if let dd = ProcessInfo.processInfo.environment["QIMG_DUMP_DIR"] {   // debugging: the vision outputs
                let u = URL(fileURLWithPath: dd)
                try? vo.embeds.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: u.appendingPathComponent("d_vision.f32"))
                try? vo.deepstack.flatMap { $0 }.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: u.appendingPathComponent("d_deep.f32"))
            }
            try cancelled()
            progress("Text encoder", 0.04)
            let te = try TextEncoder(dir: dir("te_edit", cfg["te"] as? String ?? "te_lut4e"))
            te.shouldCancel = o.shouldCancel
            let toks = te.editTokens(instruction: instruction, gh: vo.gridH / 2, gw: vo.gridW / 2)
            guard toks.V == vo.tokens else { throw QIError.badModel("vision tokens \(vo.tokens) != grid \(toks.V)") }
            let (ctx, tes) = try te.encodeEdit(toks, vision: vo.embeds, deepstack: vo.deepstack, resident: o.resident) { i, n in
                progress("Text encoder \(i)/\(n)", 0.04 + 0.08 * Double(i) / Double(n))
            }
            t["text_encoder"] = tes
            return (toks, ctx)
        }()
        try cancelled()
        // 3. VAE encoder -> reference latents
        progress("Encoding the reference", 0.12)
        var tv = Date()
        let venc = try VAEEncoder(dir: dir("vae_enc", "vae_enc"))
        let ref = try venc.encode(cgImage: refImage, width: rw, height: rh)
        t["vae_encode"] = Date().timeIntervalSince(tv)
        if let dd = ProcessInfo.processInfo.environment["QIMG_DUMP_DIR"] {   // debugging: intermediate tensors
            let u = URL(fileURLWithPath: dd)
            func w(_ a: [Float], _ n: String) { try? a.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: u.appendingPathComponent(n)) }
            w(ctx, "d_ctx.f32"); w(ref, "d_ref.f32")   // (d_vision / d_deep are written by the vision stage)
        }
        try cancelled()
        // 4. DiT: reference prefix once, then 8 steps
        let dit = try DiTRunner(dir: ditDir, resident: o.resident, ahead: o.prefetch,
                                runtimeDir: runtimeDir.appendingPathComponent("dit"), gpuAttention: o.gpuAttention)
        dit.gpuAllowed = o.gpuAllowed
        dit.shouldCancel = o.shouldCancel
        dit.waitToRetry = o.waitToRetry
        let lat = try dit.runEdit(ctx: ctx, rows: toks.rows, visionStart: toks.visionStart, V: toks.V, ref: ref,
                                  hr: rh / 16, wr: rw / 16, width: o.width, height: o.height, seed: o.seed) { s, f in
            progress(s, 0.14 + 0.80 * f)
        }
        t["dit_prefix"] = dit.timings.text
        t["gpu_attention"] = dit.gpuName != nil ? 1 : 0
        t["denoise"] = dit.timings.denoise
        for (i, s) in dit.timings.perStep.enumerated() { t["step\(i + 1)"] = s }
        for (k, v) in dit.timings.phase { t["phase_" + k] = v }
        dit.release()
        // 5. decode
        progress("VAE decoder", 0.94)
        tv = Date()
        let vae = try VAEDecoder(dir: vaeDir)
        let img = try vae.decode(lat: lat, width: o.width, height: o.height) { f in progress("VAE decoder", 0.94 + 0.06 * f) }
        t["vae"] = Date().timeIntervalSince(tv)
        t["total"] = Date().timeIntervalSince(T0)
        t["ane_compiles"] = Double(aneCompileCount - compiles0)
        progress("Done", 1)
        return Result(rgba: img, latents: lat, width: o.width, height: o.height, timings: t, promptTokens: toks.rows)
    }
}
