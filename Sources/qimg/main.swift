// qimg — Qwen-Image-2.1-Turbo text-to-image on the Apple Neural Engine (macOS CLI over QwenImageCore).
//   qimg --models <dir> [--width 1632 --height 1088 --seed 42 --resident --out out.png] "prompt"
//   qimg --models <dir> --tokens "prompt"        (print token ids, for checking against the Python tokenizer)
//   qimg --models <dir> --encode in.png [--size 1088x720] [--out recon.png]
//        (VAE encoder on the ANE, timed; then decodes the latents again and prints the round-trip PSNR)
//   qimg --vision <pack> --image img.png [--size WxH] [--dump out.f32] [--repeat n]   (Qwen3-VL vision encoder only)
import Foundation
import ImageIO
import QwenImageCore
import CoreGraphics
import GemmaPrompt

var args = Array(CommandLine.arguments.dropFirst())
func opt(_ k: String) -> String? {
    guard let i = args.firstIndex(of: k), i + 1 < args.count else { return nil }
    let v = args[i + 1]; args.removeSubrange(i...(i + 1)); return v
}
func flag(_ k: String) -> Bool { if let i = args.firstIndex(of: k) { args.remove(at: i); return true }; return false }
let models = URL(fileURLWithPath: opt("--models") ?? "models/ane")
var o = QwenImagePipeline.Options()
o.width = Int(opt("--width") ?? "1632")!; o.height = Int(opt("--height") ?? "1088")!
o.seed = UInt64(opt("--seed") ?? "42")!
o.resident = flag("--resident")
if let p = opt("--prefetch") { o.prefetch = Int(p)! }
let out = opt("--out") ?? "qimg_\(o.width)x\(o.height)_s\(o.seed).png"
let crop = opt("--crop") ?? "1620x1080"
let tokensOnly = flag("--tokens")
let encodePath = opt("--encode"), encodeSize = opt("--size")
let prepareOnly = flag("--prepare"), statusOnly = flag("--status"), hashesOnly = flag("--hashes")
// --enhance: rewrite the prompt with Gemma 4 E2B on the ANE first (--enhance-only: print it and exit)
let gemmaDir = opt("--gemma") ?? "/Volumes/Transcend/Developer/models"
let enhanceOnly = flag("--enhance-only"), enhance = flag("--enhance") || enhanceOnly
let editTest = opt("--edit-test")
let editImage = opt("--edit")
// qimg --composite photo.png --crop-rect x,y,w,h --edited out.png --ellipse x0,y0,x1,y1 (fractions of the crop) --out o.png
let compositeOrig = opt("--composite"), compositeCrop = opt("--crop-rect"), compositeEdited = opt("--edited"), compositeEll = opt("--ellipse")
if let a = opt("--ref-area") { o.editRefArea = Double(a)! }   // qimg --models <pack> --edit in.png --width W --height H "instruction"
let visionPack = opt("--vision"), visionImage = opt("--image"), visionSize = opt("--size"), visionDump = opt("--dump")
let visionRepeat = Int(opt("--repeat") ?? "1")!, visionStream = flag("--stream")
var prompt = args.joined(separator: " ")
do {
    if tokensOnly {
        let cfg = (try? JSONSerialization.jsonObject(with: Data(contentsOf: models.appendingPathComponent("qimage.json"))) as? [String: Any]) ?? [:]
        let te = try TextEncoder(dir: models.appendingPathComponent(cfg["te"] as? String ?? "te_lut8"))
        print(te.userTokens(prompt).map(String.init).joined(separator: " "))
        exit(0)
    }
    if let path = encodePath {
        let cfg = (try? JSONSerialization.jsonObject(with: Data(contentsOf: models.appendingPathComponent("qimage.json"))) as? [String: Any]) ?? [:]
        guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
              let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { throw QIError.input("cannot read \(path)") }
        var (w, h) = (cg.width, cg.height)
        if let s = encodeSize?.split(separator: "x").compactMap({ Int($0) }), s.count == 2 { (w, h) = (s[0], s[1]) }
        var t0 = Date()
        let enc = try VAEEncoder(dir: models.appendingPathComponent(cfg["vae_enc"] as? String ?? "vae_enc"))
        print(String(format: "encoder load %.2f s (%@)", Date().timeIntervalSince(t0), enc.sizes.map { "\($0.0)x\($0.1)" }.joined(separator: ",")))
        let px = VAEEncoder.pixels(cg, width: w, height: h)
        var lat: [Float] = []
        for i in 0..<3 {
            t0 = Date()
            lat = try enc.encode(image: px, width: w, height: h)
            print(String(format: "encode %dx%d run %d: %.0f ms", w, h, i, Date().timeIntervalSince(t0) * 1000))
        }
        let latOut = out.replacingOccurrences(of: ".png", with: "_enc_latents.f32")
        try lat.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: latOut))
        t0 = Date()
        let dec = try VAEDecoder(dir: models.appendingPathComponent(cfg["vae"] as? String ?? "vae_lut8"))
        let img = try dec.decode(lat: lat, width: w, height: h)
        var se = 0.0
        for i in 0..<(3 * w * h) { let d = Double(img[i] - px[i]) / 2; se += d * d }
        print(String(format: "decode %.0f ms; round-trip PSNR %.2f dB", Date().timeIntervalSince(t0) * 1000, 10 * log10(Double(3 * w * h) / se)))
        try writePNG(makeImage(img, width: w, height: h)!, to: URL(fileURLWithPath: out))
        print(out, latOut)
        exit(0)
    }
    if hashesOnly {
        // Precompute each program's ANE cache identity on the Mac (stored in the manifests as "ane_hashes"), so
        // the device can load compiled programs without weight files and without hashing gigabytes.
        let cfg = (try JSONSerialization.jsonObject(with: Data(contentsOf: models.appendingPathComponent("qimage.json"))) as? [String: Any]) ?? [:]
        for key in ["te", "dit", "vae", "vae_enc", "vision", "te_edit"] {
            let dir = models.appendingPathComponent(cfg[key] as? String ?? (["vae_enc", "vision"].contains(key) ? key : ""))
            let murl = dir.appendingPathComponent("manifest.json")
            guard FileManager.default.fileExists(atPath: murl.path) else { continue }
            var man = (try JSONSerialization.jsonObject(with: Data(contentsOf: murl)) as? [String: Any]) ?? [:]
            var progs = man["programs"] as? [String: Any] ?? [:]
            var n = 0
            for (name, v) in progs {
                guard var e = v as? [String: Any], let bin = e["bin"] as? String, let mil = e["mil"] as? String else { continue }
                if e["ane_hashes"] != nil { continue }
                let milText = try String(contentsOf: dir.appendingPathComponent(mil), encoding: .utf8)
                let w = try Data(contentsOf: dir.appendingPathComponent(bin), options: .alwaysMapped)
                e["ane_hashes"] = ANEProgramHashes(mil: milText, weights: w)
                progs[name] = e; n += 1
            }
            man["programs"] = progs
            try JSONSerialization.data(withJSONObject: man, options: [.prettyPrinted, .sortedKeys]).write(to: murl)
            print("\(key): hashed \(n) programs")
        }
        exit(0)
    }
    if let vpack = visionPack {
        // qimg --vision <pack> --image img.png [--size WxH] [--dump out.f32] [--repeat n] [--stream]: Qwen3-VL vision encoder only
        guard let ip = visionImage, let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: ip) as CFURL, nil),
              let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { throw QIError.input("--vision needs --image <file>") }
        let (w, h) = visionSize.map { s -> (Int, Int) in let p = s.split(separator: "x").map { Int($0)! }; return (p[0], p[1]) }
            ?? VisionEncoder.smartResize(width: img.width, height: img.height)
        let t0 = Date()
        let enc = try VisionEncoder(dir: URL(fileURLWithPath: vpack),
                                    runtimeDir: FileManager.default.temporaryDirectory.appendingPathComponent("qimg-vision"),
                                    resident: !visionStream)
        print(String(format: "vision: loaded in %.1fs", Date().timeIntervalSince(t0)))
        let rgb = VisionEncoder.rgb(img, width: w, height: h)
        var r: VisionEncoder.Output? = nil
        for k in 0..<visionRepeat {
            r = try enc.encode(rgb: rgb, width: w, height: h)
            print("run \(k): \(w)x\(h) -> \(r!.tokens) tokens; " + r!.timings.sorted { $0.key < $1.key }
                .map { String(format: "%@ %.0f ms", $0.key, $0.value * 1000) }.joined(separator: ", "))
        }
        if let d = visionDump, let r {
            var all = r.embeds; r.deepstack.forEach { all += $0 }
            var rgbOut = rgb
            try Data(bytes: &all, count: all.count * 4).write(to: URL(fileURLWithPath: d))
            try Data(bytes: &rgbOut, count: rgbOut.count * 4).write(to: URL(fileURLWithPath: d + ".rgb"))
            print("wrote \(d) ([4, \(r.tokens), 4096] float32: embeds + 3 deepstack) and \(d).rgb")
        }
        exit(0)
    }
    if prepareOnly || statusOnly {
        let prep = try ANEPreparer(modelsDir: models)
        if statusOnly {
            let r = prep.status()
            print("ANE cache: \(r.cached)/\(r.total) programs compiled (checked in \(String(format: "%.1f", r.seconds))s)")
        } else {
            let r = try prep.prepare { i, n, name in if i % 8 == 0 || i == n { FileHandle.standardError.write("prepare \(i)/\(n) \(name)\n".data(using: .utf8)!) } }
            print("prepared \(r.total): compiled \(r.compiled), cached \(r.cached), failed \(r.failed) in \(String(format: "%.0f", r.seconds))s")
            r.errors.forEach { print("  \($0)") }
        }
        exit(0)
    }
    if let path = compositeOrig, let cr = compositeCrop, let ep = compositeEdited, let el = compositeEll {
        func load(_ p: String) throws -> CGImage {
            guard let s = CGImageSourceCreateWithURL(URL(fileURLWithPath: p) as CFURL, nil), let i = CGImageSourceCreateImageAtIndex(s, 0, nil) else { throw QIError.input("cannot read \(p)") }
            return i
        }
        let orig = try load(path), ed = try load(ep)
        let c = cr.split(separator: ",").compactMap { Double($0) }, e = el.split(separator: ",").compactMap { Double($0) }
        let crop = CGRect(x: c[0], y: c[1], width: c[2], height: c[3])
        // mask: filled ellipse, dilated by 3% of the short side (as the app does for circle marks)
        let mw = Int(crop.width / 4), mh = Int(crop.height / 4)
        let mc = CGContext(data: nil, width: mw, height: mh, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)!
        mc.setFillColor(gray: 0, alpha: 1); mc.fill(CGRect(x: 0, y: 0, width: mw, height: mh))
        let d = 0.03 * Double(min(mw, mh))
        let r = CGRect(x: e[0] * Double(mw) - d, y: e[1] * Double(mh) - d, width: (e[2] - e[0]) * Double(mw) + 2 * d, height: (e[3] - e[1]) * Double(mh) + 2 * d)
        mc.setFillColor(gray: 1, alpha: 1)
        mc.fillEllipse(in: CGRect(x: r.minX, y: Double(mh) - r.maxY, width: r.width, height: r.height))   // CG origin bottom-left
        let t0 = Date()
        // search region: the ellipse scaled 1.8x about its centre (as the app does)
        let rc = CGContext(data: nil, width: mw, height: mh, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)!
        rc.setFillColor(gray: 0, alpha: 1); rc.fill(CGRect(x: 0, y: 0, width: mw, height: mh))
        let rr = r.insetBy(dx: -r.width * 0.4, dy: -r.height * 0.4)
        rc.setFillColor(gray: 1, alpha: 1); rc.fillEllipse(in: CGRect(x: rr.minX, y: Double(mh) - rr.maxY, width: rr.width, height: rr.height))
        let inp = ProcessInfo.processInfo.environment["QIMG_COMPOSITE_INPUT"].flatMap { try? load($0) }
        let res = compositeEdit(original: orig, crop: crop, edited: ed, mask: mc.makeImage()!, input: inp, region: inp == nil ? nil : rc.makeImage()!)!
        print(String(format: "composite %dx%d in %.2fs", res.width, res.height, Date().timeIntervalSince(t0)))
        try writePNG(res, to: URL(fileURLWithPath: out))
        exit(0)
    }
    if let path = editImage {
        guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
              let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { throw QIError.input("cannot read \(path)") }
        // resize to the edit size (the caller picks a size the VAE-encoder pack has)
        let ctxR = CGContext(data: nil, width: o.width, height: o.height, bitsPerComponent: 8, bytesPerRow: 0,
                             space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctxR.interpolationQuality = .high
        ctxR.draw(img, in: CGRect(x: 0, y: 0, width: o.width, height: o.height))
        let pipe = try QwenImagePipeline(modelsDir: models, runtimeDir: FileManager.default.temporaryDirectory.appendingPathComponent("qimg-runtime"))
        var last = ""
        let r = try pipe.edit(image: ctxR.makeImage()!, instruction: prompt, options: o) { s, f in
            if s != last { FileHandle.standardError.write("[\(String(format: "%5.1f", f * 100))%] \(s)\n".data(using: .utf8)!); last = s }
        }
        try writePNG(makeImage(r.rgba, width: r.width, height: r.height)!, to: URL(fileURLWithPath: out))
        for (k, v) in r.timings.sorted(by: { $0.key < $1.key }) { print(String(format: "%-14@ %8.2f s", k as NSString, v)) }
        print(out)
        exit(0)
    }
    if let dir = editTest {
        // Edit pipeline check against the fp32 reference (Tools/qimg/ref_edit.py dumps): TE (vision rows, M-RoPE,
        // DeepStack, chunked prefill) and the DiT edit prefix + denoise, from the reference vision features / latents.
        func f32(_ n: String) throws -> [Float] {
            let d = try Data(contentsOf: URL(fileURLWithPath: dir).appendingPathComponent(n))
            return d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        func cosv(_ a: [Float], _ b: [Float]) -> Double {
            var ab = 0.0, aa = 0.0, bb = 0.0
            for i in 0..<min(a.count, b.count) { ab += Double(a[i]) * Double(b[i]); aa += Double(a[i] * a[i]); bb += Double(b[i] * b[i]) }
            return ab / (aa.squareRoot() * bb.squareRoot() + 1e-30)
        }
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: dir).appendingPathComponent("meta.json"))) as! [String: Any]
        let instr = meta["instruction"] as! String, gh = meta["gh"] as! Int, gw = meta["gw"] as! Int
        let W = meta["W"] as! Int, Hh = meta["H"] as! Int, rhw = meta["ref_hw"] as! [Int]
        let cfg = (try JSONSerialization.jsonObject(with: Data(contentsOf: models.appendingPathComponent("qimage.json"))) as? [String: Any]) ?? [:]
        let te = try TextEncoder(dir: models.appendingPathComponent(cfg["te_edit"] as? String ?? "te_lut4e"))
        let toks = te.editTokens(instruction: instr, gh: gh, gw: gw)
        let refIds = (meta["ids"] as! [Int]).map { Int32($0) }
        print("tokens: swift \(toks.ids.count) ref \(refIds.count) equal \(toks.ids == refIds) visionStart \(toks.visionStart)")
        let vis = try f32("vis_main.f32"), deepAll = try f32("deep.f32")
        let V = toks.V, Hd = 4096
        let deep = (0..<3).map { Array(deepAll[($0 * V * Hd)..<(($0 + 1) * V * Hd)]) }
        let (ctx, tes) = try te.encodeEdit(toks, vision: vis, deepstack: deep, resident: true)
        let ra = try f32("ctx_a.f32"), rb = try f32("ctx_b.f32")
        try ctx.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: dir).appendingPathComponent("ctx_ane.f32"))
        // text rows only (vision rows are unused downstream)
        func textRows(_ x: [Float]) -> [Float] {
            var o: [Float] = []
            for r in 0..<toks.rows where r < toks.visionStart || r >= toks.visionStart + V { o += x[(r * Hd)..<((r + 1) * Hd)] }
            return o
        }
        print(String(format: "TE %.1fs: ctx cos (text rows) vs ref a %.5f, vs ref b %.5f", tes, cosv(textRows(ctx), textRows(ra)), cosv(textRows(ctx), textRows(rb))))
        let useRef = ProcessInfo.processInfo.environment["QIMG_EDIT_REFCTX"] != nil
        if ProcessInfo.processInfo.environment["QIMG_EDIT_TE_ONLY"] != nil { exit(0) }
        let pipe = try QwenImagePipeline(modelsDir: models, runtimeDir: FileManager.default.temporaryDirectory.appendingPathComponent("qimg-runtime"))
        let lat = try pipe.editFromConditioning(ctx: useRef ? ra : ctx, rows: toks.rows, visionStart: toks.visionStart, V: V,
                                                ref: try f32("ref_tok.f32"), hr: rhw[0], wr: rhw[1], width: W, height: Hh,
                                                seed: o.seed, resident: o.resident, out: URL(fileURLWithPath: out))
        if let rl = try? f32("ref_lat.f32") { print(String(format: "latents cos vs fp32 reference: %.5f", cosv(lat, rl))) }
        print(out)
        exit(0)
    }
    if enhance {
        let g = URL(fileURLWithPath: gemmaDir)
        let t0 = Date()
        var pe: PromptEnhancer? = try PromptEnhancer(
            ggufURL: g.appendingPathComponent("gemma-4-e2b/gemma-4-E2B_q4_0-it.gguf"),
            drafterDir: g.appendingPathComponent("gemma-4-e2b-assistant"),
            cacheDir: FileManager.default.temporaryDirectory.appendingPathComponent("qimg-gemma"),
            progress: { FileHandle.standardError.write("gemma: \($0)\n".data(using: .utf8)!) })
        FileHandle.standardError.write("\(pe!.loadReport) (total \(String(format: "%.1f", Date().timeIntervalSince(t0)))s)\n".data(using: .utf8)!)
        let r = try pe!.enhance(prompt)
        FileHandle.standardError.write(String(format: "enhanced in %.1fs (%d prompt tokens, %d new tokens, %.1f tok/s)\n",
                                              r.seconds, r.promptTokens, r.tokens, Double(r.tokens) / max(r.seconds, 1e-3)).data(using: .utf8)!)
        print("ENHANCED: \(r.prompt)")
        prompt = r.prompt
        pe?.release(); pe = nil
        if enhanceOnly { exit(0) }
    }
    let runtime = FileManager.default.temporaryDirectory.appendingPathComponent("qimg-runtime")
    let pipe = try QwenImagePipeline(modelsDir: models, runtimeDir: runtime)
    var last = ""
    let r = try pipe.generate(prompt: prompt, options: o) { s, f in
        if s != last { FileHandle.standardError.write("[\(String(format: "%5.1f", f * 100))%] \(s)\n".data(using: .utf8)!); last = s }
    }
    let img = makeImage(r.rgba, width: r.width, height: r.height)!
    try writePNG(img, to: URL(fileURLWithPath: out))
    let cs = crop.split(separator: "x").compactMap { Int($0) }
    if cs.count == 2, cs[0] > 0, cs[1] > 0, (cs[0], cs[1]) != (r.width, r.height), cs[0] <= r.width, cs[1] <= r.height {
        try writePNG(makeImage(r.rgba, width: r.width, height: r.height, crop: (cs[0], cs[1]))!,
                     to: URL(fileURLWithPath: out.replacingOccurrences(of: ".png", with: "_\(cs[0])x\(cs[1]).png")))
    }
    let lat = r.latents.withUnsafeBufferPointer { Data(buffer: $0) }
    try lat.write(to: URL(fileURLWithPath: out.replacingOccurrences(of: ".png", with: "_latents.f32")))
    for (k, v) in r.timings.sorted(by: { $0.key < $1.key }) { print(String(format: "%-14@ %8.2f s", k as NSString, v)) }
    print(out)
} catch {
    FileHandle.standardError.write("error: \(error.localizedDescription)\n".data(using: .utf8)!)
    exit(1)
}
