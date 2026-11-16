// qimg — Qwen-Image-2.1-Turbo text-to-image on the Apple Neural Engine (macOS CLI over QwenImageCore).
//   qimg --models <dir> [--width 1632 --height 1088 --seed 42 --resident --out out.png] "prompt"
//   qimg --models <dir> --tokens "prompt"        (print token ids, for checking against the Python tokenizer)
//   qimg --vision <pack> --image img.png [--size WxH] [--dump out.f32] [--repeat n]   (Qwen3-VL vision encoder only)
import Foundation
import QwenImageCore
import ImageIO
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
let prepareOnly = flag("--prepare"), statusOnly = flag("--status"), hashesOnly = flag("--hashes")
// --enhance: rewrite the prompt with Gemma 4 E2B on the ANE first (--enhance-only: print it and exit)
let gemmaDir = opt("--gemma") ?? "/Volumes/Transcend/Developer/models"
let enhanceOnly = flag("--enhance-only"), enhance = flag("--enhance") || enhanceOnly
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
    if hashesOnly {
        // Precompute each program's ANE cache identity on the Mac (stored in the manifests as "ane_hashes"), so
        // the device can load compiled programs without weight files and without hashing gigabytes.
        let cfg = (try JSONSerialization.jsonObject(with: Data(contentsOf: models.appendingPathComponent("qimage.json"))) as? [String: Any]) ?? [:]
        for key in ["te", "dit", "vae", "vision"] {
            let dir = models.appendingPathComponent(cfg[key] as? String ?? (key == "vision" ? "vision" : ""))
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
    if cs.count == 2, (cs[0], cs[1]) != (r.width, r.height), cs[0] <= r.width, cs[1] <= r.height {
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
