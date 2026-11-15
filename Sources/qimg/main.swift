// qimg — Qwen-Image-2.1-Turbo text-to-image on the Apple Neural Engine (macOS CLI over QwenImageCore).
//   qimg --models <dir> [--width 1632 --height 1088 --seed 42 --resident --out out.png] "prompt"
//   qimg --models <dir> --tokens "prompt"        (print token ids, for checking against the Python tokenizer)
import Foundation
import QwenImageCore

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
let prompt = args.joined(separator: " ")
do {
    if tokensOnly {
        let te = try TextEncoder(dir: models.appendingPathComponent("te_lut8"))
        print(te.userTokens(prompt).map(String.init).joined(separator: " "))
        exit(0)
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
