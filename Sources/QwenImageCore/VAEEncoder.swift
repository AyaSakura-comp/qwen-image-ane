import Foundation
import CoreGraphics

/// Qwen-Image-2.1 VAE encoder on the ANE (programs from Tools/qimg/convert_vae_enc.py, stage dir e.g. vae_enc/).
///
/// The encoder's receptive field is global (4 downsamples + attention), so it is split in two programs:
///   venc_a  conv_in + down blocks 0, 1 on pixel tiles overlapping by 2*margin px (inner borders discarded). The
///           receptive field is < margin, so the stitched /4 features equal the untiled ones exactly.
///   venc_b  down blocks 2-4 + mid (global attention) + head + quant_conv over the whole /4 feature map, with the
///           DiT normalisation folded in: outputs (mu - latents_mean) / latents_std.
/// Both programs hold one procedure per supported image size (`p{i}_s{W}x{H}`; manifest "sizes").
public final class VAEEncoder {
    let m: StageManifest
    let a: Program, b: Program
    let margin: Int
    struct SizeProcs { let a: String; let tw: Int; let th: Int; let b: String }
    let procs: [String: SizeProcs]
    public var loadSeconds: Double { a.seconds + b.seconds }

    public init(dir: URL) throws {
        m = try StageManifest(dir: dir)
        margin = m.int("margin") ?? 16
        a = try Program(entry: try m.entry("venc_a"), dir: dir)
        b = try Program(entry: try m.entry("venc_b"), dir: dir)
        // procedure metadata ("size", "tile") lives next to the specs in the raw manifest
        let raw = m.dict("programs")
        func procList(_ n: String) -> [[String: Any]] { ((raw[n] as? [String: Any])?["procs"] as? [[String: Any]]) ?? [] }
        func ints(_ d: [String: Any], _ k: String) -> [Int] { ((d[k] as? [Any]) ?? []).compactMap { ($0 as? NSNumber)?.intValue } }
        var bBySize: [String: String] = [:]
        for p in procList("venc_b") { let s = ints(p, "size"); if s.count == 2, let n = p["name"] as? String { bBySize["\(s[0])x\(s[1])"] = n } }
        var ps: [String: SizeProcs] = [:]
        for p in procList("venc_a") {
            let s = ints(p, "size"), t = ints(p, "tile")
            guard s.count == 2, t.count == 2, let n = p["name"] as? String, let bn = bBySize["\(s[0])x\(s[1])"] else { continue }
            ps["\(s[0])x\(s[1])"] = SizeProcs(a: n, tw: t[0], th: t[1], b: bn)
        }
        procs = ps
    }

    /// Image sizes (width, height) this pack can encode.
    public var sizes: [(Int, Int)] {
        procs.keys.compactMap { k in
            let p = k.split(separator: "x").compactMap { Int($0) }
            return p.count == 2 ? (p[0], p[1]) : nil
        }.sorted { $0.0 * 10000 + $0.1 < $1.0 * 10000 + $1.1 }
    }

    static func starts(_ n: Int, _ t: Int, _ step: Int) -> [Int] {
        if n <= t { return [0] }
        return Array(Swift.stride(from: 0, to: n - t, by: step)) + [n - t]
    }

    /// img: planar RGBA [4, height, width] in [-1, 1] (alpha +1 for opaque images).
    /// Returns normalised latents [S, 64] (S = (height/16) * (width/16), token-major: the layout of the DiT latents
    /// and of VAEDecoder.decode(lat:)).
    public func encode(image img: [Float], width: Int, height: Int, progress: ((Double) -> Void)? = nil) throws -> [Float] {
        guard let sp = procs["\(width)x\(height)"] else {
            throw QIError.input("VAE encoder: size \(width)x\(height) not converted (have \(sizes.map { "\($0.0)x\($0.1)" }.joined(separator: ", ")))")
        }
        guard img.count == 4 * width * height else { throw QIError.input("VAE encoder: image must be [4, \(height), \(width)]") }
        let M = margin, TW = sp.tw, TH = sp.th
        let ys = VAEEncoder.starts(height, TH, TH - 2 * M), xs = VAEEncoder.starts(width, TW, TW - 2 * M)
        let H4 = height / 4, W4 = width / 4, th4 = TH / 4, tw4 = TW / 4
        var feat = [Float16](repeating: 0, count: 192 * H4 * W4)
        var tile = [Float16](repeating: 0, count: 4 * TH * TW)
        let plane = width * height
        var done = 0
        let total = ys.count * xs.count + 1
        let inA = a[sp.a, "a_x"], outA = a[sp.a, "o_x"]
        for y0 in ys { for x0 in xs {
            img.withUnsafeBufferPointer { src in
                tile.withUnsafeMutableBufferPointer { dst in
                    for c in 0..<4 { for y in 0..<TH {
                        let s = c * plane + (y0 + y) * width + x0, d = (c * TH + y) * TW
                        for x in 0..<TW { dst[d + x] = Float16(src[s + x]) }
                    } }
                }
            }
            inA.write(tile)
            try a.eval(sp.a)
            let o = outA.readArray()   // [192, th4, tw4]
            // keep the tile interior; image-border sides keep everything
            let ya = y0 == ys.first! ? 0 : M / 4, yb = y0 == ys.last! ? th4 : (TH - M) / 4
            let xa = x0 == xs.first! ? 0 : M / 4, xb = x0 == xs.last! ? tw4 : (TW - M) / 4
            let oy = y0 / 4, ox = x0 / 4
            o.withUnsafeBufferPointer { s in
                feat.withUnsafeMutableBufferPointer { d in
                    for c in 0..<192 { for y in ya..<yb {
                        let si = (c * th4 + y) * tw4, di = (c * H4 + oy + y) * W4 + ox
                        for x in xa..<xb { d[di + x] = s[si + x] }
                    } }
                }
            }
            done += 1
            progress?(Double(done) / Double(total))
        } }
        b[sp.b, "a_x"].write(feat)
        try b.eval(sp.b)
        let z = b[sp.b, "o_z"].readArray()   // [64, h, w]
        let hw = (height / 16) * (width / 16)
        var lat = [Float](repeating: 0, count: hw * 64)
        for c in 0..<64 { for s in 0..<hw { lat[s * 64 + c] = Float(z[c * hw + s]) } }
        progress?(1)
        return lat
    }

    /// CGImage -> planar RGBA [4, height, width] in [-1, 1], resized (stretched) to width x height; straight alpha.
    public static func pixels(_ image: CGImage, width: Int, height: Int) -> [Float] {
        var px = [UInt8](repeating: 0, count: width * height * 4)
        let plane = width * height
        var out = [Float](repeating: 0, count: 4 * plane)
        // exact path for straight-alpha RGBA8 at the target size (e.g. our own generated PNGs, whose alpha is < 1):
        // drawing would premultiply in 8 bits and lose precision where alpha < 1
        if image.width == width, image.height == height, image.bitsPerComponent == 8, image.bitsPerPixel == 32,
           image.alphaInfo == .last || image.alphaInfo == .noneSkipLast,
           image.bitmapInfo.intersection(.byteOrderMask) == [] || image.bitmapInfo.contains(.byteOrder32Big),
           let data = image.dataProvider?.data, let bytes = CFDataGetBytePtr(data) {
            let rb = image.bytesPerRow, opaque = image.alphaInfo == .noneSkipLast
            for y in 0..<height { for x in 0..<width {
                let s = y * rb + x * 4, i = y * width + x
                for c in 0..<3 { out[c * plane + i] = Float(bytes[s + c]) / 127.5 - 1 }
                out[3 * plane + i] = opaque ? 1 : Float(bytes[s + 3]) / 127.5 - 1
            } }
            return out
        }
        // keep the file's RGB space (no colour conversion: the model sees the stored values, as PIL/sd.cpp do)
        let space = image.colorSpace.flatMap { $0.model == .rgb ? $0 : nil } ?? CGColorSpace(name: CGColorSpace.sRGB)!
        px.withUnsafeMutableBytes { buf in
            let ctx = CGContext(data: buf.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                                space: space,
                                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
            ctx.interpolationQuality = .high
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        }
        for i in 0..<plane {
            let a = Float(px[i * 4 + 3]) / 255
            for c in 0..<3 {
                var v = Float(px[i * 4 + c]) / 255
                if a > 0 && a < 1 { v = min(1, v / a) }   // un-premultiply
                out[c * plane + i] = v * 2 - 1
            }
            out[3 * plane + i] = a * 2 - 1
        }
        return out
    }

    public func encode(cgImage: CGImage, width: Int, height: Int, progress: ((Double) -> Void)? = nil) throws -> [Float] {
        try encode(image: VAEEncoder.pixels(cgImage, width: width, height: height), width: width, height: height, progress: progress)
    }
}
