import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

/// Qwen-Image-2.1 VAE decoder on the ANE: 6 programs per tile size; larger images are decoded in overlapping
/// tiles (overlap blended linearly), as diffusers' tiled_decode does.
public final class VAEDecoder {
    let m: StageManifest
    public init(dir: URL) throws { m = try StageManifest(dir: dir) }

    static func starts(_ n: Int, _ t: Int, _ step: Int) -> [Int] {
        if n <= t { return [0] }
        return Array(Swift.stride(from: 0, to: n - t, by: step)) + [n - t]
    }

    /// lat [S, 64] (normalised latents) -> RGBA float image [4, height, width] in [-1, 1].
    public func decode(lat: [Float], width: Int, height: Int, tile: Int = 512, overlap: Int = 8,
                       progress: ((Double) -> Void)? = nil) throws -> [Float] {
        let hh = height / 16, ww = width / 16
        let mean = m.doubles("latents_mean").map { Float($0) }, std = m.doubles("latents_std").map { Float($0) }
        guard mean.count == 64, std.count == 64 else { throw QIError.badModel("vae manifest lacks latents_mean/std") }
        var tsize = tile
        if hh == ww, m.programs["vae\(width)_mid"] != nil { tsize = width }
        let tl = tsize / 16
        let names = ["mid", "up0", "up1", "up2", "up3", "up4"].map { "vae\(tsize)_\($0)" }
        let progs = try names.map { try Program(entry: try m.entry($0), dir: m.dir) }
        let ys = VAEDecoder.starts(hh, tl, tl - overlap), xs = VAEDecoder.starts(ww, tl, tl - overlap)
        var out = [Float](repeating: 0, count: 4 * height * width)
        var wsum = [Float](repeating: 0, count: height * width)
        let P = tl * 16, f = overlap * 16
        var ramp = [Float](repeating: 1, count: P)
        for i in 0..<f { ramp[i] = (Float(i) + 0.5) / Float(f); ramp[P - 1 - i] = ramp[i] }
        var done = 0
        for y0 in ys { for x0 in xs {
            // de-normalised latent tile [64, tl, tl] (edge-padded when the image is smaller than a tile)
            var z = [Float16](repeating: 0, count: 64 * tl * tl)
            for c in 0..<64 {
                let sc = std[c], mc = mean[c]
                for y in 0..<tl {
                    let sy = min(y0 + y, hh - 1)
                    for x in 0..<tl {
                        let sx = min(x0 + x, ww - 1)
                        let v: Float = lat[(sy * ww + sx) * 64 + c] * sc + mc
                        z[(c * tl + y) * tl + x] = Float16(v)
                    }
                }
            }
            var cur = z
            for p in progs {
                let inName = p.entry.procs[0].inputs[0].name
                p["p0_main", inName].write(cur)
                try p.eval("p0_main")
                cur = p["p0_main", "o_x"].readArray()
            }
            var wy = ramp, wx = ramp
            if y0 == 0 { for i in 0..<f { wy[i] = 1 } }
            if y0 == ys.last! { for i in 0..<f { wy[P - 1 - i] = 1 } }
            if x0 == 0 { for i in 0..<f { wx[i] = 1 } }
            if x0 == xs.last! { for i in 0..<f { wx[P - 1 - i] = 1 } }
            let py = y0 * 16, px = x0 * 16
            for y in 0..<min(P, height - py) { for x in 0..<min(P, width - px) {
                let w = wy[y] * wx[x]
                let o = (py + y) * width + px + x
                wsum[o] += w
                for c in 0..<4 { out[c * height * width + o] += Float(cur[(c * P + y) * P + x]) * w }
            } }
            done += 1
            progress?(Double(done) / Double(ys.count * xs.count))
        } }
        for c in 0..<4 { for o in 0..<(height * width) { out[c * height * width + o] /= wsum[o] } }
        return out
    }
}

/// [4, H, W] in [-1, 1] -> CGImage (RGBA, straight alpha). crop: centre crop to (w, h).
public func makeImage(_ img: [Float], width: Int, height: Int, crop: (Int, Int)? = nil, flattenAlpha: Bool = false) -> CGImage? {
    let (cw, ch) = crop ?? (width, height)
    let ox = (width - cw) / 2, oy = (height - ch) / 2
    var px = [UInt8](repeating: 0, count: cw * ch * 4)
    let plane = width * height
    for y in 0..<ch { for x in 0..<cw {
        let o = (y + oy) * width + x + ox
        let a = max(0, min(1, (img[3 * plane + o] + 1) / 2))
        for c in 0..<3 {
            var v = max(0, min(1, (img[c * plane + o] + 1) / 2))
            if flattenAlpha { v = v * a + (1 - a) }
            px[(y * cw + x) * 4 + c] = UInt8((v * 255).rounded())
        }
        px[(y * cw + x) * 4 + 3] = flattenAlpha ? 255 : UInt8((a * 255).rounded())
    } }
    let provider = CGDataProvider(data: Data(px) as CFData)!
    return CGImage(width: cw, height: ch, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: cw * 4,
                   space: CGColorSpace(name: CGColorSpace.sRGB)!,
                   bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                   provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
}

public func writePNG(_ image: CGImage, to url: URL) throws {
    guard let d = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw QIError.input("cannot write \(url.path)")
    }
    CGImageDestinationAddImage(d, image, nil)
    guard CGImageDestinationFinalize(d) else { throw QIError.input("PNG encode failed") }
}
