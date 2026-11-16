import Foundation
import CoreGraphics
import CoreImage

/// Puts an edit back into the full-resolution photo: the model edits a ~0.75 MP crop, so only the region the user
/// marked (soft mask) is taken from the (upscaled) edit and everything else keeps the original pixels.
///   original: full photo (upright); crop: the region (in original pixels, top-left origin) that was resized to the
///   edit size; edited: the model output for that crop; mask: grayscale, crop-sized, white = take the edit
///   (top-left origin, i.e. an upright image). Output is sRGB 8-bit, size of the original.
/// - input / region (optional): the model's input image (same size as `edited`) and a grayscale "search region" mask
///   (crop-sized, generous area around the marks). Pixels the model actually changed (|edited - input| above a
///   threshold, dilated) inside `region` are added to `mask`, so an object drawn larger than the user's circle is
///   not cut off, while small global colour drifts elsewhere are ignored.
public func compositeEdit(original: CGImage, crop: CGRect, edited: CGImage, mask: CGImage, input: CGImage? = nil,
                          region: CGImage? = nil, featherFraction: Double = 0.012, threshold: Double = 0.09) -> CGImage? {
    let W = CGFloat(original.width), H = CGFloat(original.height)
    let srgb = CGColorSpace(name: CGColorSpace.sRGB)!
    let ctx = CIContext(options: [.workingColorSpace: srgb, .outputColorSpace: srgb])
    let orig = CIImage(cgImage: original)
    // Core Image: bottom-left origin
    let cropCI = CGRect(x: crop.minX, y: H - crop.maxY, width: crop.width, height: crop.height)
    let sx = crop.width / CGFloat(edited.width)
    var up = CIImage(cgImage: edited)
    if let f = CIFilter(name: "CILanczosScaleTransform") {
        f.setValue(up, forKey: kCIInputImageKey)
        f.setValue(sx, forKey: kCIInputScaleKey)
        f.setValue(crop.height / CGFloat(edited.height) / sx, forKey: kCIInputAspectRatioKey)
        up = f.outputImage ?? up
    }
    up = up.transformed(by: CGAffineTransform(translationX: cropCI.minX, y: cropCI.minY))
    var m = CIImage(cgImage: mask)
    m = m.transformed(by: CGAffineTransform(scaleX: crop.width / CGFloat(mask.width), y: crop.height / CGFloat(mask.height)))
    if let input, let region, let dm = changedMask(edited: edited, input: input, threshold: threshold) {
        // changed pixels (model resolution) -> crop size, restricted to the search region, united with the marks
        var d = dm.transformed(by: CGAffineTransform(scaleX: crop.width / CGFloat(edited.width), y: crop.height / CGFloat(edited.height)))
        let rg = CIImage(cgImage: region).transformed(by: CGAffineTransform(scaleX: crop.width / CGFloat(region.width), y: crop.height / CGFloat(region.height)))
        d = d.applyingFilter("CIMultiplyCompositing", parameters: [kCIInputBackgroundImageKey: rg])
        m = m.applyingFilter("CIMaximumCompositing", parameters: [kCIInputBackgroundImageKey: d])
    }
    let r = featherFraction * Double(min(crop.width, crop.height))
    m = m.clampedToExtent().applyingGaussianBlur(sigma: r).cropped(to: CGRect(origin: .zero, size: crop.size))
    m = m.transformed(by: CGAffineTransform(translationX: cropCI.minX, y: cropCI.minY))
    guard let blend = CIFilter(name: "CIBlendWithMask") else { return nil }
    blend.setValue(up.cropped(to: cropCI), forKey: kCIInputImageKey)
    blend.setValue(orig, forKey: kCIInputBackgroundImageKey)
    blend.setValue(m, forKey: kCIInputMaskImageKey)
    guard let out = blend.outputImage?.cropped(to: CGRect(x: 0, y: 0, width: W, height: H)) else { return nil }
    return ctx.createCGImage(out, from: CGRect(x: 0, y: 0, width: W, height: H), format: .RGBA8, colorSpace: srgb)
}

/// White where the edit differs from its input (max channel difference > threshold), dilated a little.
func changedMask(edited: CGImage, input: CGImage, threshold: Double) -> CIImage? {
    let e = CIImage(cgImage: edited)
    let i = CIImage(cgImage: input).transformed(by: CGAffineTransform(scaleX: CGFloat(edited.width) / CGFloat(input.width),
                                                                       y: CGFloat(edited.height) / CGFloat(input.height)))
    let diff = e.applyingFilter("CIDifferenceBlendMode", parameters: [kCIInputBackgroundImageKey: i])
        .applyingFilter("CIMaximumComponent")
        .applyingGaussianBlur(sigma: 1.5).cropped(to: e.extent)
    let th = diff.applyingFilter("CIColorThreshold", parameters: ["inputThreshold": threshold])
    let r = 0.012 * Double(min(edited.width, edited.height))
    return th.applyingFilter("CIMorphologyMaximum", parameters: [kCIInputRadiusKey: r]).cropped(to: e.extent)
}
