import SwiftUI
import ImageIO
import UIKit

/// One generated image: the PNG in Documents/outputs plus a sidecar JSON with how it was made.
struct HistoryItem: Identifiable, Codable, Hashable {
    var file: String                 // PNG file name in Documents/outputs
    var prompt: String               // as typed
    var enhancedPrompt: String?      // Gemma rewrite actually sent to the model
    var width: Int
    var height: Int
    var seed: UInt64
    var seconds: Double?             // total generation time
    var date: Date
    var id: String { file }
}

@MainActor
final class HistoryStore: ObservableObject {
    @Published private(set) var items: [HistoryItem] = []
    let dir: URL

    init(dir: URL) {
        self.dir = dir
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        reload()
    }

    func url(_ it: HistoryItem) -> URL { dir.appendingPathComponent(it.file) }
    private func sidecar(_ file: String) -> URL { dir.appendingPathComponent((file as NSString).deletingPathExtension + ".json") }

    func reload() {
        let fm = FileManager.default
        let pngs = ((try? fm.contentsOfDirectory(atPath: dir.path)) ?? []).filter { $0.hasSuffix(".png") && !$0.hasPrefix("._") }
        let dec = JSONDecoder(); dec.dateDecodingStrategy = .iso8601
        var out: [HistoryItem] = []
        for f in pngs {
            if let d = try? Data(contentsOf: sidecar(f)), let it = try? dec.decode(HistoryItem.self, from: d) { out.append(it); continue }
            // older images without metadata: qimg_<W>x<H>_s<seed>_<unix>.png
            let parts = (f as NSString).deletingPathExtension.split(separator: "_")
            let wh = parts.count > 1 ? parts[1].split(separator: "x").compactMap { Int($0) } : []
            let seed = parts.count > 2 ? UInt64(parts[2].dropFirst()) ?? 0 : 0
            let ts = parts.count > 3 ? Double(parts[3]) ?? 0 : 0
            let date = ts > 0 ? Date(timeIntervalSince1970: ts)
                : ((try? fm.attributesOfItem(atPath: dir.appendingPathComponent(f).path))?[.modificationDate] as? Date ?? Date())
            out.append(HistoryItem(file: f, prompt: "", enhancedPrompt: nil, width: wh.first ?? 0, height: wh.last ?? 0,
                                   seed: seed, seconds: nil, date: date))
        }
        items = out.sorted { $0.date > $1.date }
    }

    func add(_ it: HistoryItem) {
        let enc = JSONEncoder(); enc.dateEncodingStrategy = .iso8601; enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try? enc.encode(it).write(to: sidecar(it.file))
        items.removeAll { $0.file == it.file }
        items.insert(it, at: 0)
    }

    func delete(_ it: HistoryItem) {
        try? FileManager.default.removeItem(at: url(it))
        try? FileManager.default.removeItem(at: sidecar(it.file))
        Thumbs.shared.forget(url(it))
        items.removeAll { $0.file == it.file }
    }
}

/// Downscaled thumbnails via ImageIO (no full-size decode), cached.
final class Thumbs {
    static let shared = Thumbs()
    private let cache = NSCache<NSURL, UIImage>()
    func image(_ url: URL, maxPixel: Int) -> UIImage? {
        let key = NSURL(string: url.absoluteString + "#\(maxPixel)")!
        if let i = cache.object(forKey: key) { return i }
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                     kCGImageSourceThumbnailMaxPixelSize: maxPixel,
                                     kCGImageSourceCreateThumbnailWithTransform: true]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
        let img = UIImage(cgImage: cg)
        cache.setObject(img, forKey: key)
        return img
    }
    func forget(_ url: URL) { cache.removeAllObjects() }
}

/// Async thumbnail view.
struct ThumbView: View {
    let url: URL
    var maxPixel = 400
    @State private var img: UIImage?
    var body: some View {
        ZStack {
            Rectangle().fill(Color(.secondarySystemBackground))
            if let img { Image(uiImage: img).resizable().scaledToFill() }
            else { ProgressView() }
        }
        .task(id: url) {
            let u = url, m = maxPixel
            img = await Task.detached(priority: .userInitiated) { Thumbs.shared.image(u, maxPixel: m) }.value
        }
    }
}
