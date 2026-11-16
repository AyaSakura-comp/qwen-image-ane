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
    /// profiling: stage seconds (text_encoder, dit_text, denoise, step1..8, phase_qkv/attn/post/copy, vae, gemma_*)
    var timings: [String: Double]? = nil
    var thermalStart: Int? = nil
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
        let pngs = ((try? fm.contentsOfDirectory(atPath: dir.path)) ?? []).filter { ($0.hasSuffix(".png") || $0.hasSuffix(".jpg")) && !$0.hasPrefix("._") }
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
                                   seed: seed, seconds: nil, date: date, timings: nil))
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

/// Profiling breakdown of one generation (kept with every image).
struct ProfileView: View {
    let timings: [String: Double]
    let width: Int, height: Int
    var thermalStart: Int? = nil
    @State private var showRaw = false

    private func v(_ k: String) -> Double { timings[k] ?? 0 }
    private var steps: [Double] { (1...16).compactMap { timings["step\($0)"] } }

    /// FLOPs per denoise step of each phase (Qwen-Image-2.1 DiT: 32 blocks, 4096 hidden, 12288 FFN).
    private var flops: (qkv: Double, post: Double, attn: Double) {
        let S = Double((width / 16) * (height / 16)), T = S + 100, H = 4096.0, F = 12288.0
        return (2 * 3 * H * H * S * 32, 2 * (H * H + 3 * H * F) * S * 32, 4 * S * T * H * 32)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            // stage bar
            let stages: [(String, Double, Color)] = [
                ("Gemma", v("gemma_load") + v("gemma_enhance"), .purple),
                ("文字編碼", v("text_encoder"), .blue),
                ("文字前綴", v("dit_text"), .teal),
                ("去噪", v("denoise"), .pink),
                ("VAE", v("vae"), .orange),
            ].filter { $0.1 > 0.05 }
            let total = max(stages.reduce(0) { $0 + $1.1 }, 1e-3)
            HStack {
                Text("總時間").font(.caption.weight(.semibold))
                Spacer()
                Text(String(format: "%.1f 秒", v("total") + v("gemma_load") + v("gemma_enhance"))).font(.caption.monospacedDigit().weight(.semibold))
            }
            GeometryReader { g in
                HStack(spacing: 1) {
                    ForEach(stages, id: \.0) { s in
                        Rectangle().fill(s.2).frame(width: max(2, g.size.width * s.1 / total))
                    }
                }
            }
            .frame(height: 12).clipShape(Capsule())
            FlowRow(stages.map { s in (s.0, String(format: "%.1fs", s.1), s.2) })

            if !steps.isEmpty {
                Divider()
                HStack {
                    Text("每一步（\(steps.count) 步）").font(.caption.weight(.semibold))
                    Spacer()
                    Text(String(format: "平均 %.2f 秒", steps.reduce(0, +) / Double(steps.count))).font(.caption.monospacedDigit())
                }
                let mx = steps.max() ?? 1
                HStack(alignment: .bottom, spacing: 4) {
                    ForEach(Array(steps.enumerated()), id: \.offset) { i, s in
                        VStack(spacing: 2) {
                            Text(String(format: "%.1f", s)).font(.system(size: 9).monospacedDigit()).foregroundStyle(.secondary)
                            RoundedRectangle(cornerRadius: 3).fill(Color.pink.opacity(0.75)).frame(height: max(4, 54 * s / mx))
                            Text("\(i + 1)").font(.system(size: 9)).foregroundStyle(.secondary)
                        }
                        .frame(maxWidth: .infinity)
                    }
                }
            }

            if v("phase_qkv") > 0 {
                Divider()
                Text("去噪內部（每步平均，等效算力）").font(.caption.weight(.semibold))
                let n = Double(max(steps.count, 1)), f = flops
                let rows: [(String, Double, Double?)] = [
                    ("qkv", v("phase_qkv") / n, f.qkv), ("attention", v("phase_attn") / n, f.attn),
                    ("post (wo+FFN)", v("phase_post") / n, f.post), ("複製", v("phase_copy") / n, nil),
                ]
                ForEach(rows, id: \.0) { r in
                    HStack {
                        Text(r.0).font(.caption)
                        Spacer()
                        Text(String(format: "%.2f s", r.1)).font(.caption.monospacedDigit())
                        Text(r.2.map { String(format: "%5.1f TFLOPS", $0 / max(r.1, 1e-6) / 1e12) } ?? "")
                            .font(.caption.monospacedDigit()).foregroundStyle(.secondary).frame(width: 96, alignment: .trailing)
                    }
                }
            }

            Divider()
            HStack(spacing: 12) {
                if v("block_loads") > 0 { Text(String(format: "載入 block %.1fs（等待 %.1fs）", v("block_loads"), v("block_wait"))) }
                if let t0 = thermalStart, let t1 = timings["thermal_end"] { Text("溫度 \(Self.thermal(t0)) → \(Self.thermal(Int(t1)))") }
                if v("gemma_tok_s") > 0 { Text(String(format: "Gemma %.0f tok/s", v("gemma_tok_s"))) }
            }
            .font(.caption2).foregroundStyle(.secondary)

            DisclosureGroup(isExpanded: $showRaw) {
                let raw = timings.sorted { $0.key < $1.key }.map { String(format: "%@ %.3f", $0.key, $0.value) }.joined(separator: "\n")
                VStack(alignment: .leading, spacing: 6) {
                    Text(raw).font(.caption2.monospaced()).textSelection(.enabled)
                    Button { UIPasteboard.general.string = raw } label: { Label("複製原始數據", systemImage: "doc.on.doc").font(.caption) }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            } label: { Text("原始數據").font(.caption) }
        }
    }

    static func thermal(_ t: Int) -> String { ["正常", "溫", "熱", "過熱"][max(0, min(3, t))] }
}

/// Wrapping legend row.
struct FlowRow: View {
    let items: [(String, String, Color)]
    init(_ items: [(String, String, Color)]) { self.items = items }
    var body: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 96), alignment: .leading)], alignment: .leading, spacing: 4) {
            ForEach(items, id: \.0) { it in
                HStack(spacing: 4) {
                    Circle().fill(it.2).frame(width: 7, height: 7)
                    Text("\(it.0) \(it.1)").font(.caption2.monospacedDigit())
                }
            }
        }
    }
}
