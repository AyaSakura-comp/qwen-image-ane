import SwiftUI
import PhotosUI
import UIKit
import QwenImageCore

/// One annotation on the edit canvas, in normalised image coordinates (0...1), so it renders at any size.
struct Mark: Identifiable {
    enum Kind { case stroke, ellipse }
    let id = UUID()
    var kind: Kind
    var points: [CGPoint]          // stroke: the path; ellipse: [start corner, end corner]
    var color: Color
    var width: CGFloat             // fraction of the image's shorter side
}

@MainActor
final class EditState: ObservableObject {
    @Published var image: UIImage?
    @Published var references: [UIImage] = []     // extra photos ("image 2", "image 3") the instruction can refer to
    @Published var marks: [Mark] = []
    @Published var instruction = ""
    @Published var result: UIImage?
    @Published var showResult = true
    /// full-screen markup editor ("小畫家") is shown; set when a new photo is loaded
    @Published var markup = false

    /// Photos are kept upright, in sRGB and at most ~12 MP (a 48 MP shot would need ~200 MB per copy).
    func load(_ img: UIImage) { image = img.normalizedUp().limited(pixels: 12_200_000); marks = []; result = nil; markup = true }

    /// The picture sent to the model: the photo with the user's circles / strokes drawn into it (Qwen-Image-2.1 reads
    /// such annotations as "edit here"), resized to `size`.
    func annotated(size: CGSize) -> UIImage? {
        guard let image else { return nil }
        let r = UIGraphicsImageRenderer(size: size, format: { let f = UIGraphicsImageRendererFormat(); f.scale = 1; return f }())
        return r.image { ctx in
            image.draw(in: CGRect(origin: .zero, size: size))
            for m in marks { EditState.draw(m, in: ctx.cgContext, size: size) }
        }
    }

    static func draw(_ m: Mark, in c: CGContext, size: CGSize) {
        let lw = max(2, m.width * min(size.width, size.height))
        c.setStrokeColor(UIColor(m.color).cgColor); c.setLineWidth(lw); c.setLineCap(.round); c.setLineJoin(.round)
        let pts = m.points.map { CGPoint(x: $0.x * size.width, y: $0.y * size.height) }
        switch m.kind {
        case .stroke:
            guard let f = pts.first else { return }
            c.beginPath(); c.move(to: f); pts.dropFirst().forEach { c.addLine(to: $0) }; c.strokePath()
        case .ellipse:
            guard pts.count == 2 else { return }
            c.strokeEllipse(in: CGRect(x: min(pts[0].x, pts[1].x), y: min(pts[0].y, pts[1].y),
                                       width: abs(pts[1].x - pts[0].x), height: abs(pts[1].y - pts[0].y)))
        }
    }

    /// Edit sizes (the VAE-encoder pack has these and their 1/4-area references). All are ~3000 tokens = 24 chunks
    /// of 128, the A16's most efficient attention tiling: 3:2 1088x704, 4:3 1024x768 (iPhone photos), 1:1 864x864.
    static let sizes: [CGSize] = [CGSize(width: 1088, height: 704), CGSize(width: 704, height: 1088), CGSize(width: 1024, height: 768),
                                  CGSize(width: 768, height: 1024), CGSize(width: 864, height: 864)]
    var targetSize: CGSize {
        guard let image else { return CGSize(width: 1024, height: 768) }
        let ar = image.size.width / max(image.size.height, 1)
        return EditState.sizes.min { abs(log($0.width / $0.height / ar)) < abs(log($1.width / $1.height / ar)) }!
    }

    /// Region of the photo (pixels, top-left origin) that is centre-cropped to the edit aspect ratio.
    var cropRect: CGRect {
        guard let image else { return .zero }
        let ts = targetSize, ar = ts.width / ts.height
        var crop = CGRect(origin: .zero, size: image.size)
        if image.size.width / image.size.height > ar { crop.size.width = image.size.height * ar; crop.origin.x = (image.size.width - crop.width) / 2 }
        else { crop.size.height = image.size.width / ar; crop.origin.y = (image.size.height - crop.height) / 2 }
        return crop
    }

    static func srgbFormat() -> UIGraphicsImageRendererFormat {
        let f = UIGraphicsImageRendererFormat(); f.scale = 1; f.preferredRange = .standard   // 8-bit sRGB, as the model was trained
        return f
    }

    /// The annotated photo centre-cropped to the target aspect ratio and resized to the target size (sRGB).
    func annotatedCropped() -> UIImage? {
        guard let image else { return nil }
        let full = annotated(size: image.size) ?? image
        let ts = targetSize, crop = cropRect
        return UIGraphicsImageRenderer(size: ts, format: EditState.srgbFormat()).image { _ in
            full.draw(in: CGRect(x: -crop.minX * ts.width / crop.width, y: -crop.minY * ts.height / crop.height,
                                 width: image.size.width * ts.width / crop.width, height: image.size.height * ts.height / crop.height))
        }
    }

    /// Puts the edit back into the full-resolution photo (only where the user marked, plus what the model changed
    /// nearby); nil without marks (global edits keep the model output).
    func compositor(input: UIImage) -> ((CGImage) -> CGImage?)? {
        guard let image, !marks.isEmpty, let inputCG = input.cgImage else { return nil }
        let crop = cropRect
        guard let orig = UIGraphicsImageRenderer(size: image.size, format: EditState.srgbFormat()).image(actions: { _ in
            image.draw(at: .zero) }).cgImage else { return nil }
        // masks at 1/4 of the crop size, marks mapped from photo-normalised to crop-local coordinates
        let ms = CGSize(width: (crop.width / 4).rounded(), height: (crop.height / 4).rounded())
        let short = min(ms.width, ms.height)
        func local(_ p: CGPoint) -> CGPoint {
            CGPoint(x: (p.x * image.size.width - crop.minX) / crop.width * ms.width, y: (p.y * image.size.height - crop.minY) / crop.height * ms.height)
        }
        func draw(grow: CGFloat, ellipseScale: CGFloat) -> CGImage? {
            let f = UIGraphicsImageRendererFormat(); f.scale = 1; f.preferredRange = .standard
            return UIGraphicsImageRenderer(size: ms, format: f).image { ctx in
                let c = ctx.cgContext
                c.setFillColor(UIColor.black.cgColor); c.fill(CGRect(origin: .zero, size: ms))
                c.setFillColor(UIColor.white.cgColor); c.setStrokeColor(UIColor.white.cgColor)
                c.setLineCap(.round); c.setLineJoin(.round)
                for m in marks {
                    let pts = m.points.map(local)
                    let lw = m.width * min(image.size.width, image.size.height) / crop.width * ms.width
                    switch m.kind {
                    case .ellipse:
                        guard pts.count == 2 else { continue }
                        var r = CGRect(x: min(pts[0].x, pts[1].x), y: min(pts[0].y, pts[1].y), width: abs(pts[1].x - pts[0].x), height: abs(pts[1].y - pts[0].y))
                        r = r.insetBy(dx: -r.width * (ellipseScale - 1) / 2 - grow - lw, dy: -r.height * (ellipseScale - 1) / 2 - grow - lw)
                        c.fillEllipse(in: r)
                    case .stroke:
                        guard let f0 = pts.first else { continue }
                        c.setLineWidth(lw + 2 * grow)
                        c.beginPath(); c.move(to: f0); pts.dropFirst().forEach { c.addLine(to: $0) }; c.strokePath()
                    }
                }
            }.cgImage
        }
        guard let mask = draw(grow: 0.03 * short, ellipseScale: 1), let region = draw(grow: 0.10 * short, ellipseScale: 1.8) else { return nil }
        return { edited in compositeEdit(original: orig, crop: crop, edited: edited, mask: mask, input: inputCG, region: region) }
    }
}

extension UIImage {
    /// Downscaled (keeping aspect) so that width x height <= `pixels`.
    func limited(pixels: CGFloat) -> UIImage {
        let n = size.width * size.height * scale * scale
        guard n > pixels else { return self }
        let k = (pixels / n).squareRoot()
        let f = UIGraphicsImageRendererFormat(); f.scale = 1
        let sz = CGSize(width: (size.width * scale * k).rounded(), height: (size.height * scale * k).rounded())
        return UIGraphicsImageRenderer(size: sz, format: f).image { _ in draw(in: CGRect(origin: .zero, size: sz)) }
    }

    /// Pixels in .up orientation (photos from the camera carry EXIF rotation).
    func normalizedUp() -> UIImage {
        guard imageOrientation != .up else { return self }
        let f = UIGraphicsImageRendererFormat(); f.scale = 1
        return UIGraphicsImageRenderer(size: size, format: f).image { _ in draw(in: CGRect(origin: .zero, size: size)) }
    }
}

struct EditView: View {
    @EnvironmentObject var model: GeneratorModel
    @ObservedObject var st: EditState
    @State private var pick: PhotosPickerItem?
    @State private var pickRef: PhotosPickerItem?
    @State private var showGalleryPicker = false
    @FocusState private var focused: Bool

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    if st.image == nil { sourcePicker } else { previewCard; referencesCard; instructionCard; editButton }
                }
                .padding(.horizontal, 16).padding(.bottom, 24)
            }
            .scrollDismissesKeyboard(.interactively)
            .background(Color(.systemGroupedBackground))
            .navigationTitle("編輯")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                if st.image != nil {
                    ToolbarItem(placement: .topBarLeading) {
                        Button { st.image = nil; st.marks = []; st.result = nil; st.references = [] } label: { Label("換一張", systemImage: "photo.badge.plus") }
                    }
                }
                ToolbarItemGroup(placement: .keyboard) { Spacer(); Button("完成") { focused = false } }
            }
            .onChange(of: pick) { _, it in load(it) { st.load($0) } }
            .onChange(of: pickRef) { _, it in load(it) { if st.references.count < 3 { st.references.append($0.normalizedUp()) } } }
            .sheet(isPresented: $showGalleryPicker) { GalleryPickerSheet(store: model.history) { st.load($0) } }
            .fullScreenCover(isPresented: $st.markup) { MarkupEditor(st: st) }
        }
    }

    private func load(_ item: PhotosPickerItem?, _ done: @escaping (UIImage) -> Void) {
        guard let item else { return }
        Task {
            if let d = try? await item.loadTransferable(type: Data.self), let img = UIImage(data: d) { done(img) }
            pick = nil; pickRef = nil
        }
    }

    var sourcePicker: some View {
        VStack(spacing: 14) {
            Image(systemName: "pencil.and.scribble").font(.system(size: 48)).foregroundStyle(.pink.opacity(0.7)).padding(.top, 40)
            Text("選一張圖，圈起來，說要改成什麼").font(.headline)
            Text("所有運算都在 iPhone 的 Neural Engine 上，照片不會離開手機").font(.caption).foregroundStyle(.secondary)
            PhotosPicker(selection: $pick, matching: .images) {
                Label("從相簿選照片", systemImage: "photo.on.rectangle").frame(maxWidth: .infinity).padding(.vertical, 6)
            }
            .buttonStyle(.borderedProminent).controlSize(.large)
            Button { showGalleryPicker = true } label: {
                Label("從作品選", systemImage: "square.grid.2x2").frame(maxWidth: .infinity).padding(.vertical, 6)
            }
            .buttonStyle(.bordered).controlSize(.large)
        }
        .padding(.horizontal, 8)
    }

    /// The photo with its marks (or the result); tap "標記" to reopen the markup editor.
    var previewCard: some View {
        let showingResult = st.result != nil && st.showResult
        let img = showingResult ? st.result! : st.image!
        return VStack(spacing: 8) {
            ZStack {
                Image(uiImage: img).resizable().scaledToFit()
                if !showingResult { MarksOverlay(marks: st.marks, drawing: nil) }
            }
            .clipShape(RoundedRectangle(cornerRadius: 16))
            .overlay(alignment: .bottomTrailing) {
                if !showingResult {
                    Button { st.markup = true } label: {
                        Label(st.marks.isEmpty ? "標記要改的地方" : "修改標記", systemImage: "pencil.tip.crop.circle")
                            .font(.subheadline.weight(.semibold)).padding(.horizontal, 12).padding(.vertical, 8)
                            .background(.ultraThinMaterial, in: Capsule())
                    }
                    .padding(10)
                }
            }
            if st.result != nil {
                Picker("", selection: $st.showResult) { Text("編輯前").tag(false); Text("編輯後").tag(true) }.pickerStyle(.segmented)
            }
            if st.marks.isEmpty && st.result == nil {
                Text("還沒有標記：也可以不標記，直接用文字說要改什麼").font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    var referencesCard: some View {
        Card {
            HStack {
                Label("參考照片（選用）", systemImage: "person.crop.square.badge.camera").font(.subheadline.weight(.semibold))
                Spacer()
                PhotosPicker(selection: $pickRef, matching: .images) { Image(systemName: "plus.circle.fill").font(.title3) }
                    .disabled(st.references.count >= 3)
            }
            if st.references.isEmpty {
                Text("例如加入自己的貓，然後說「把圈起來的杯子換成圖2的貓」").font(.caption).foregroundStyle(.secondary)
            } else {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(Array(st.references.enumerated()), id: \.offset) { i, r in
                            Image(uiImage: r).resizable().scaledToFill().frame(width: 72, height: 72).clipShape(RoundedRectangle(cornerRadius: 10))
                                .overlay(alignment: .topLeading) {
                                    Text("圖\(i + 2)").font(.caption2.bold()).padding(4).background(.ultraThinMaterial, in: Capsule()).padding(4)
                                }
                                .overlay(alignment: .topTrailing) {
                                    Button { st.references.remove(at: i) } label: { Image(systemName: "xmark.circle.fill").foregroundStyle(.white, .black.opacity(0.5)) }.padding(2)
                                }
                        }
                    }
                }
            }
        }
    }

    var instructionCard: some View {
        Card {
            Label("要改成什麼", systemImage: "text.bubble").font(.subheadline.weight(.semibold))
            TextField("例如：把圈起來的杯子換成一隻白色小貓", text: $st.instruction, axis: .vertical)
                .lineLimit(2...5).focused($focused)
            Text(String(format: "輸出 %.0f×%.0f", st.targetSize.width, st.targetSize.height)).font(.caption2).foregroundStyle(.secondary)
        }
    }

    var editButton: some View {
        VStack(spacing: 8) {
            Button {
                focused = false
                guard let ann = st.annotatedCropped() else { return }
                model.edit(image: ann, references: st.references, instruction: st.instruction,
                           composite: st.compositor(input: ann)) { st.result = $0; st.showResult = true }
            } label: {
                Label(model.running ? model.stage : "開始編輯", systemImage: "wand.and.stars")
                    .font(.headline).frame(maxWidth: .infinity).padding(.vertical, 8)
            }
            .buttonStyle(.borderedProminent).controlSize(.large)
            .disabled(model.running || st.instruction.trimmingCharacters(in: .whitespaces).isEmpty)
            if model.running { ProgressView(value: model.fraction).tint(.pink) }
            if let msg = model.editNote { Text(msg).font(.caption).foregroundStyle(.secondary) }
        }
    }
}

/// Pick one of the earlier creations as the image to edit.
struct GalleryPickerSheet: View {
    @ObservedObject var store: HistoryStore
    let picked: (UIImage) -> Void
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        NavigationStack {
            ScrollView {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 100), spacing: 4)], spacing: 4) {
                    ForEach(store.items) { it in
                        Color.clear.aspectRatio(1, contentMode: .fit)
                            .overlay { ThumbView(url: store.url(it)) }
                            .clipShape(RoundedRectangle(cornerRadius: 6))
                            .onTapGesture {
                                if let img = UIImage(contentsOfFile: store.url(it).path) { picked(img) }
                                dismiss()
                            }
                    }
                }
                .padding(4)
            }
            .navigationTitle("選一張作品").navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .topBarTrailing) { Button("取消") { dismiss() } } }
        }
    }
}

/// Draws the marks (normalised coordinates) over whatever size it is given.
struct MarksOverlay: View {
    let marks: [Mark]
    let drawing: Mark?
    var body: some View {
        Canvas { ctx, size in
            for m in marks + (drawing.map { [$0] } ?? []) {
                var p = Path()
                let pts = m.points.map { CGPoint(x: $0.x * size.width, y: $0.y * size.height) }
                if m.kind == .stroke, let f = pts.first { p.move(to: f); pts.dropFirst().forEach { p.addLine(to: $0) } }
                if m.kind == .ellipse, pts.count == 2 {
                    p.addEllipse(in: CGRect(x: min(pts[0].x, pts[1].x), y: min(pts[0].y, pts[1].y),
                                            width: abs(pts[1].x - pts[0].x), height: abs(pts[1].y - pts[0].y)))
                }
                ctx.stroke(p, with: .color(m.color), style: StrokeStyle(lineWidth: max(2, m.width * min(size.width, size.height)), lineCap: .round, lineJoin: .round))
            }
        }
        .allowsHitTesting(false)
    }
}

/// Full-screen "小畫家": circle or paint over the parts of the photo to change.
struct MarkupEditor: View {
    @ObservedObject var st: EditState
    @Environment(\.dismiss) private var dismiss
    @State private var tool: Mark.Kind = .ellipse
    @State private var color: Color = .red
    @State private var width: CGFloat = 0.012
    @State private var drawing: Mark?
    @State private var original: [Mark] = []
    private let colors: [Color] = [.red, .yellow, .cyan, .white, .black]

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            VStack(spacing: 0) {
                HStack {
                    Button("取消") { st.marks = original; dismiss() }
                    Spacer()
                    Text("標記要修改的地方").font(.headline)
                    Spacer()
                    Button("完成") { dismiss() }.fontWeight(.semibold)
                }
                .padding(.horizontal, 16).padding(.vertical, 12)
                .foregroundStyle(.white)

                Spacer(minLength: 0)
                if let img = st.image {
                    GeometryReader { g in
                        let fit = fitSize(img.size, in: g.size)
                        ZStack {
                            Image(uiImage: img).resizable().frame(width: fit.width, height: fit.height)
                            MarksOverlay(marks: st.marks, drawing: drawing).frame(width: fit.width, height: fit.height)
                        }
                        .frame(width: fit.width, height: fit.height)
                        .contentShape(Rectangle())
                        .gesture(DragGesture(minimumDistance: 0).onChanged { v in
                            let p = CGPoint(x: min(max(v.location.x / fit.width, 0), 1), y: min(max(v.location.y / fit.height, 0), 1))
                            if drawing == nil {
                                let s0 = CGPoint(x: v.startLocation.x / fit.width, y: v.startLocation.y / fit.height)
                                drawing = Mark(kind: tool, points: [s0], color: color, width: width)
                            }
                            if tool == .stroke { drawing!.points.append(p) } else { drawing!.points = [drawing!.points[0], p] }
                        }.onEnded { _ in
                            if let d = drawing, d.points.count > 1 { st.marks.append(d) }
                            drawing = nil
                        })
                        .position(x: g.size.width / 2, y: g.size.height / 2)
                    }
                }
                Spacer(minLength: 0)

                VStack(spacing: 12) {
                    Text(tool == .ellipse ? "拖曳畫一個圈，把要改的東西圈起來" : "用畫筆塗出要改的範圍")
                        .font(.footnote).foregroundStyle(.white.opacity(0.7))
                    HStack(spacing: 16) {
                        Picker("", selection: $tool) {
                            Label("圈選", systemImage: "circle.dashed").tag(Mark.Kind.ellipse)
                            Label("畫筆", systemImage: "scribble").tag(Mark.Kind.stroke)
                        }
                        .pickerStyle(.segmented).frame(width: 150)
                        Spacer()
                        Button { _ = st.marks.popLast() } label: { Image(systemName: "arrow.uturn.backward").font(.title3) }
                            .disabled(st.marks.isEmpty)
                        Button { st.marks.removeAll() } label: { Image(systemName: "trash").font(.title3) }
                            .disabled(st.marks.isEmpty)
                    }
                    HStack(spacing: 14) {
                        ForEach(colors, id: \.self) { c in
                            Circle().fill(c).frame(width: 28, height: 28)
                                .overlay(Circle().stroke(Color.white.opacity(color == c ? 1 : 0.3), lineWidth: color == c ? 3 : 1))
                                .onTapGesture { color = c }
                        }
                        Spacer()
                        Image(systemName: "lineweight").foregroundStyle(.white.opacity(0.7))
                        Slider(value: $width, in: 0.004...0.03).frame(width: 110)
                    }
                }
                .padding(16)
                .background(.ultraThinMaterial.opacity(0.6))
                .environment(\.colorScheme, .dark)
                .tint(.pink)
            }
        }
        .onAppear { original = st.marks }
        .statusBarHidden()
    }

    private func fitSize(_ img: CGSize, in box: CGSize) -> CGSize {
        let s = min(box.width / max(img.width, 1), box.height / max(img.height, 1))
        return CGSize(width: img.width * s, height: img.height * s)
    }
}
