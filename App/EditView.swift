import SwiftUI
import PhotosUI
import UIKit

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

    func load(_ img: UIImage) { image = img.normalizedUp(); marks = []; result = nil }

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

    /// Edit sizes (the VAE-encoder pack has exactly these): the one closest to the photo's aspect ratio.
    static let sizes: [CGSize] = [CGSize(width: 1088, height: 736), CGSize(width: 736, height: 1088), CGSize(width: 1024, height: 1024),
                                  CGSize(width: 1024, height: 768), CGSize(width: 768, height: 1024)]
    var targetSize: CGSize {
        guard let image else { return CGSize(width: 1024, height: 1024) }
        let ar = image.size.width / max(image.size.height, 1)
        return EditState.sizes.min { abs(log($0.width / $0.height / ar)) < abs(log($1.width / $1.height / ar)) }!
    }

    /// The annotated photo centre-cropped to the target aspect ratio and resized to the target size.
    func annotatedCropped() -> UIImage? {
        guard let image else { return nil }
        let full = annotated(size: image.size) ?? image
        let ts = targetSize, ar = ts.width / ts.height
        var crop = CGRect(origin: .zero, size: image.size)
        if image.size.width / image.size.height > ar { crop.size.width = image.size.height * ar; crop.origin.x = (image.size.width - crop.width) / 2 }
        else { crop.size.height = image.size.width / ar; crop.origin.y = (image.size.height - crop.height) / 2 }
        let f = UIGraphicsImageRendererFormat(); f.scale = 1
        return UIGraphicsImageRenderer(size: ts, format: f).image { _ in
            full.draw(in: CGRect(x: -crop.minX * ts.width / crop.width, y: -crop.minY * ts.height / crop.height,
                                 width: image.size.width * ts.width / crop.width, height: image.size.height * ts.height / crop.height))
        }
    }
}

extension UIImage {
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
    @State private var tool: Mark.Kind = .ellipse
    @State private var color: Color = .red
    @State private var width: CGFloat = 0.012
    @State private var drawing: Mark?
    @State private var showGalleryPicker = false
    @FocusState private var focused: Bool
    private let colors: [Color] = [.red, .yellow, .cyan, .white]

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    if st.image == nil { sourcePicker } else { canvasCard; toolbar; referencesCard; instructionCard; editButton }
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

    // The photo with the annotations; drag to draw (circle tool: drag a box, brush: free stroke).
    var canvasCard: some View {
        let img = (st.result != nil && st.showResult) ? st.result! : st.image!
        return VStack(spacing: 8) {
            GeometryReader { g in
                let sz = g.size
                ZStack {
                    Image(uiImage: img).resizable().scaledToFill().frame(width: sz.width, height: sz.height).clipped()
                    if !(st.result != nil && st.showResult) {
                        Canvas { ctx, size in
                            for m in st.marks + (drawing.map { [$0] } ?? []) {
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
                        .gesture(DragGesture(minimumDistance: 0).onChanged { v in
                            let p = CGPoint(x: min(max(v.location.x / sz.width, 0), 1), y: min(max(v.location.y / sz.height, 0), 1))
                            if drawing == nil {
                                let s = CGPoint(x: v.startLocation.x / sz.width, y: v.startLocation.y / sz.height)
                                drawing = Mark(kind: tool, points: [s], color: color, width: width)
                            }
                            if tool == .stroke { drawing!.points.append(p) } else { drawing!.points = [drawing!.points[0], p] }
                        }.onEnded { _ in
                            if let d = drawing, d.points.count > 1 { st.marks.append(d) }
                            drawing = nil
                        })
                    }
                }
            }
            .aspectRatio(img.size.width / max(img.size.height, 1), contentMode: .fit)
            .clipShape(RoundedRectangle(cornerRadius: 16))
            if st.result != nil {
                Picker("", selection: $st.showResult) { Text("編輯前").tag(false); Text("編輯後").tag(true) }.pickerStyle(.segmented)
            }
        }
    }

    var toolbar: some View {
        Card {
            HStack(spacing: 14) {
                Picker("", selection: $tool) {
                    Image(systemName: "circle.dashed").tag(Mark.Kind.ellipse)
                    Image(systemName: "scribble").tag(Mark.Kind.stroke)
                }
                .pickerStyle(.segmented).frame(width: 110)
                ForEach(colors, id: \.self) { c in
                    Circle().fill(c).frame(width: 24, height: 24)
                        .overlay(Circle().stroke(Color.primary.opacity(color == c ? 0.9 : 0.15), lineWidth: color == c ? 3 : 1))
                        .onTapGesture { color = c }
                }
                Spacer()
                Button { _ = st.marks.popLast() } label: { Image(systemName: "arrow.uturn.backward") }.disabled(st.marks.isEmpty)
                Button(role: .destructive) { st.marks.removeAll() } label: { Image(systemName: "trash") }.disabled(st.marks.isEmpty)
            }
            HStack {
                Image(systemName: "lineweight").foregroundStyle(.secondary)
                Slider(value: $width, in: 0.004...0.03)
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
                model.edit(image: ann, references: st.references, instruction: st.instruction) { st.result = $0; st.showResult = true }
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
