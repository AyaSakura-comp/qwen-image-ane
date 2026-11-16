import SwiftUI

struct ContentView: View {
    @EnvironmentObject var model: GeneratorModel

    var body: some View {
        TabView(selection: $model.tab) {
            CreateView()
                .tabItem { Label("生成", systemImage: "sparkles") }
                .tag(0)
            EditView(st: model.editState)
                .tabItem { Label("編輯", systemImage: "pencil.and.scribble") }
                .tag(1)
            GalleryView(store: model.history)
                .tabItem { Label("作品", systemImage: "square.grid.2x2") }
                .tag(2)
        }
        .tint(.pink)
    }
}

// MARK: - Create

struct CreateView: View {
    @EnvironmentObject var model: GeneratorModel
    @State private var confirmCancel = false
    @State private var showSettings = false
    @State private var showEnhanced = true
    @AppStorage("showLog") private var showLog = true
    @FocusState private var promptFocused: Bool

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    if !model.modelsPresent { MissingModelsCard() }
                    hero
                    promptCard
                    optionsCard
                    generateButton
                    logCard
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 24)
            }
            .scrollDismissesKeyboard(.interactively)
            .background(Color(.systemGroupedBackground))
            .navigationTitle("Qwen Image")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button { showSettings = true } label: { Image(systemName: "gearshape") }
                }
                ToolbarItemGroup(placement: .keyboard) {
                    Spacer()
                    Button("完成") { promptFocused = false }
                }
            }
            .sheet(isPresented: $showSettings) { SettingsSheet().environmentObject(model) }
            .confirmationDialog("要停止生成嗎？", isPresented: $confirmCancel, titleVisibility: .visible) {
                Button("停止", role: .destructive) { model.cancel() }
                Button("繼續生成", role: .cancel) {}
            }
        }
    }

    // Latest result, or the running job's progress.
    var hero: some View {
        let ratio = CGFloat(model.size.width) / CGFloat(max(model.size.height, 1))
        return ZStack {
            RoundedRectangle(cornerRadius: 20).fill(
                LinearGradient(colors: [Color.pink.opacity(0.18), Color.purple.opacity(0.18)], startPoint: .topLeading, endPoint: .bottomTrailing))
            if let img = model.image {
                Image(uiImage: img).resizable().scaledToFit()
            } else if !model.running {
                VStack(spacing: 8) {
                    Image(systemName: "photo.artframe").font(.system(size: 44)).foregroundStyle(.pink.opacity(0.6))
                    Text("輸入描述，按生成").font(.subheadline).foregroundStyle(.secondary)
                }
            }
            if model.running {
                VStack(spacing: 10) {
                    ZStack {
                        Circle().stroke(Color.white.opacity(0.25), lineWidth: 8)
                        Circle().trim(from: 0, to: model.fraction).stroke(Color.white, style: StrokeStyle(lineWidth: 8, lineCap: .round))
                            .rotationEffect(.degrees(-90)).animation(.easeInOut, value: model.fraction)
                        Text("\(Int(model.fraction * 100))%").font(.title3.bold().monospacedDigit()).foregroundStyle(.white)
                    }
                    .frame(width: 84, height: 84)
                    Text(model.stage).font(.footnote).foregroundStyle(.white).lineLimit(1)
                    Text(String(format: "%.0f 秒", model.elapsed)).font(.caption.monospacedDigit()).foregroundStyle(.white.opacity(0.8))
                    if model.background {
                        Label("切到其他 App 也會繼續", systemImage: "arrow.up.forward.app").font(.caption2).foregroundStyle(.white.opacity(0.85))
                    }
                }
                .padding(20)
                .background(.ultraThinMaterial.opacity(0.9), in: RoundedRectangle(cornerRadius: 18))
                .environment(\.colorScheme, .dark)
            }
        }
        .aspectRatio(model.image.map { $0.size.width / max($0.size.height, 1) } ?? ratio, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: 20))
        .overlay(alignment: .bottomTrailing) {
            if let it = model.lastItem, !model.running, model.image != nil {
                HStack(spacing: 8) {
                    CircleButton(system: "square.and.arrow.down") { model.saveToPhotos(model.history.url(it)) }
                    ShareLink(item: model.history.url(it)) {
                        Image(systemName: "square.and.arrow.up").font(.callout.weight(.semibold))
                            .frame(width: 38, height: 38).background(.ultraThinMaterial, in: Circle())
                    }
                }
                .padding(10)
            }
        }
        .shadow(color: .black.opacity(0.08), radius: 10, y: 4)
    }

    var promptCard: some View {
        Card {
            HStack {
                Label("描述", systemImage: "text.quote").font(.subheadline.weight(.semibold))
                Spacer()
                if !model.prompt.isEmpty {
                    Button { model.prompt = "" } label: { Image(systemName: "xmark.circle.fill").foregroundStyle(.tertiary) }
                }
            }
            ZStack(alignment: .topLeading) {
                if model.prompt.isEmpty {
                    Text("例如：兔娘在海邊、貓娘在圖書館看書…").foregroundStyle(.tertiary).padding(.top, 8).padding(.leading, 5)
                }
                TextEditor(text: $model.prompt)
                    .focused($promptFocused)
                    .frame(minHeight: 96, maxHeight: 180)
                    .scrollContentBackground(.hidden)
            }
            Divider()
            Toggle(isOn: $model.enhance) {
                VStack(alignment: .leading, spacing: 2) {
                    Label("自動補齊描述", systemImage: "wand.and.stars").font(.subheadline)
                    Text("Gemma 依官方格式補上人物、場景、光線與構圖").font(.caption2).foregroundStyle(.secondary)
                }
            }
            .tint(.pink)
            if !model.enhancedPrompt.isEmpty {
                DisclosureGroup(isExpanded: $showEnhanced) {
                    Text(model.enhancedPrompt).font(.caption).textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading).padding(.top, 4)
                } label: {
                    Text("補齊後的描述").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                }
            }
        }
    }

    var optionsCard: some View {
        Card {
            Text("尺寸").font(.subheadline.weight(.semibold))
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(SizePreset.all) { p in
                        let on = p.width == model.size.width && p.height == model.size.height
                        Button { model.size = p } label: {
                            VStack(spacing: 2) {
                                AspectGlyph(w: p.width, h: p.height, on: on)
                                Text(p.name).font(.caption.weight(.semibold))
                                Text(p.note).font(.caption2).foregroundStyle(on ? .white.opacity(0.85) : .secondary)
                            }
                            .padding(.vertical, 8).padding(.horizontal, 12)
                            .foregroundStyle(on ? .white : .primary)
                            .background(on ? AnyShapeStyle(Color.pink) : AnyShapeStyle(Color(.tertiarySystemFill)), in: RoundedRectangle(cornerRadius: 12))
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
            Divider()
            HStack {
                Label("Seed", systemImage: "number").font(.subheadline)
                Spacer()
                TextField("seed", value: $model.seed, format: .number.grouping(.never))
                    .keyboardType(.numberPad).multilineTextAlignment(.trailing)
                    .frame(maxWidth: 120).monospacedDigit()
                Button { model.seed = UInt64.random(in: 0...999_999) } label: {
                    Image(systemName: "dice.fill").font(.title3).foregroundStyle(.pink)
                }
            }
        }
    }

    /// Profiling of the last run + the live log (kept open/closed across launches).
    var logCard: some View {
        Card {
            DisclosureGroup(isExpanded: $showLog) {
                VStack(alignment: .leading, spacing: 12) {
                    if let it = model.lastItem, let t = it.timings, !model.running {
                        ProfileView(timings: t, width: it.width, height: it.height, thermalStart: it.thermalStart)
                        Divider()
                    }
                    HStack {
                        Text("即時紀錄").font(.caption.weight(.semibold))
                        Spacer()
                        Button { UIPasteboard.general.string = model.log.joined(separator: "\n") } label: {
                            Label("複製", systemImage: "doc.on.doc").font(.caption)
                        }
                    }
                    ScrollViewReader { proxy in
                        ScrollView {
                            Text(model.log.suffix(80).joined(separator: "\n"))
                                .font(.system(size: 10, design: .monospaced)).textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading).id("end")
                        }
                        .frame(height: 160)
                        .padding(8)
                        .background(Color(.tertiarySystemFill), in: RoundedRectangle(cornerRadius: 10))
                        .onChange(of: model.log.count) { _, _ in proxy.scrollTo("end", anchor: .bottom) }
                    }
                }
                .padding(.top, 8)
            } label: {
                Label("效能紀錄（profiling）", systemImage: "chart.bar.xaxis").font(.subheadline.weight(.semibold))
            }
        }
    }

    var generateButton: some View {
        VStack(spacing: 10) {
            if model.running {
                Button(role: .destructive) { confirmCancel = true } label: {
                    Label("停止", systemImage: "stop.fill").frame(maxWidth: .infinity).padding(.vertical, 6)
                }
                .buttonStyle(.bordered).controlSize(.large)
            } else {
                Button { promptFocused = false; model.generate() } label: {
                    Label(model.prepared ? "生成" : "準備並生成", systemImage: "sparkles")
                        .font(.headline).frame(maxWidth: .infinity).padding(.vertical, 8)
                }
                .buttonStyle(.borderedProminent).controlSize(.large)
                .disabled(!model.modelsPresent || model.prompt.trimmingCharacters(in: .whitespaces).isEmpty)
            }
            Text("全部在 iPhone 的 Neural Engine 上執行，離線、不用 GPU").font(.caption2).foregroundStyle(.secondary)
        }
    }
}

// MARK: - Gallery

struct GalleryView: View {
    @ObservedObject var store: HistoryStore
    @State private var path: [HistoryItem] = []
    private let cols = [GridItem(.adaptive(minimum: 110), spacing: 4)]

    var body: some View {
        NavigationStack(path: $path) {
            Group {
                if store.items.isEmpty {
                    ContentUnavailableView("還沒有作品", systemImage: "photo.on.rectangle.angled",
                                           description: Text("生成的圖片和描述會保存在這裡"))
                } else {
                    ScrollView {
                        LazyVGrid(columns: cols, spacing: 4) {
                            ForEach(store.items) { it in
                                NavigationLink(value: it) {
                                    Color.clear
                                        .aspectRatio(1, contentMode: .fit)
                                        .overlay { ThumbView(url: store.url(it)) }
                                        .clipShape(RoundedRectangle(cornerRadius: 6))
                                        .contentShape(Rectangle())
                                        .overlay(alignment: .bottomLeading) {
                                            if it.enhancedPrompt != nil {
                                                Image(systemName: "wand.and.stars").font(.caption2.weight(.bold))
                                                    .padding(4).background(.ultraThinMaterial, in: Circle()).padding(4)
                                            }
                                        }
                                }
                            }
                        }
                        .padding(.horizontal, 4)
                    }
                }
            }
            .navigationTitle("作品（\(store.items.count)）")
            .navigationBarTitleDisplayMode(.inline)
            .navigationDestination(for: HistoryItem.self) { it in DetailView(item: it, store: store) }
            .onAppear {
                store.reload()
                if ProcessInfo.processInfo.arguments.contains("--detail"), path.isEmpty, let first = store.items.first { path = [first] }
            }
        }
    }
}

struct DetailView: View {
    @EnvironmentObject var model: GeneratorModel
    let item: HistoryItem
    @ObservedObject var store: HistoryStore
    @Environment(\.dismiss) private var dismiss
    @State private var full: UIImage?
    @State private var zoom: CGFloat = 1
    @State private var confirmDelete = false
    @State private var copied = ""

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Group {
                    if let full { Image(uiImage: full).resizable().scaledToFit() }
                    else { ThumbView(url: store.url(item), maxPixel: 1200).aspectRatio(CGFloat(max(item.width, 1)) / CGFloat(max(item.height, 1)), contentMode: .fit) }
                }
                .clipShape(RoundedRectangle(cornerRadius: 16))
                .scaleEffect(zoom)
                .gesture(MagnificationGesture().onChanged { zoom = max(1, $0) }.onEnded { _ in withAnimation(.spring) { zoom = 1 } })
                .zIndex(1)

                HStack(spacing: 8) {
                    Chip(system: "aspectratio", text: "\(item.width)×\(item.height)")
                    Chip(system: "number", text: "\(item.seed)")
                    if let s = item.seconds { Chip(system: "timer", text: String(format: "%.0f 秒", s)) }
                    Spacer()
                }
                Text(item.date.formatted(date: .abbreviated, time: .shortened)).font(.caption).foregroundStyle(.secondary)

                if !item.prompt.isEmpty { promptBlock("描述", item.prompt, key: "p") }
                if let e = item.enhancedPrompt { promptBlock("補齊後的描述（實際送進模型）", e, key: "e") }
                if item.prompt.isEmpty { Text("這張圖是舊版本產生的，沒有記錄描述。").font(.caption).foregroundStyle(.secondary) }
                if let t = item.timings {
                    Card {
                        Label("效能紀錄（profiling）", systemImage: "chart.bar.xaxis").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                        ProfileView(timings: t, width: item.width, height: item.height, thermalStart: item.thermalStart)
                    }
                }

                VStack(spacing: 10) {
                    Button { model.reuse(item); dismiss() } label: {
                        Label("用這組描述和 seed 再生成", systemImage: "arrow.counterclockwise").frame(maxWidth: .infinity).padding(.vertical, 4)
                    }
                    .buttonStyle(.borderedProminent).disabled(item.prompt.isEmpty)
                    Button { model.openInEditor(item); dismiss() } label: {
                        Label("圈起來修改這張", systemImage: "pencil.and.scribble").frame(maxWidth: .infinity).padding(.vertical, 4)
                    }
                    .buttonStyle(.bordered)
                    HStack(spacing: 10) {
                        Button { model.saveToPhotos(store.url(item)) } label: {
                            Label("存到相簿", systemImage: "square.and.arrow.down").frame(maxWidth: .infinity)
                        }
                        ShareLink(item: store.url(item)) { Label("分享", systemImage: "square.and.arrow.up").frame(maxWidth: .infinity) }
                    }
                    .buttonStyle(.bordered)
                    Button(role: .destructive) { confirmDelete = true } label: {
                        Label("刪除", systemImage: "trash").frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                }
            }
            .padding(16)
        }
        .background(Color(.systemGroupedBackground))
        .navigationTitle(item.date.formatted(date: .numeric, time: .shortened))
        .navigationBarTitleDisplayMode(.inline)
        .confirmationDialog("刪除這張圖？", isPresented: $confirmDelete, titleVisibility: .visible) {
            Button("刪除", role: .destructive) { store.delete(item); dismiss() }
        }
        .task {
            let u = store.url(item)
            full = await Task.detached { UIImage(contentsOfFile: u.path) }.value
        }
    }

    func promptBlock(_ title: String, _ text: String, key: String) -> some View {
        Card {
            HStack {
                Text(title).font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                Spacer()
                Button {
                    UIPasteboard.general.string = text; copied = key
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { if copied == key { copied = "" } }
                } label: {
                    Label(copied == key ? "已複製" : "複製", systemImage: copied == key ? "checkmark" : "doc.on.doc").font(.caption)
                }
            }
            Text(text).font(.callout).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

// MARK: - Settings / diagnostics

struct SettingsSheet: View {
    @EnvironmentObject var model: GeneratorModel
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        NavigationStack {
            List {
                Section("Neural Engine") {
                    Label {
                        Text(model.cacheLine).font(.footnote)
                    } icon: {
                        Image(systemName: model.prepared ? "checkmark.seal.fill" : "hammer.fill").foregroundStyle(model.prepared ? .green : .orange)
                    }
                    Button("預先編譯所有程式（Prepare）") { model.prepare(); dismiss() }.disabled(model.running)
                    Button("檢查快取") { model.checkCache() }.disabled(model.running)
                }
                Section("紀錄") {
                    Text(model.log.suffix(60).joined(separator: "\n"))
                        .font(.caption2.monospaced()).textSelection(.enabled)
                }
                Section {
                    Text("Qwen-Image-2.1-Turbo（7B DiT，8 步）+ Qwen3-VL-8B 文字編碼器 + VAE，全部直接跑在 Apple Neural Engine 上；提示補齊用 Gemma 4 E2B，同樣在 ANE 上。")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            .navigationTitle("設定")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .topBarTrailing) { Button("完成") { dismiss() } } }
        }
    }
}

// MARK: - Small pieces

struct Card<Content: View>: View {
    @ViewBuilder var content: Content
    var body: some View {
        VStack(alignment: .leading, spacing: 10) { content }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16))
    }
}

struct Chip: View {
    let system: String, text: String
    var body: some View {
        Label(text, systemImage: system).font(.caption.monospacedDigit())
            .padding(.horizontal, 10).padding(.vertical, 5)
            .background(Color(.tertiarySystemFill), in: Capsule())
    }
}

struct CircleButton: View {
    let system: String
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            Image(systemName: system).font(.callout.weight(.semibold)).frame(width: 38, height: 38)
                .background(.ultraThinMaterial, in: Circle())
        }
        .buttonStyle(.plain)
    }
}

struct AspectGlyph: View {
    let w: Int, h: Int, on: Bool
    var body: some View {
        let s: CGFloat = 18, r = CGFloat(w) / CGFloat(h)
        RoundedRectangle(cornerRadius: 2)
            .stroke(on ? Color.white : Color.secondary, lineWidth: 1.5)
            .frame(width: r >= 1 ? s : s * r, height: r >= 1 ? s / r : s)
            .frame(width: s, height: s)
    }
}

struct MissingModelsCard: View {
    var body: some View {
        Card {
            Label("模型尚未安裝", systemImage: "exclamationmark.triangle.fill").font(.headline).foregroundStyle(.orange)
            Text("請從 Mac 執行 Tools/push_models.sh 推送模型，或安裝內含模型的版本。").font(.footnote)
        }
    }
}
