import SwiftUI

struct ContentView: View {
    @EnvironmentObject var model: GeneratorModel
    @State private var showLog = false
    @State private var confirmCancel = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    if !model.modelsPresent { missingModels }
                    imageArea
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Prompt").font(.caption).foregroundStyle(.secondary)
                        TextEditor(text: $model.prompt)
                            .frame(minHeight: 110)
                            .padding(6)
                            .background(RoundedRectangle(cornerRadius: 10).fill(Color(.secondarySystemBackground)))
                    }
                    Toggle("Enhance prompt (Gemma on the ANE)", isOn: $model.enhance).font(.callout)
                    if !model.enhancedPrompt.isEmpty {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Enhanced prompt").font(.caption).foregroundStyle(.secondary)
                            Text(model.enhancedPrompt).font(.caption).textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(8)
                                .background(RoundedRectangle(cornerRadius: 8).fill(Color(.tertiarySystemBackground)))
                        }
                    }
                    Picker("Size", selection: $model.size) {
                        ForEach(SizePreset.all) { Text($0.name).tag($0) }
                    }
                    HStack {
                        Text("Seed")
                        TextField("seed", value: $model.seed, format: .number.grouping(.never))
                            .keyboardType(.numberPad)
                            .textFieldStyle(.roundedBorder)
                        Button { model.seed = UInt64.random(in: 0...999_999) } label: { Image(systemName: "dice") }
                    }
                    Button {
                        model.generate()
                    } label: {
                        Label(model.running ? model.jobTitle + "…" : (model.prepared ? "Generate on the Neural Engine" : "Prepare + Generate"),
                              systemImage: "sparkles")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(model.running || !model.modelsPresent)
                    if model.running || model.fraction > 0 {
                        VStack(alignment: .leading, spacing: 4) {
                            ProgressView(value: model.fraction)
                            HStack {
                                Text(model.stage).font(.footnote).lineLimit(1)
                                Spacer()
                                Text(String(format: "%.0f s", model.elapsed)).font(.footnote.monospacedDigit())
                            }.foregroundStyle(.secondary)
                            if model.running {
                                HStack {
                                    if model.background {
                                        Label("Keeps running if you switch apps", systemImage: "arrow.up.forward.app").font(.caption2)
                                    }
                                    Spacer()
                                    Button("Cancel", role: .destructive) { confirmCancel = true }.font(.caption)
                                        .confirmationDialog("Stop generating?", isPresented: $confirmCancel, titleVisibility: .visible) {
                                            Button("Stop", role: .destructive) { model.cancel() }
                                            Button("Keep going", role: .cancel) {}
                                        }
                                }.foregroundStyle(.secondary)
                            }
                        }
                    }
                    if model.modelsPresent {
                        HStack {
                            Image(systemName: model.prepared ? "checkmark.seal" : "hammer").foregroundStyle(model.prepared ? .green : .orange)
                            Text(model.cacheLine).font(.caption)
                            Spacer()
                            Menu {
                                Button("Prepare (precompile all programs)") { model.prepare() }
                                Button("Check ANE cache") { model.checkCache() }
                            } label: { Image(systemName: "ellipsis.circle") }
                            .disabled(model.running)
                        }
                    }
                    DisclosureGroup("Log", isExpanded: $showLog) {
                        Text(model.log.suffix(40).joined(separator: "\n"))
                            .font(.caption2.monospaced())
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .textSelection(.enabled)
                    }
                    Text("Qwen-Image-2.1-Turbo (7B DiT, 8 steps) + Qwen3-VL-8B text encoder + VAE, all on the Apple Neural Engine via direct ANE programs. Prepare compiles every program once (several minutes); after that, generation only loads the compiled programs.")
                        .font(.caption2).foregroundStyle(.secondary)
                }
                .padding()
            }
            .navigationTitle("Qwen Image ANE")
            .navigationBarTitleDisplayMode(.inline)
        }
    }

    @ViewBuilder var imageArea: some View {
        if let img = model.image {
            Image(uiImage: img).resizable().scaledToFit()
                .clipShape(RoundedRectangle(cornerRadius: 12))
            HStack {
                Button { model.saveToPhotos() } label: { Label("Save to Photos", systemImage: "square.and.arrow.down") }
                Spacer()
                if let url = model.savedURL { ShareLink(item: url) { Label("Share", systemImage: "square.and.arrow.up") } }
            }
        } else {
            RoundedRectangle(cornerRadius: 12)
                .fill(Color(.secondarySystemBackground))
                .aspectRatio(CGFloat(model.size.width) / CGFloat(model.size.height), contentMode: .fit)
                .overlay(Image(systemName: "photo").font(.largeTitle).foregroundStyle(.tertiary))
        }
    }

    var missingModels: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label("Models not installed", systemImage: "exclamationmark.triangle").font(.headline)
            Text("Copy the converted model folder (qimage.json, te_lut8, dit_lut8, vae_lut8) to this app's Documents/models — with `xcrun devicectl device copy to` or the Files app.")
                .font(.footnote)
        }
        .padding()
        .background(RoundedRectangle(cornerRadius: 10).fill(Color.orange.opacity(0.15)))
    }
}
