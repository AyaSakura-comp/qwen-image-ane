import Foundation
import IOSurface
import ANERuntime

/// A procedure input/output buffer as the ANE lays it out (rows padded to >= 64 bytes, planes possibly padded).
public struct ANEView {
    public let base: UnsafeMutableRawPointer
    public let spec: TensorSpec
    /// Logical [.., C, H, W] mapping: contiguous when rowBytes == W*2 and planeBytes == H*rowBytes.
    let C: Int, H: Int, W: Int, rowBytes: Int, planeBytes: Int
    public let contiguous: Bool
    public var count: Int { spec.count }
    public var f16: UnsafeMutablePointer<Float16> { base.assumingMemoryBound(to: Float16.self) }

    init(base: UnsafeMutableRawPointer, spec: TensorSpec, layout: [String: Any]?) {
        self.base = base
        self.spec = spec
        let n = { (k: String) in (layout?[k] as? NSNumber)?.intValue ?? 0 }
        let (c, h, w, rs, ps) = (n("Channels"), n("Height"), n("Width"), n("RowStride"), n("PlaneStride"))
        if layout == nil || w == 0 || (rs == w * 2 && ps == h * rs && max(1, n("Batches")) * c * h * w == spec.count) {
            C = 1; H = 1; W = spec.count; rowBytes = spec.count * 2; planeBytes = rowBytes; contiguous = true
        } else {
            C = c; H = h; W = w; rowBytes = rs; planeBytes = ps; contiguous = false
            precondition(c * h * w == spec.count, "\(spec.name): layout \(c)x\(h)x\(w) vs \(spec.shape)")
        }
    }

    /// The same layout over another buffer (e.g. a per-chunk copy of an input surface).
    init(rebasing v: ANEView, to b: UnsafeMutableRawPointer) {
        base = b; spec = v.spec; C = v.C; H = v.H; W = v.W; rowBytes = v.rowBytes; planeBytes = v.planeBytes; contiguous = v.contiguous
    }
    /// Bytes a buffer with this layout needs.
    var storageBytes: Int { contiguous ? spec.bytes : C * planeBytes }

    /// Copy `count` logical fp16 values in (row-major logical order).
    public func write(_ src: UnsafePointer<Float16>) {
        if contiguous { memcpy(base, src, spec.bytes); return }
        for c in 0..<C { for h in 0..<H {
            memcpy(base + c * planeBytes + h * rowBytes, src + (c * H + h) * W, W * 2)
        } }
    }
    public func write(_ a: [Float16]) { a.withUnsafeBufferPointer { write($0.baseAddress!) } }
    public func write(_ a: [Float]) { write(a.map { Float16($0) }) }
    public func read(_ dst: UnsafeMutablePointer<Float16>) {
        if contiguous { memcpy(dst, base, spec.bytes); return }
        for c in 0..<C { for h in 0..<H {
            memcpy(dst + (c * H + h) * W, base + c * planeBytes + h * rowBytes, W * 2)
        } }
    }
    public func readArray() -> [Float16] {
        var a = [Float16](repeating: 0, count: count)
        a.withUnsafeMutableBufferPointer { read($0.baseAddress!) }
        return a
    }
}

/// IOSurfaces shared between programs: one buffer per (name, shape, layout) instead of one per program.
public final class SurfacePool {
    private var s: [String: (IOSurfaceRef, UnsafeMutableRawPointer, Int)] = [:]
    public init() {}
    func get(_ key: String, bytes: Int) -> (IOSurfaceRef, UnsafeMutableRawPointer) {
        if let e = s[key], e.2 >= bytes { return (e.0, e.1) }
        var ptr: UnsafeMutableRawPointer? = nil
        let surf = ane_rt_make_surface(bytes, &ptr)
        s[key] = (surf, ptr!, bytes)
        return (surf, ptr!)
    }
    public var totalBytes: Int { s.values.reduce(0) { $0 + $1.2 } }
}

/// One compiled + loaded direct-ANE program (all procedures of a MIL file sharing one weight blob).
public final class Program {
    public let entry: ProgramEntry
    let prog: ANEProgram
    public let loadedFromCache: Bool
    public let seconds: Double
    private var procIndex: [String: Int32] = [:]
    private var views: [String: ANEView] = [:]

    public init(entry: ProgramEntry, dir: URL) throws {
        self.entry = entry
        let t0 = Date()
        let mil = try String(contentsOf: dir.appendingPathComponent(entry.mil), encoding: .utf8)
        let procs: [[String: [NSNumber]]] = entry.procs.map { p in
            ["in": p.inputs.map { NSNumber(value: $0.bytes) }, "out": p.outputs.map { NSNumber(value: $0.bytes) }]
        }
        let binURL = entry.bin.map { dir.appendingPathComponent($0) }
        var loaded: ANEProgram? = nil
        // 1) precompiled: load by hash (no weight file read, no hashing, no compile)
        if let h = entry.hashes, entry.bin != nil {
            loaded = try? ANEProgram.compileMIL(mil, weights: nil, hashes: h, procedures: procs)
        }
        // 2) otherwise compile from the weights (one time; Prepare does this for every program)
        if loaded == nil {
            var weights: Data? = nil
            if let u = binURL {
                guard FileManager.default.fileExists(atPath: u.path) else {
                    throw QIError.ane("\(entry.name): not compiled on this device and its weights were removed — re-push the models")
                }
                weights = try Data(contentsOf: u, options: .alwaysMapped)
            }
            do {
                loaded = try ANEProgram.compileMIL(mil, weights: weights, procedures: procs)
            } catch {
                throw QIError.ane("\(entry.name): \(error.localizedDescription)")
            }
        }
        prog = loaded!
        loadedFromCache = prog.loadedFromCache
        for (i, p) in entry.procs.enumerated() {
            procIndex[p.name] = Int32(i)
            let names = prog.inputNames(Int32(i))
            for (j, t) in p.inputs.enumerated() {
                if j < names.count, names[j] != t.name, names[j] != "?" {
                    throw QIError.ane("\(entry.name)/\(p.name): input \(j) is \(names[j]), expected \(t.name)")
                }
                views["\(p.name)/\(t.name)"] = ANEView(base: prog.inputPtr(Int32(j), procedure: Int32(i)), spec: t,
                                                      layout: prog.inputLayout(Int32(j), procedure: Int32(i)) as? [String: Any])
            }
            for (j, t) in p.outputs.enumerated() {
                views["\(p.name)/\(t.name)"] = ANEView(base: prog.outputPtr(Int32(j), procedure: Int32(i)), spec: t,
                                                      layout: prog.outputLayout(Int32(j), procedure: Int32(i)) as? [String: Any])
            }
        }
        seconds = Date().timeIntervalSince(t0)
    }

    public subscript(_ proc: String, _ name: String) -> ANEView {
        guard let v = views["\(proc)/\(name)"] else { fatalError("\(entry.name): no tensor \(proc)/\(name)") }
        return v
    }

    /// Prebuilt request for `proc` with some slots on other surfaces (by tensor name; the rest keep their bound
    /// surfaces). Lets one program run over many surface sets (per-chunk buffers shared with the GPU) without copies.
    func request(_ proc: String, inputs: [String: IOSurfaceRef] = [:], outputs: [String: IOSurfaceRef] = [:]) throws -> AnyObject {
        guard let i = procIndex[proc] else { throw QIError.ane("\(entry.name): no procedure \(proc)") }
        let p = entry.procs[Int(i)]
        let ins: [Any] = p.inputs.map { t in inputs[t.name].map { $0 as Any } ?? NSNull() }
        let outs: [Any] = p.outputs.map { t in outputs[t.name].map { $0 as Any } ?? NSNull() }
        return prog.request(forProcedure: i, inputs: ins, outputs: outs) as AnyObject
    }

    /// Requests built for this program instance (they die with it, so streamed programs never see stale ones).
    var requestCache: [String: AnyObject] = [:]
    func cachedRequest(_ key: String, _ make: () throws -> AnyObject) rethrows -> AnyObject {
        if let r = requestCache[key] { return r }
        let r = try make()
        requestCache[key] = r
        return r
    }

    func eval(request r: AnyObject, _ tag: String) throws {
        do { try prog.evalRequest(r) } catch { throw QIError.ane("\(entry.name)/\(tag) eval: \(error.localizedDescription)") }
    }

    public func eval(_ proc: String) throws {
        guard let i = procIndex[proc] else { throw QIError.ane("\(entry.name): no procedure \(proc)") }
        do { try prog.eval(i) } catch { throw QIError.ane("\(entry.name)/\(proc) eval: \(error.localizedDescription)") }
    }

    /// Bind every slot of every procedure to the shared pool (programs with equal slot names share buffers).
    public func bindAll(_ pool: SurfacePool, except: Set<String> = []) {
        for (i, p) in entry.procs.enumerated() {
            for (out, list) in [(false, p.inputs), (true, p.outputs)] {
                for (j, t) in list.enumerated() where !except.contains(t.name) {
                    let lay = (out ? prog.outputLayout(Int32(j), procedure: Int32(i)) : prog.inputLayout(Int32(j), procedure: Int32(i))) as? [String: Any]
                    let bs = ((lay?["BatchStride"] as? NSNumber)?.intValue ?? 0) * max(1, (lay?["Batches"] as? NSNumber)?.intValue ?? 1)
                    let bytes = max(bs, t.bytes)
                    let key = "\(t.name)|\(t.shape)|\(lay?["RowStride"] ?? 0)|\(lay?["PlaneStride"] ?? 0)"
                    let (surf, ptr) = pool.get(key, bytes: bytes)
                    prog.bindSurface(surf, isOutput: out, index: Int32(j), procedure: Int32(i))
                    views["\(p.name)/\(t.name)"] = ANEView(base: ptr, spec: t, layout: lay)
                }
            }
        }
    }
}
