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

    public func eval(_ proc: String) throws {
        guard let i = procIndex[proc] else { throw QIError.ane("\(entry.name): no procedure \(proc)") }
        do { try prog.eval(i) } catch { throw QIError.ane("\(entry.name)/\(proc) eval: \(error.localizedDescription)") }
    }

    /// Asynchronous evaluation: queue `proc` on the ANE and return at once (see ANEProgram.submit). The ANE may start
    /// reading a queued request's inputs before the previous request has finished, so never queue a request that
    /// reads (or overwrites) a surface of a request that has not completed: wait() for that one first.
    public func submit(_ proc: String) throws {
        guard let i = procIndex[proc] else { throw QIError.ane("\(entry.name): no procedure \(proc)") }
        do { try prog.submit(i) } catch { throw QIError.ane("\(entry.name)/\(proc) submit: \(error.localizedDescription)") }
    }

    /// Blocks until every submitted evaluation of `proc` has finished.
    public func wait(_ proc: String) throws {
        guard let i = procIndex[proc] else { throw QIError.ane("\(entry.name): no procedure \(proc)") }
        do { try prog.wait(i) } catch { throw QIError.ane("\(entry.name)/\(proc) wait: \(error.localizedDescription)") }
    }

    public func hasProc(_ proc: String) -> Bool { procIndex[proc] != nil }

    /// Adds procedure `name`: a copy of `proc` (same program and weights) whose slots get their own pool surfaces
    /// (pool key + `suffix`), except `shared` slots (the original's surface) - for double buffering. `alias` maps a
    /// slot to the pool key name of another tensor with the same shape/layout (zero-copy hand-over between programs).
    public func cloneProc(_ proc: String, as name: String, pool: SurfacePool, suffix: String,
                          shared: Set<String> = [], alias: [String: String] = [:]) {
        guard procIndex[name] == nil, let src = procIndex[proc], let spec = entry.procs.first(where: { $0.name == proc }) else { return }
        let i = prog.cloneProcedure(src)
        procIndex[name] = i
        bindSlots(spec, index: i, as: name, pool: pool, suffix: suffix, shared: shared, alias: alias)
    }

    /// Rebind one slot of `proc` to the pool surface of tensor `alias` (same shape/layout).
    public func alias(_ proc: String, _ slot: String, to alias: String, pool: SurfacePool, suffix: String = "") {
        guard let i = procIndex[proc], let spec = entry.procs.first(where: { $0.name == proc.split(separator: "#").first.map(String.init) ?? proc }) else { return }
        let only = Set(spec.inputs.map(\.name) + spec.outputs.map(\.name)).subtracting([slot])
        bindSlots(spec, index: i, as: proc, pool: pool, except: only, suffix: suffix, alias: [slot: alias])
    }

    private func bindSlots(_ p: ProcSpec, index i: Int32, as pname: String, pool: SurfacePool, except: Set<String> = [],
                           suffix: String = "", shared: Set<String> = [], alias: [String: String] = [:]) {
        for (out, list) in [(false, p.inputs), (true, p.outputs)] {
            for (j, t) in list.enumerated() where !except.contains(t.name) {
                let lay = (out ? prog.outputLayout(Int32(j), procedure: i) : prog.inputLayout(Int32(j), procedure: i)) as? [String: Any]
                let bs = ((lay?["BatchStride"] as? NSNumber)?.intValue ?? 0) * max(1, (lay?["Batches"] as? NSNumber)?.intValue ?? 1)
                let bytes = max(bs, t.bytes)
                let base = "\(alias[t.name] ?? t.name)|\(t.shape)|\(lay?["RowStride"] ?? 0)|\(lay?["PlaneStride"] ?? 0)"
                let key = shared.contains(t.name) ? base : base + suffix
                let (surf, ptr) = pool.get(key, bytes: bytes)
                prog.bindSurface(surf, isOutput: out, index: Int32(j), procedure: i)
                views["\(pname)/\(t.name)"] = ANEView(base: ptr, spec: t, layout: lay)
            }
        }
    }

    /// Bind every slot of every procedure to the shared pool (programs with equal slot names share buffers).
    public func bindAll(_ pool: SurfacePool, except: Set<String> = []) {
        for (i, p) in entry.procs.enumerated() {
            bindSlots(p, index: Int32(i), as: p.name, pool: pool, except: except)
        }
    }
}
