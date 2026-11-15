import Foundation
import IOSurface
import ANERuntime

/// Pipelined image blocks of one denoise step (QIMG_PIPE=1; measurements: Tools/bench/conc/bench_conc.m).
///
/// DiTRunner.layer() runs every eval strictly serially and memcpys x / q / o between host arrays and surfaces.
/// Here all 32 blocks of a step run as one dependency graph on four threads:
///   Q: qkv(b,c)   needs post(b-1,c)                 reads X[b%2][c]          -> Q[c], kb/vb[c%2]
///   K: K/V copy   needs qkv(b,c), attn(b-2,*) done  kb/vb[c%2] (+ text K/V)  -> K/V set b%2
///   A: attn(b,c)  needs all K/V of b, post(b,c-2)   Q[c], K/V set b%2        -> O[c%2]
///   P: post(b,c)  needs attn(b,c)                   X[b%2][c], O[c%2]        -> X[1-b%2][c]
/// Evals of different programs overlap on the ANE (qkv of block b+1 runs next to attention/post of block b),
/// x / q / o never leave their IOSurfaces (one _ANERequest per chunk), and the remaining K/V copy runs on the
/// K thread. Results are bit-identical to the serial schedule.
final class DiTPipe {
    let n: Int, T: Int, L: Int, S: Int
    let NH = 32, HD = 128, C: Int
    var X: [[IOSurfaceRef]] = [[], []]
    var Q: [IOSurfaceRef] = [], O: [IOSurfaceRef] = [], kb: [IOSurfaceRef] = [], vb: [IOSurfaceRef] = []
    var cs: [IOSurfaceRef] = [], sn: [IOSurfaceRef] = []
    var KV: [(IOSurfaceRef, IOSurfaceRef)] = []
    var attnReq: [[AnyObject]] = [[], []]           // [kv set][c]
    let attn: Program
    // per-block requests, built by the Q thread when it first reaches the block (programs may be streamed)
    private var blockReq: [(prog: Program, qkv: [AnyObject], post: [AnyObject])?]
    private let reqLock = NSLock()

    private static func surf(_ bytes: Int) -> IOSurfaceRef { var p: UnsafeMutableRawPointer? = nil; return ane_rt_make_surface(bytes, &p) }
    static func base(_ s: IOSurfaceRef) -> UnsafeMutableRawPointer { IOSurfaceGetBaseAddress(s) }

    init(attn: Program, blocks nb: Int, chunks n: Int, C: Int, L: Int, S: Int, cos: [Float16], sin: [Float16]) {
        self.attn = attn; self.n = n; self.C = C; self.L = L; self.S = S
        let KT = attn["p0_attn", "b_k"]
        T = KT.spec.shape[2]
        blockReq = Array(repeating: nil, count: nb)
        let xB = C * 4096 * 2, qB = NH * C * HD * 2, csB = max(64, C * HD * 2)
        for p in 0..<2 { X[p] = (0..<n).map { _ in Self.surf(xB) } }
        Q = (0..<n).map { _ in Self.surf(qB) }
        O = (0..<2).map { _ in Self.surf(xB) }
        kb = (0..<2).map { _ in Self.surf(qB) }; vb = (0..<2).map { _ in Self.surf(qB) }
        for c in 0..<n {
            let a = Self.surf(csB), b = Self.surf(csB)
            cos.withUnsafeBufferPointer { _ = memcpy(Self.base(a), $0.baseAddress! + c * C * HD, C * HD * 2) }
            sin.withUnsafeBufferPointer { _ = memcpy(Self.base(b), $0.baseAddress! + c * C * HD, C * HD * 2) }
            cs.append(a); sn.append(b)
        }
        let kvB = T * NH * HD * 2
        KV = [(attn.prog.inputSurface(1, procedure: 0).takeUnretainedValue(), attn.prog.inputSurface(2, procedure: 0).takeUnretainedValue()), (Self.surf(kvB), Self.surf(kvB))]
        for s in 0..<2 {
            attnReq[s] = (0..<n).map { c in
                attn.prog.request(forProcedure: 0, inputs: [Q[c], KV[s].0, KV[s].1], outputs: [O[c % 2]]) as AnyObject
            }
        }
    }

    func requests(_ b: Int, _ p: Program) -> (qkv: [AnyObject], post: [AnyObject]) {
        reqLock.lock(); defer { reqLock.unlock() }
        if let r = blockReq[b], r.prog === p { return (r.qkv, r.post) }
        let par = b % 2
        let s1 = p.prog.inputSurface(3, procedure: 0).takeUnretainedValue()
        let g1 = p.prog.inputSurface(2, procedure: 1).takeUnretainedValue(), s2 = p.prog.inputSurface(3, procedure: 1).takeUnretainedValue(), g2 = p.prog.inputSurface(4, procedure: 1).takeUnretainedValue()
        let q = (0..<n).map { c in
            p.prog.request(forProcedure: 0, inputs: [X[par][c], cs[c], sn[c], s1], outputs: [kb[c % 2], vb[c % 2], Q[c]]) as AnyObject
        }
        let po = (0..<n).map { c in
            p.prog.request(forProcedure: 1, inputs: [X[par][c], O[c % 2], g1, s2, g2], outputs: [X[1 - par][c]]) as AnyObject
        }
        blockReq[b] = (p, q, po)
        return (q, po)
    }
    func cachedRequests(_ b: Int) -> (prog: Program, qkv: [AnyObject], post: [AnyObject]) {
        reqLock.lock(); defer { reqLock.unlock() }
        return blockReq[b]!
    }
}

/// Progress counters shared by the pipeline threads (short spin, then condition wait).
final class PipeCounters {
    private let cond = NSCondition()
    private var v = [Int](repeating: 0, count: 4)
    private(set) var failed: Error? = nil
    func reset() { cond.lock(); v = [0, 0, 0, 0]; failed = nil; cond.unlock() }
    func value(_ k: Int) -> Int { cond.lock(); defer { cond.unlock() }; return v[k] }
    /// Waits until counter k >= x; throws if another thread failed.
    func wait(_ k: Int, _ x: Int) throws {
        cond.lock(); defer { cond.unlock() }
        while v[k] < x && failed == nil { cond.wait() }
        if let failed { throw failed }
    }
    func inc(_ k: Int) { cond.lock(); v[k] += 1; cond.broadcast(); cond.unlock() }
    func fail(_ e: Error) { cond.lock(); if failed == nil { failed = e }; cond.broadcast(); cond.unlock() }
}

extension DiTRunner {
    static let pipelineEnabled = ProcessInfo.processInfo.environment["QIMG_PIPE"].map { $0 != "0" } ?? false

    /// All image blocks of one step, pipelined. x enters in pipe.X[0] and leaves in pipe.X[nb % 2].
    func pipelinedBlocks(_ pipe: DiTPipe, txtKV: [([Float16], [Float16])], step: Int, nsteps: Int,
                         progress: ((String, Double) -> Void)?) throws {
        let nb = blockCount, n = pipe.n, N = nb * n
        let NH = pipe.NH, HD = pipe.HD, T = pipe.T, L = pipe.L, S = pipe.S, C = pipe.C
        let ctr = PipeCounters()
        let (cQ, cK, cA, cP) = (0, 1, 2, 3)
        let p0 = try blocks.get(0)
        setMod(p0, row: step + 1)
        let g = DispatchGroup()
        let gq = DispatchQueue.global(qos: .userInteractive)
        func evalReq(_ p: Program, _ r: AnyObject) throws {
            do { try p.prog.evalRequest(r) } catch { throw QIError.ane("\(p.entry.name) eval: \(error.localizedDescription)") }
        }
        gq.async(group: g) {  // Q
            do {
                for i in 0..<N {
                    let b = i / n, c = i % n
                    try ctr.wait(cP, i - n + 1)   // post(b-1,c) wrote X[b%2][c] (and attn(b-1,c) is done with Q[c])
                    try ctr.wait(cK, i - 1)       // kb/vb[c%2] consumed by the copy of i-2
                    if c == 0, self.shouldCancel?() == true { throw QIError.input("cancelled") }
                    let p = try self.blocks.get(b)
                    let r = pipe.requests(b, p)
                    try evalReq(p, r.qkv[c])
                    ctr.inc(cQ)
                }
            } catch { ctr.fail(error) }
        }
        gq.async(group: g) {  // K
            do {
                for i in 0..<N {
                    let b = i / n, c = i % n, kv = pipe.KV[b % 2]
                    try ctr.wait(cQ, i + 1)
                    let KT = DiTPipe.base(kv.0).assumingMemoryBound(to: Float16.self)
                    let VT = DiTPipe.base(kv.1).assumingMemoryBound(to: Float16.self)
                    if c == 0 {
                        try ctr.wait(cA, (b - 1) * n)   // K/V set b%2 is free once attention of block b-2 finished
                        for h in 0..<NH {
                            txtKV[b].0.withUnsafeBufferPointer { _ = memcpy(KT + h * T * HD, $0.baseAddress! + h * L * HD, L * HD * 2) }
                            txtKV[b].1.withUnsafeBufferPointer { _ = memcpy(VT + h * T * HD, $0.baseAddress! + h * L * HD, L * HD * 2) }
                        }
                    }
                    let nr = min(C, S - c * C)
                    if nr > 0 {
                        let k = DiTPipe.base(pipe.kb[c % 2]).assumingMemoryBound(to: Float16.self)
                        let v = DiTPipe.base(pipe.vb[c % 2]).assumingMemoryBound(to: Float16.self)
                        for h in 0..<NH {
                            memcpy(KT + (h * T + L + c * C) * HD, k + h * C * HD, nr * HD * 2)
                            memcpy(VT + (h * T + L + c * C) * HD, v + h * C * HD, nr * HD * 2)
                        }
                    }
                    ctr.inc(cK)
                }
            } catch { ctr.fail(error) }
        }
        gq.async(group: g) {  // A
            do {
                for i in 0..<N {
                    let b = i / n, c = i % n
                    try ctr.wait(cK, (b + 1) * n)   // all K/V of block b
                    try ctr.wait(cP, i - 1)         // O[c%2] free
                    try evalReq(pipe.attn, pipe.attnReq[b % 2][c])
                    ctr.inc(cA)
                }
            } catch { ctr.fail(error) }
        }
        gq.async(group: g) {  // P
            do {
                for i in 0..<N {
                    let b = i / n, c = i % n
                    try ctr.wait(cA, i + 1)
                    let r = pipe.cachedRequests(b)
                    try evalReq(r.prog, r.post[c])
                    ctr.inc(cP)
                    if c == n - 1 {
                        self.blocks.done(b)
                        progress?("step \(step + 1)/\(nsteps)", (Double(step) + Double(b + 1) / Double(nb)) / Double(nsteps))
                    }
                }
            } catch { ctr.fail(error) }
        }
        g.wait()
        if let e = ctr.failed { throw e }
    }
}
