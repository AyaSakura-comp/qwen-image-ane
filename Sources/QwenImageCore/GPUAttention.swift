import Foundation
import IOSurface
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import ANERuntime

/// An IOSurface the ANE programs read/write that is also an MTLBuffer over the same memory (no copies between the
/// ANE and the GPU). Sized to whole 16 KB pages so `makeBuffer(bytesNoCopy:)` accepts it.
final class SharedSurface {
    let surf: IOSurfaceRef
    let ptr: UnsafeMutableRawPointer
    let bytes: Int
    let buffer: MTLBuffer
    init?(bytes n: Int, device: MTLDevice) {
        let b = (max(n, 1) + 16383) / 16384 * 16384
        var p: UnsafeMutableRawPointer? = nil
        surf = ane_rt_make_surface(b, &p)
        guard let p, let buf = device.makeBuffer(bytesNoCopy: p, length: b, options: .storageModeShared, deallocator: nil)
        else { return nil }
        ptr = p; bytes = b; buffer = buf
    }
    var f16: UnsafeMutablePointer<Float16> { ptr.assumingMemoryBound(to: Float16.self) }
}

/// Image attention on the GPU (MPSGraph scaled-dot-product attention, fp16) for the ANE/GPU hybrid DiT:
/// q chunk [1, 32, C, 128] (q pre-scaled by 1/sqrt(128)), K/V [1, 32, T, 128] -> token-major [C, 4096].
/// Work is encoded on a private serial queue (Metal/MPSGraph encode cost stays off the ANE thread) and every
/// attention command buffer signals a shared event that the ANE thread waits on.
@available(macOS 15.0, iOS 18.0, *)
final class GPUAttention {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let event: MTLSharedEvent
    let C: Int
    private let submitQ = DispatchQueue(label: "qimg.gpu-submit", qos: .userInitiated)
    private let gatherPSO: MTLComputePipelineState
    private var nextValue: UInt64 = 0
    private var exes: [Int: (MPSGraphExecutable, [MPSGraphTensor], MPSGraphTensor, MPSGraphTensor, MPSGraphTensor)] = [:]
    private var tensorData: [String: MPSGraphTensorData] = [:]   // submit queue only
    private let failLock = NSLock()
    private var failure: String? = nil

    static let gatherSource = """
    #include <metal_stdlib>
    using namespace metal;
    // one chunk's K and V ([32][C][128], first nr rows) -> the [32][T][128] attention buffers at row row0
    kernel void gather_kv(device const half4 *ks [[buffer(0)]], device const half4 *vs [[buffer(1)]],
                          device half4 *kd [[buffer(2)]], device half4 *vd [[buffer(3)]],
                          constant uint4 &p [[buffer(4)]],  // T, row0, nr, C
                          uint3 gid [[thread_position_in_grid]]) {
        uint d4 = gid.x, r = gid.y, h = gid.z;
        if (r >= p.z) return;
        uint di = (h * p.x + p.y + r) * 32 + d4, si = (h * p.w + r) * 32 + d4;
        kd[di] = ks[si];
        vd[di] = vs[si];
    }
    """

    init?(C: Int) {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue(), let ev = dev.makeSharedEvent(),
              let lib = try? dev.makeLibrary(source: GPUAttention.gatherSource, options: nil),
              let fn = lib.makeFunction(name: "gather_kv"), let pso = try? dev.makeComputePipelineState(function: fn)
        else { return nil }
        device = dev; queue = q; event = ev; gatherPSO = pso; self.C = C
        nextValue = ev.signaledValue
    }

    var name: String { device.name }

    private func executable(T: Int) -> (MPSGraphExecutable, [MPSGraphTensor], MPSGraphTensor, MPSGraphTensor, MPSGraphTensor) {
        if let e = exes[T] { return e }
        let g = MPSGraph()
        let qs: [NSNumber] = [1, 32, NSNumber(value: C), 128], ks: [NSNumber] = [1, 32, NSNumber(value: T), 128]
        let q = g.placeholder(shape: qs, dataType: .float16, name: "q")
        let k = g.placeholder(shape: ks, dataType: .float16, name: "k")
        let v = g.placeholder(shape: ks, dataType: .float16, name: "v")
        var o = g.scaledDotProductAttention(query: q, key: k, value: v, scale: 1.0, name: "sdpa")
        o = g.transposeTensor(o, dimension: 1, withDimension: 2, name: nil)
        o = g.reshape(o, shape: [NSNumber(value: C), 4096], name: nil)
        let st = { (s: [NSNumber]) in MPSGraphShapedType(shape: s, dataType: .float16) }
        let exe = g.compile(with: MPSGraphDevice(mtlDevice: device), feeds: [q: st(qs), k: st(ks), v: st(ks)],
                            targetTensors: [o], targetOperations: nil, compilationDescriptor: nil)
        let e = (exe, exe.feedTensors ?? [q, k, v], q, k, v)
        exes[T] = e
        return e
    }

    /// Build the MPSGraph executable for T keys ahead of time (first build takes ~0.1-0.3 s).
    func prepare(T: Int) { submitQ.sync { _ = executable(T: T) } }

    private func td(_ b: MTLBuffer, _ shape: [NSNumber]) -> MPSGraphTensorData {
        let key = "\(UInt(bitPattern: Unmanaged.passUnretained(b).toOpaque()))/\(shape)"
        if let t = tensorData[key] { return t }
        let t = MPSGraphTensorData(b, shape: shape, dataType: .float16)
        tensorData[key] = t
        return t
    }

    private func watch(_ cb: MTLCommandBuffer) {
        cb.addCompletedHandler { [weak self] cb in
            if cb.status == .error, let self {
                self.failLock.lock(); self.failure = cb.error?.localizedDescription ?? "command buffer error"; self.failLock.unlock()
            }
        }
    }

    /// Enqueue attention for one query chunk; returns the event value signalled when o is written.
    func attention(q: SharedSurface, k: SharedSurface, v: SharedSurface, o: SharedSurface, T: Int) -> UInt64 {
        nextValue += 1
        let val = nextValue, C = self.C
        submitQ.async { [self] in
            let (exe, order, qt, kt, _) = executable(T: T)
            let cb = MPSCommandBuffer(from: queue)
            let qs: [NSNumber] = [1, 32, NSNumber(value: C), 128], ks: [NSNumber] = [1, 32, NSNumber(value: T), 128]
            let inputs = order.map { t -> MPSGraphTensorData in
                t === qt ? td(q.buffer, qs) : td(t === kt ? k.buffer : v.buffer, ks)
            }
            _ = exe.encode(to: cb, inputs: inputs, results: [td(o.buffer, [NSNumber(value: C), 4096])], executionDescriptor: nil)
            cb.encodeSignalEvent(event, value: val)
            watch(cb)
            cb.commit()
        }
        return val
    }

    /// Enqueue the copy of one chunk's K/V ([32][C][128], first nr rows) into K/V [32][T][128] at row row0.
    func gather(kc: SharedSurface, vc: SharedSurface, kd: SharedSurface, vd: SharedSurface, T: Int, row0: Int, nr: Int) {
        let C = self.C
        submitQ.async { [self] in
            guard let cb = queue.makeCommandBufferWithUnretainedReferences(), let en = cb.makeComputeCommandEncoder() else {
                failLock.lock(); failure = "cannot create command buffer"; failLock.unlock(); return
            }
            var p: (UInt32, UInt32, UInt32, UInt32) = (UInt32(T), UInt32(row0), UInt32(nr), UInt32(C))
            en.setComputePipelineState(gatherPSO)
            en.setBuffer(kc.buffer, offset: 0, index: 0); en.setBuffer(vc.buffer, offset: 0, index: 1)
            en.setBuffer(kd.buffer, offset: 0, index: 2); en.setBuffer(vd.buffer, offset: 0, index: 3)
            en.setBytes(&p, length: 16, index: 4)
            en.dispatchThreads(MTLSize(width: 32, height: C, depth: 32), threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
            en.endEncoding()
            watch(cb)
            cb.commit()
        }
    }

    /// Block until the event reaches v (spin first: the GPU is normally ahead, completion latency matters).
    func wait(_ v: UInt64) throws {
        if event.signaledValue >= v { return }
        var spins = 0
        let t0 = tick()
        while event.signaledValue < v {
            spins += 1
            if spins & 255 == 0 {
                failLock.lock(); let f = failure; failLock.unlock()
                if let f { throw QIError.gpu("attention failed: \(f)") }
                if tick() - t0 > 20_000_000_000 { throw QIError.gpu("attention timed out") }
                if spins > 20_000 { usleep(20) }
            }
        }
    }

    /// Wait for all enqueued work (used before reusing buffers from the CPU or tearing down).
    func drain() {
        submitQ.sync {}
        if let cb = queue.makeCommandBuffer() { cb.commit(); cb.waitUntilCompleted() }
    }
}
