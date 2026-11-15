// hybrid.m — heterogeneous DiT block prototype: p0_qkv / p1_post on the ANE, attention on the GPU (Metal flash attention),
// all tensors in IOSurfaces shared zero-copy (MTLBuffer newBufferWithBytesNoCopy on the IOSurface base address).
//
// Build:  clang -O2 -fobjc-arc -ISources/ANERuntime/include -o out/hybrid Tools/gpu_hybrid/hybrid.m Sources/ANERuntime/ane_rt.m \
//           -framework Foundation -framework IOSurface -framework Metal -ldl
// Run:    out/hybrid <mode> [args]   (under Tools/bench/ane_lock.sh)
//   gpu [reps]           GPU attention alone: 24 chunk dispatches and one 3072-row dispatch (+ numerics vs CPU fp32)
//   pipe [blocks] [reps] ANE-only (surface-bound, like DiTRunner.layer) vs hybrid pipeline over <blocks> chained blocks
//                        (all with block-0 weights); numerics of attention + block output vs ANE-only
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#import <IOSurface/IOSurface.h>
#include <math.h>
#include <mach/mach_time.h>
#include <stdatomic.h>
#import "ane_rt.h"

#define ROOT "/Volumes/Transcend/Developer/qwen-image-ane"
#define WT "/Volumes/Transcend/Developer/qia-wt/gpu-hybrid"
enum { C = 128, NH = 32, HD = 128, H = 4096, NCH = 24, L = 80, S = 3060, T = 3140 };
typedef _Float16 f16;

static double now(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e9;
}
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static double urand(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (rng >> 11) * (1.0 / 9007199254740992.0); }
static float nrand(void) { double u = urand() + 1e-12, v = urand(); return (float)(sqrt(-2 * log(u)) * cos(2 * M_PI * v)); }

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> attnPSO, gatherPSO;

typedef struct { IOSurfaceRef s; f16 *p; id<MTLBuffer> b; size_t n; } Surf;
static Surf surf_new(size_t bytes) {
    Surf r; void *p = NULL;
    r.s = ane_rt_make_surface(bytes, &p); r.p = p; r.n = bytes;
    size_t alloc = IOSurfaceGetAllocSize(r.s), pg = getpagesize();
    r.b = [dev newBufferWithBytesNoCopy:p length:(alloc + pg - 1) / pg * pg options:MTLResourceStorageModeShared deallocator:nil];
    if (!r.b) { fprintf(stderr, "no-copy MTLBuffer failed (ptr %p alloc %zu)\n", p, alloc); exit(1); }
    return r;
}
static Surf surf_wrap(IOSurfaceRef s) {
    Surf r; r.s = s; r.p = IOSurfaceGetBaseAddress(s); r.n = IOSurfaceGetAllocSize(s);
    size_t pg = getpagesize();
    r.b = [dev newBufferWithBytesNoCopy:r.p length:(r.n + pg - 1) / pg * pg options:MTLResourceStorageModeShared deallocator:nil];
    if (!r.b) { fprintf(stderr, "no-copy wrap failed\n"); exit(1); }
    return r;
}

static void metal_init(int rb, int nsg) {
    dev = MTLCreateSystemDefaultDevice();
    queue = [dev newCommandQueue];
    NSError *e = nil;
    NSString *src = [NSString stringWithContentsOfFile:@WT "/Tools/gpu_hybrid/attn.metal" encoding:NSUTF8StringEncoding error:&e];
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.preprocessorMacros = @{@"RB": @(rb), @"NSG": @(nsg)};
    o.mathMode = MTLMathModeFast;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:o error:&e];
    if (!lib) { fprintf(stderr, "metal: %s\n", e.description.UTF8String); exit(1); }
    attnPSO = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"attn"] error:&e];
    gatherPSO = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gather_kv"] error:&e];
    if (!attnPSO || !gatherPSO) { fprintf(stderr, "pso: %s\n", e.description.UTF8String); exit(1); }
}
static int RBv = 1, NSGv = 4, useMPS = 0;
// MPSGraph SDPA: q [nb,32,128,128] (nb chunks), K/V [1,32,T,128] -> out [nb*128, 4096] token-major
static MPSGraphExecutable *mpsExe[2];
static MPSGraphExecutable *mps_build(int nb) {
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *q = [g placeholderWithShape:@[@(nb), @32, @128, @128] dataType:MPSDataTypeFloat16 name:@"q"];
    MPSGraphTensor *k = [g placeholderWithShape:@[@1, @32, @(T), @128] dataType:MPSDataTypeFloat16 name:@"k"];
    MPSGraphTensor *v = [g placeholderWithShape:@[@1, @32, @(T), @128] dataType:MPSDataTypeFloat16 name:@"v"];
    MPSGraphTensor *o = [g scaledDotProductAttentionWithQueryTensor:q keyTensor:k valueTensor:v scale:1.0f name:nil];
    o = [g transposeTensor:o dimension:1 withDimension:2 name:nil];
    o = [g reshapeTensor:o withShape:@[@(nb * 128), @4096] name:nil];
    MPSGraphShapedType *(^st)(NSArray *) = ^(NSArray *sh) { return [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat16]; };
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    return [g compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:dev]
                          feeds:@{q: st(@[@(nb), @32, @128, @128]), k: st(@[@1, @32, @(T), @128]), v: st(@[@1, @32, @(T), @128])}
                  targetTensors:@[o] targetOperations:nil compilationDescriptor:cd];
}
// returns an uncommitted command buffer computing attention for `rows` query rows into o
static id<MTLCommandBuffer> attn_cb(id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> o, int rows);
static void enc_attn(id<MTLComputeCommandEncoder> en, id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> o, int rows) {
    uint32_t t = T;
    [en setComputePipelineState:attnPSO];
    [en setBuffer:q offset:0 atIndex:0]; [en setBuffer:k offset:0 atIndex:1];
    [en setBuffer:v offset:0 atIndex:2]; [en setBuffer:o offset:0 atIndex:3];
    [en setBytes:&t length:4 atIndex:4];
    int bq = NSGv * 8 * RBv;
    [en dispatchThreadgroups:MTLSizeMake(rows / bq, NH, 1) threadsPerThreadgroup:MTLSizeMake(NSGv * 32, 1, 1)];
}
static id<MTLCommandBuffer> attn_cb(id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> o, int rows) {
    if (useMPS) {
        int nb = rows / 128;
        MPSGraphExecutable *exe = mpsExe[nb == 1 ? 0 : 1];
        if (!exe) exe = mpsExe[nb == 1 ? 0 : 1] = mps_build(nb);
        MPSCommandBuffer *cb = [MPSCommandBuffer commandBufferFromCommandQueue:queue];
        static NSMutableDictionary *cache;  // MPSGraphTensorData per (buffer, shape), built once
        if (!cache) cache = [NSMutableDictionary dictionary];
        MPSGraphTensorData *(^td)(id<MTLBuffer>, NSArray *) = ^(id<MTLBuffer> b, NSArray *sh) {
            NSString *key = [NSString stringWithFormat:@"%p/%@", (__bridge void *)b, sh];
            MPSGraphTensorData *t = cache[key];
            if (!t) t = cache[key] = [[MPSGraphTensorData alloc] initWithMTLBuffer:b shape:sh dataType:MPSDataTypeFloat16];
            return t; };
        [exe encodeToCommandBuffer:cb inputsArray:@[td(q, @[@(nb), @32, @128, @128]), td(k, @[@1, @32, @(T), @128]), td(v, @[@1, @32, @(T), @128])]
                      resultsArray:@[td(o, @[@(rows), @4096])] executionDescriptor:nil];
        return cb;
    }
    id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    enc_attn(en, q, k, v, o, rows);
    [en endEncoding];
    return cb;
}
static void enc_gather(id<MTLComputeCommandEncoder> en, Surf kc, Surf vc, id<MTLBuffer> kd, id<MTLBuffer> vd, int c) {
    uint32_t p[4] = {T, L + c * C, (uint32_t)MIN(C, S - c * C), 0};
    [en setComputePipelineState:gatherPSO];
    [en setBuffer:kc.b offset:0 atIndex:0]; [en setBuffer:vc.b offset:0 atIndex:1];
    [en setBuffer:kd offset:0 atIndex:2]; [en setBuffer:vd offset:0 atIndex:3];
    [en setBytes:p length:16 atIndex:4];
    [en dispatchThreads:MTLSizeMake(32, C, NH) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
}

// CPU fp32 reference attention for query rows [r0, r0+n) of a [32][rows][128]-per-chunk Q, K/V [32][T][128]
static void cpu_attn(const f16 *Q, const f16 *K, const f16 *V, float *out /*[n][4096]*/, int r0, int n) {
    float *s = malloc(T * sizeof(float));
    for (int h = 0; h < NH; h++)
        for (int i = r0; i < r0 + n; i++) {
            const f16 *q = Q + (i / 128) * (NH * 128 * 128) + h * 128 * 128 + (i % 128) * 128;
            float mx = -INFINITY;
            for (int j = 0; j < T; j++) {
                const f16 *k = K + ((size_t)h * T + j) * HD;
                float a = 0; for (int d = 0; d < HD; d++) a += (float)q[d] * (float)k[d];
                s[j] = a; if (a > mx) mx = a;
            }
            float sum = 0; for (int j = 0; j < T; j++) { s[j] = expf(s[j] - mx); sum += s[j]; }
            float *o = out + (size_t)(i - r0) * H + h * HD;
            for (int d = 0; d < HD; d++) o[d] = 0;
            for (int j = 0; j < T; j++) {
                const f16 *v = V + ((size_t)h * T + j) * HD; float w = s[j] / sum;
                for (int d = 0; d < HD; d++) o[d] += w * (float)v[d];
            }
        }
    free(s);
}
static void cmp(const char *tag, const f16 *a, const f16 *b, const float *bf, size_t n, size_t stride, size_t width) {
    // compares a vs (b or bf) over n rows of `width` valid columns with row stride `stride`
    double dot = 0, na = 0, nb = 0, mx = 0;
    for (size_t r = 0; r < n; r++)
        for (size_t j = 0; j < width; j++) {
            double x = a[r * stride + j], y = b ? (double)b[r * stride + j] : bf[r * width + j];
            dot += x * y; na += x * x; nb += y * y; if (fabs(x - y) > mx) mx = fabs(x - y);
        }
    printf("  %-34s cos %.6f  max|d| %.4g  (ref rms %.4g)\n", tag, dot / sqrt(na * nb + 1e-30), mx, sqrt(nb / (n * width)));
}

static ANEProgram *load_prog(NSString *mil, NSData *w, NSArray *procs) {
    NSError *e = nil;
    double t0 = now();
    ANEProgram *p = [ANEProgram compileMIL:mil weights:w procedures:procs error:&e];
    if (!p) { fprintf(stderr, "compile: %s\n", e.description.UTF8String); exit(1); }
    fprintf(stderr, "  program loaded in %.2fs (cached %d)\n", now() - t0, p.loadedFromCache);
    return p;
}
static NSString *attn_mil(void) {
    return [NSString stringWithFormat:@"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3500.14.1\"}, {\"coremlc-version\", \"3500.32.1\"}})]\n{\n"
        "    func p0_attn<ios18>(tensor<fp16, [1, 32, %d, 128]> a_q, tensor<fp16, [1, 32, %d, 128]> b_k, tensor<fp16, [1, 32, %d, 128]> c_v) {\n"
        "        bool bF = const()[name = string(\"bF\"), val = bool(false)];\n"
        "        bool bT = const()[name = string(\"bT\"), val = bool(true)];\n"
        "        int32 ax = const()[name = string(\"ax\"), val = int32(-1)];\n"
        "        tensor<int32, [4]> pm = const()[name = string(\"pm\"), val = tensor<int32, [4]>([0, 2, 1, 3])];\n"
        "        tensor<int32, [3]> sh = const()[name = string(\"sh\"), val = tensor<int32, [3]>([1, %d, 4096])];\n"
        "        tensor<fp16, [1, 32, %d, %d]> s = matmul(transpose_x = bF, transpose_y = bT, x = a_q, y = b_k)[name = string(\"s\")];\n"
        "        tensor<fp16, [1, 32, %d, %d]> a = softmax(axis = ax, x = s)[name = string(\"a\")];\n"
        "        tensor<fp16, [1, 32, %d, 128]> o = matmul(transpose_x = bF, transpose_y = bF, x = a, y = c_v)[name = string(\"o\")];\n"
        "        tensor<fp16, [1, %d, 32, 128]> ot = transpose(perm = pm, x = o)[name = string(\"ot\")];\n"
        "        tensor<fp16, [1, %d, 4096]> o_o = reshape(shape = sh, x = ot)[name = string(\"o_o\")];\n"
        "    } -> (o_o);\n}\n", C, T, T, C, C, T, C, T, C, C, C];
}

static void fill_rand(f16 *p, size_t n, float sc) { for (size_t i = 0; i < n; i++) p[i] = (f16)(nrand() * sc); }
static void check_contig(ANEProgram *p, int proc, BOOL out, int i, size_t logical) {
    NSDictionary *d = out ? [p outputLayout:i procedure:proc] : [p inputLayout:i procedure:proc];
    size_t need = [d[@"BatchStride"] unsignedLongLongValue] * MAX(1, [d[@"Batches"] unsignedLongLongValue]);
    size_t rs = [d[@"RowStride"] unsignedLongLongValue], w = [d[@"Width"] unsignedLongLongValue];
    if (d.count && (need != logical || rs != w * 2)) {
        fprintf(stderr, "non-contiguous layout proc %d %s %d: %s\n", proc, out ? "out" : "in", i, d.description.UTF8String);
        exit(1);
    }
}

// ------------------------------------------------------------------------------------------------------------- gpu
static void mode_gpu(int reps) {
    Surf K = surf_new((size_t)NH * T * HD * 2), V = surf_new((size_t)NH * T * HD * 2);
    Surf Q = surf_new((size_t)NCH * NH * C * HD * 2), O = surf_new((size_t)NCH * C * H * 2);
    // q ~ RMS-normed / sqrt(128) scale, k RMS-normed (|k| ~ sqrt(128) * gain): logits of O(1..10)
    fill_rand(Q.p, Q.n / 2, 0.25f); fill_rand(K.p, K.n / 2, 1.5f); fill_rand(V.p, V.n / 2, 1.0f);
    Surf Oc[NCH], Qc[NCH];
    for (int c = 0; c < NCH; c++) {
        Qc[c] = surf_new(NH * C * HD * 2); Oc[c] = surf_new(C * H * 2);
        memcpy(Qc[c].p, Q.p + (size_t)c * NH * C * HD, NH * C * HD * 2);
    }
    for (int it = 0; it < 2; it++) {
        double best1 = 1e9, best24 = 1e9, gt1 = 1e9, gt24 = 1e9;
        for (int r = 0; r < reps; r++) {
            id<MTLCommandBuffer> cb = attn_cb(Q.b, K.b, V.b, O.b, NCH * C);
            double t0 = now(); [cb commit]; [cb waitUntilCompleted]; double t1 = now();
            best1 = MIN(best1, t1 - t0); gt1 = MIN(gt1, cb.GPUEndTime - cb.GPUStartTime);
            // 24 chunk dispatches, one command buffer each (the pipelined form)
            NSMutableArray *cbs = [NSMutableArray array];
            t0 = now();
            for (int c = 0; c < NCH; c++) {
                id<MTLCommandBuffer> cc = attn_cb(Qc[c].b, K.b, V.b, Oc[c].b, C);
                [cc commit]; [cbs addObject:cc];
            }
            [(id<MTLCommandBuffer>)cbs.lastObject waitUntilCompleted];
            t1 = now();
            double g = [(id<MTLCommandBuffer>)cbs.lastObject GPUEndTime] - [(id<MTLCommandBuffer>)cbs.firstObject GPUStartTime];
            best24 = MIN(best24, t1 - t0); gt24 = MIN(gt24, g);
        }
        if (it == 1) {
            double fl = 4.0 * NCH * C * T * HD * NH;
            printf("GPU attention %s RB=%d NSG=%d: one 3072-row dispatch %.2f ms wall (%.2f GPU, %.2f TFLOPS); 24 chunk cmdbufs %.2f ms wall (%.2f GPU first-start..last-end, %.3f ms/chunk)\n",
                   useMPS ? "MPSGraph-SDPA" : "custom", RBv, NSGv, best1 * 1e3, gt1 * 1e3, fl / gt1 / 1e12, best24 * 1e3, gt24 * 1e3, gt24 * 1e3 / NCH);
        }
    }
    float *ref = malloc((size_t)32 * H * 4);
    cpu_attn(Q.p, K.p, V.p, ref, 0, 16);
    cmp("gpu full vs cpu fp32 rows 0-15", O.p, NULL, ref, 16, H, H);
    cmp("gpu chunk0 vs cpu fp32 rows 0-15", Oc[0].p, NULL, ref, 16, H, H);
    cpu_attn(Q.p, K.p, V.p, ref, NCH * C - 16, 16);
    cmp("gpu full vs cpu fp32 rows 3056-71", O.p + (size_t)(NCH * C - 16) * H, NULL, ref, 16, H, H);
}

// ------------------------------------------------------------------------------------------------------------ pipe
typedef struct {
    ANEProgram *blk, *att;
    Surf X[2][NCH], CS[NCH], SN[NCH], KC[NCH], VC[NCH], QC[NCH], OC[NCH];
    Surf KV[2][2];                // [buffer][k/v] for the GPU path (double-buffered across blocks)
    Surf AK, AV;                  // attention program's b_k / c_v (ANE path)
    id qkvReq[2][NCH], postReq[2][NCH], attReq[NCH];
} Ctx;

static void ane(ANEProgram *p, id req) {
    NSError *e = nil;
    if (![p evalRequest:req error:&e]) { fprintf(stderr, "eval: %s\n", e.description.UTF8String); exit(1); }
}

// ANE-only block, same dataflow as DiTRunner.layer (K/V rows memcpy into the attention surfaces, q/o surface-bound).
static void block_ane(Ctx *x, int s, double *tq, double *ta, double *tp) {
    double t0 = now();
    for (int c = 0; c < NCH; c++) {
        ane(x->blk, x->qkvReq[s][c]);
        int nr = MIN(C, S - c * C);
        for (int h = 0; h < NH; h++) {
            memcpy(x->AK.p + ((size_t)h * T + L + c * C) * HD, x->KC[c].p + h * C * HD, nr * HD * 2);
            memcpy(x->AV.p + ((size_t)h * T + L + c * C) * HD, x->VC[c].p + h * C * HD, nr * HD * 2);
        }
    }
    double t1 = now(); *tq += t1 - t0;
    for (int c = 0; c < NCH; c++) {
        double a = now(); ane(x->att, x->attReq[c]);
        double b = now(); ane(x->blk, x->postReq[s][c]);
        double d = now(); *ta += b - a; *tp += d - b;
    }
}

static dispatch_queue_t gq;   // GPU submission thread (keeps Metal/MPSGraph encode cost off the ANE thread)
static int asyncSubmit = 1;
static double gpu_enc_time = 0;
static void gpu_gather_chunk_sync(Ctx *x, int kvb, int c) {
    id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    enc_gather(en, x->KC[c], x->VC[c], x->KV[kvb][0].b, x->KV[kvb][1].b, c);
    [en endEncoding]; [cb commit];
}
static id<MTLSharedEvent> ev;
static uint64_t evv = 0;
static void gpu_gather_chunk(Ctx *x, int kvb, int c) {
    if (asyncSubmit) dispatch_async(gq, ^{ gpu_gather_chunk_sync(x, kvb, c); });
    else gpu_gather_chunk_sync(x, kvb, c);
}
static void gpu_attn_block_sync(Ctx *x, int kvb, uint64_t base) {
    double t0 = now();
    for (int c = 0; c < NCH; c++) {
        id<MTLCommandBuffer> cb = attn_cb(x->QC[c].b, x->KV[kvb][0].b, x->KV[kvb][1].b, x->OC[c].b, C);
        [cb encodeSignalEvent:ev value:base + c + 1];
        [cb commit];
    }
    gpu_enc_time += now() - t0;
}
static void gpu_attn_block(Ctx *x, int kvb, uint64_t base) {
    if (asyncSubmit) dispatch_async(gq, ^{ gpu_attn_block_sync(x, kvb, base); });
    else gpu_attn_block_sync(x, kvb, base);
}
static double gpu_wait_total = 0, hyb_post = 0, hyb_qkv = 0, hyb_misc = 0;
static void wait_ev(uint64_t v) {
    double t0 = now();
    while (ev.signaledValue < v) { /* spin: completion latency matters more than one CPU core */ }
    gpu_wait_total += now() - t0;
}

// Hybrid: nb chained blocks. ANE: qkv(b,·) ... then per chunk: wait GPU attn(b,c) -> post(b,c) -> qkv(b+1,c) -> GPU gather(b+1,c).
static void run_hybrid(Ctx *x, int nb, double *tblocks) {
    double t0 = now();
    for (int c = 0; c < NCH; c++) { ane(x->blk, x->qkvReq[0][c]); gpu_gather_chunk(x, 0, c); }
    uint64_t base = evv;
    gpu_attn_block(x, 0, base);
    double tprev = now(); tblocks[0] = tprev - t0;  // prologue (qkv of block 0)
    for (int b = 0; b < nb; b++) {
        int s = b & 1;
        for (int c = 0; c < NCH; c++) {
            wait_ev(base + c + 1);
            double a = now();
            ane(x->blk, x->postReq[s][c]);
            double d = now(); hyb_post += d - a;
            if (b + 1 < nb) { ane(x->blk, x->qkvReq[1 - s][c]); double e = now(); hyb_qkv += e - d; gpu_gather_chunk(x, (b + 1) & 1, c); hyb_misc += now() - e; }
        }
        base += NCH; evv = base;
        if (b + 1 < nb) gpu_attn_block(x, (b + 1) & 1, base);
        double t = now(); tblocks[b + 1] = t - tprev; tprev = t;
    }
}

static void mode_pipe(int nb, int reps) {
    NSError *e = nil;
    NSString *pack = @ROOT "/models/ane_phone/dit_lut4";
    NSString *bmil = [NSString stringWithContentsOfFile:[pack stringByAppendingPathComponent:@"dit_b00.mil"] encoding:NSUTF8StringEncoding error:&e];
    NSData *bw = [NSData dataWithContentsOfFile:[pack stringByAppendingPathComponent:@"dit_b00.bin"] options:NSDataReadingMappedAlways error:&e];
    Ctx *x = calloc(1, sizeof(Ctx));
    size_t xb = C * H * 2, hb = NH * C * HD * 2;
    x->blk = load_prog(bmil, bw, @[@{@"in": @[@(xb), @(C * HD * 2), @(C * HD * 2), @(H * 2)], @"out": @[@(hb), @(hb), @(hb)]},
                                   @{@"in": @[@(xb), @(xb), @(H * 2), @(H * 2), @(H * 2)], @"out": @[@(xb)]}]);
    x->att = load_prog(attn_mil(), nil, @[@{@"in": @[@(hb), @((size_t)NH * T * HD * 2), @((size_t)NH * T * HD * 2)], @"out": @[@(xb)]}]);
    printf("qkv in %s out %s | post in %s | attn in %s\n", [[x->blk inputNames:0] componentsJoinedByString:@","].UTF8String,
           [[x->blk outputNames:0] componentsJoinedByString:@","].UTF8String, [[x->blk inputNames:1] componentsJoinedByString:@","].UTF8String,
           [[x->att inputNames:0] componentsJoinedByString:@","].UTF8String);
    check_contig(x->blk, 0, NO, 0, xb); check_contig(x->blk, 0, NO, 1, C * HD * 2);
    for (int i = 0; i < 3; i++) check_contig(x->blk, 0, YES, i, hb);
    check_contig(x->blk, 1, NO, 0, xb); check_contig(x->blk, 1, NO, 1, xb); check_contig(x->blk, 1, YES, 0, xb);
    check_contig(x->att, 0, NO, 0, hb); check_contig(x->att, 0, NO, 1, (size_t)NH * T * HD * 2); check_contig(x->att, 0, YES, 0, xb);
    // modulation vectors (program-owned surfaces): small random shift/scale/gates
    for (int i = 3; i < 4; i++) fill_rand([x->blk inputPtr:i procedure:0], H, 0.1f);
    for (int i = 2; i < 5; i++) fill_rand([x->blk inputPtr:i procedure:1], H, 0.3f);
    for (int s = 0; s < 2; s++) for (int c = 0; c < NCH; c++) x->X[s][c] = surf_new(xb);
    for (int c = 0; c < NCH; c++) {
        x->CS[c] = surf_new(C * HD * 2); x->SN[c] = surf_new(C * HD * 2);
        for (int i = 0; i < C * HD; i++) { float a = (float)(urand() * 2 * M_PI); x->CS[c].p[i] = (f16)cosf(a); x->SN[c].p[i] = (f16)sinf(a); }
        x->KC[c] = surf_new(hb); x->VC[c] = surf_new(hb); x->QC[c] = surf_new(hb); x->OC[c] = surf_new(xb);
    }
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) x->KV[i][j] = surf_new((size_t)NH * T * HD * 2);
    x->AK = surf_wrap([x->att inputSurface:1 procedure:0]); x->AV = surf_wrap([x->att inputSurface:2 procedure:0]);
    id N = [NSNull null];
#define B(v) ((__bridge id)(v).s)
    for (int s = 0; s < 2; s++)
        for (int c = 0; c < NCH; c++) {
            x->qkvReq[s][c] = [x->blk requestForProcedure:0 inputs:@[B(x->X[s][c]), B(x->CS[c]), B(x->SN[c]), N]
                                                  outputs:@[B(x->KC[c]), B(x->VC[c]), B(x->QC[c])]];
            x->postReq[s][c] = [x->blk requestForProcedure:1 inputs:@[B(x->X[s][c]), B(x->OC[c]), N, N, N] outputs:@[B(x->X[1 - s][c])]];
        }
    for (int c = 0; c < NCH; c++) x->attReq[c] = [x->att requestForProcedure:0 inputs:@[B(x->QC[c]), N, N] outputs:@[B(x->OC[c])]];
    // text K/V rows 0..79 (constant here): real-looking values = qkv output of a random x chunk
    f16 *x0 = malloc(NCH * xb);
    for (int c = 0; c < NCH; c++) { fill_rand(x0 + (size_t)c * C * H, C * H, 1.0f); memcpy(x->X[0][c].p, x0 + (size_t)c * C * H, xb); }
    ane(x->blk, x->qkvReq[0][NCH - 1]);
    Surf *kd[3] = {&x->AK, &x->KV[0][0], &x->KV[1][0]}, *vd[3] = {&x->AV, &x->KV[0][1], &x->KV[1][1]};
    for (int k = 0; k < 3; k++)
        for (int h = 0; h < NH; h++) {
            memcpy(kd[k]->p + (size_t)h * T * HD, x->KC[NCH - 1].p + h * C * HD, L * HD * 2);
            memcpy(vd[k]->p + (size_t)h * T * HD, x->VC[NCH - 1].p + h * C * HD, L * HD * 2);
        }
    ev = [dev newSharedEvent];
    f16 *refX = malloc(NCH * xb), *refO = malloc(NCH * xb), *refQ = malloc((size_t)NCH * hb);

    // ---- correctness: ANE-only chain vs hybrid chain from the same x0
    double tq = 0, ta = 0, tp = 0, tb[64];
    for (int b = 0; b < nb; b++) block_ane(x, b & 1, &tq, &ta, &tp);
    for (int c = 0; c < NCH; c++) memcpy(refQ + (size_t)c * NH * C * HD, x->QC[c].p, hb);
    for (int c = 0; c < NCH; c++) { memcpy(refX + (size_t)c * C * H, x->X[nb & 1][c].p, xb); memcpy(refO + (size_t)c * C * H, x->OC[c].p, xb); }
    for (int c = 0; c < NCH; c++) memcpy(x->X[0][c].p, x0 + (size_t)c * C * H, xb);
    run_hybrid(x, nb, tb);
    printf("numerics after %d chained blocks (hybrid vs ANE-only; image rows 0..%d):\n", nb, S - 1);
    {
        f16 *ho = malloc(NCH * xb), *hx = malloc(NCH * xb);
        for (int c = 0; c < NCH; c++) { memcpy(ho + (size_t)c * C * H, x->OC[c].p, xb); memcpy(hx + (size_t)c * C * H, x->X[nb & 1][c].p, xb); }
        cmp("attention out (last block)", ho, refO, NULL, S, H, H);
        cmp("block output x", hx, refX, NULL, S, H, H);
        // fp32 reference attention on the hybrid's last-block q / K / V (rows 0..15 and 3040..3055)
        f16 *hq = malloc((size_t)NCH * hb);
        for (int c = 0; c < NCH; c++) memcpy(hq + (size_t)c * NH * C * HD, x->QC[c].p, hb);
        float *ref = malloc((size_t)16 * H * 4);
        int kvb = (nb - 1) & 1;
        cpu_attn(hq, x->KV[kvb][0].p, x->KV[kvb][1].p, ref, 0, 16);
        cmp("GPU attn vs fp32 rows 0-15", ho, NULL, ref, 16, H, H);
        cpu_attn(hq, x->KV[kvb][0].p, x->KV[kvb][1].p, ref, 3040, 16);
        cmp("GPU attn vs fp32 rows 3040-3055", ho + (size_t)3040 * H, NULL, ref, 16, H, H);
        // ANE attention vs fp32 on the same inputs (q of the last block from the ANE chain = refQ, AK/AV)
        cpu_attn(refQ, x->AK.p, x->AV.p, ref, 0, 16);
        cmp("ANE attn vs fp32 rows 0-15 (ANE chain)", refO, NULL, ref, 16, H, H);
    }

    // ---- timing
    double bestA = 1e9, bestH = 1e9, bq = 0, ba = 0, bp = 0, bpro = 0;
    for (int r = 0; r < reps; r++) {
        tq = ta = tp = 0;
        double t0 = now();
        for (int b = 0; b < nb; b++) block_ane(x, b & 1, &tq, &ta, &tp);
        double ta_ = (now() - t0) / nb;
        if (ta_ < bestA) { bestA = ta_; bq = tq / nb; ba = ta / nb; bp = tp / nb; }
        gpu_wait_total = hyb_post = hyb_qkv = hyb_misc = gpu_enc_time = 0;
        run_hybrid(x, nb, tb);
        double steady = 0; for (int b = 1; b < nb; b++) steady += tb[b];  // blocks 0..nb-2 include next block's qkv
        steady /= (nb - 1);
        if (steady < bestH) { bestH = steady; bpro = tb[0]; }
        printf("  rep %d: ANE-only %.1f ms/block | hybrid steady %.1f ms/block (prologue qkv %.1f, last block post-only %.1f, ANE waited on GPU %.1f ms total)\n",
               r, ta_ * 1e3, steady * 1e3, tb[0] * 1e3, tb[nb] * 1e3, gpu_wait_total * 1e3);
        printf("         hybrid ANE eval time per block: post %.1f ms, qkv %.1f ms (vs ANE-only post %.1f, qkv+memcpy %.1f); gather submit %.2f ms; attn encode %.2f ms/block (%s)\n",
               hyb_post / nb * 1e3, hyb_qkv / (nb - 1) * 1e3, tp / nb * 1e3, tq / nb * 1e3, hyb_misc / (nb - 1) * 1e3, gpu_enc_time / nb * 1e3, asyncSubmit ? "async thread" : "on ANE thread");
    }
    printf("ANE-only: %.1f ms/block (qkv+memcpy %.1f, attn %.1f, post %.1f)\n", bestA * 1e3, bq * 1e3, ba * 1e3, bp * 1e3);
    printf("hybrid  : %.1f ms/block steady state -> x32 = %.2f s/step (ANE-only %.2f)\n", bestH * 1e3, bestH * 32, bestA * 32);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *mode = argc > 1 ? argv[1] : "gpu";
        if (getenv("RB")) RBv = atoi(getenv("RB"));
        if (getenv("NSG")) NSGv = atoi(getenv("NSG"));
        if (getenv("MPS")) useMPS = atoi(getenv("MPS"));
        if (getenv("ASYNC")) asyncSubmit = atoi(getenv("ASYNC"));
        gq = dispatch_queue_create("gpu.submit", DISPATCH_QUEUE_SERIAL);
        metal_init(RBv, NSGv);
        printf("GPU: %s\n", dev.name.UTF8String);
        if (!strcmp(mode, "gpu")) mode_gpu(argc > 2 ? atoi(argv[2]) : 5);
        else if (!strcmp(mode, "pipe")) mode_pipe(argc > 2 ? atoi(argv[2]) : 4, argc > 3 ? atoi(argv[3]) : 3);
    }
    return 0;
}
