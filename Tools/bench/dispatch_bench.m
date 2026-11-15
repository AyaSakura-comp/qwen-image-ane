// dispatch_bench.m — per-eval dispatch overhead of the ANE runtime (host -> ANE -> host) and alternative submit paths.
// Build (from the repo root):
//   clang -O2 -fobjc-arc -ISources/ANERuntime/include -o build/dispatch_bench Tools/bench/dispatch_bench.m \
//         Sources/ANERuntime/ane_rt.m -framework Foundation -framework IOSurface -ldl
// Run under the lock:  Tools/bench/ane_lock.sh build/dispatch_bench [tiny|block|all] [pack_dir]
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#include <mach/mach_time.h>
#include <pthread.h>
#import "ane_rt.h"

static double now_us(void) {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e3;
}
static int cmpd(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return x < y ? -1 : x > y; }

typedef BOOL (^EvalFn)(void);
static void report(const char *tag, double *t, int n) {
    double s = 0; for (int i = 0; i < n; i++) s += t[i];
    qsort(t, n, sizeof(double), cmpd);
    printf("  %-44s med %8.1f us  p10 %8.1f  p90 %8.1f  mean %8.1f\n", tag, t[n / 2], t[n / 10], t[n * 9 / 10], s / n);
}
static double timeit(const char *tag, int n, EvalFn f) {
    double *t = malloc(sizeof(double) * n);
    for (int i = 0; i < 5; i++) if (!f()) { printf("  %-44s FAILED\n", tag); free(t); return -1; }
    for (int i = 0; i < n; i++) { double t0 = now_us(); if (!f()) { printf("  %-44s FAILED at %d\n", tag, i); free(t); return -1; } t[i] = now_us() - t0; }
    report(tag, t, n);
    double m = t[n / 2]; free(t); return m;
}

static BOOL evalQ(id mdl, id req, unsigned q, NSDictionary *opt) {
    NSError *e = nil;
    BOOL ok = ((BOOL(*)(id, SEL, unsigned, id, id, NSError **))objc_msgSend)(mdl, @selector(evaluateWithQoS:options:request:error:), q, opt, req, &e);
    if (!ok) { static int once = 0; if (once++ < 3) NSLog(@"eval err: %@", e); }
    return ok;
}

static NSString *HDR = @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3500.14.1\"}, {\"coremlc-version\", \"3500.32.1\"}})]\n{\n";

static ANEProgram *tinyProgram(int ch, int w) {
    NSString *mil = [HDR stringByAppendingFormat:
        @"    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> a_x) {\n"
         "        tensor<fp16, [1, %d, 1, %d]> o_y = add(x = a_x, y = a_x)[name = string(\"o_y\")];\n"
         "    } -> (o_y);\n}\n", ch, w, ch, w];
    NSError *e = nil;
    ANEProgram *p = [ANEProgram compileMIL:mil weights:nil procedures:@[@{@"in": @[@(ch * w * 2)], @"out": @[@(ch * w * 2)]}] error:&e];
    if (!p) NSLog(@"tiny compile: %@", e);
    return p;
}

static ANEProgram *attnProgram(int C, int T) {
    NSString *body = [NSString stringWithFormat:
        @"    func p0_attn<ios18>(tensor<fp16, [1, 32, %d, 128]> a_q, tensor<fp16, [1, 32, %d, 128]> b_k, tensor<fp16, [1, 32, %d, 128]> c_v) {\n"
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
    NSError *e = nil;
    ANEProgram *p = [ANEProgram compileMIL:[HDR stringByAppendingString:body] weights:nil
                                procedures:@[@{@"in": @[@(32 * C * 256), @(32 * T * 256), @(32 * T * 256)], @"out": @[@(C * 4096 * 2)]}] error:&e];
    if (!p) NSLog(@"attn compile: %@", e);
    return p;
}

static ANEProgram *blockProgram(NSString *pack, NSString *name) {
    NSData *mj = [NSData dataWithContentsOfFile:[pack stringByAppendingPathComponent:@"manifest.json"]];
    NSDictionary *m = [NSJSONSerialization JSONObjectWithData:mj options:0 error:nil];
    NSDictionary *ent = m[@"programs"][name];
    NSString *mil = [NSString stringWithContentsOfFile:[pack stringByAppendingPathComponent:ent[@"mil"]] encoding:NSUTF8StringEncoding error:nil];
    NSData *w = [NSData dataWithContentsOfFile:[pack stringByAppendingPathComponent:ent[@"bin"]] options:NSDataReadingMappedAlways error:nil];
    NSMutableArray *procs = [NSMutableArray array];
    for (NSDictionary *p in ent[@"procs"]) {
        NSMutableArray *ins = [NSMutableArray array], *outs = [NSMutableArray array];
        for (NSArray *t in p[@"inputs"]) { long n = 2; for (NSNumber *d in t[1]) n *= d.longValue; [ins addObject:@(n)]; }
        for (NSArray *t in p[@"outputs"]) { long n = 2; for (NSNumber *d in t[1]) n *= d.longValue; [outs addObject:@(n)]; }
        [procs addObject:@{@"in": ins, @"out": outs}];
    }
    NSError *e = nil;
    ANEProgram *p = [ANEProgram compileMIL:mil weights:w procedures:procs error:&e];
    if (!p) NSLog(@"block compile: %@", e);
    else printf("loaded %s (cached=%d, load %.2fs)\n", name.UTF8String, p.loadedFromCache, p.loadSeconds);
    return p;
}

static id rebuildRequest(id req) {
    return ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(NSClassFromString(@"_ANERequest"),
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        [req valueForKey:@"inputArray"], [req valueForKey:@"inputIndexArray"], [req valueForKey:@"outputArray"],
        [req valueForKey:@"outputIndexArray"], nil, nil, [req valueForKey:@"procedureIndex"]);
}

// Hardware execution time via perf stats (if the framework fills it in for us).
static double hwTimeUs(id mdl, id req, int reps) {
    id st = nil;
    const char *pst = getenv("DB_PSTYPE");
    if (pst) {
        void *ptr; IOSurfaceRef s = ane_rt_make_surface(1 << 20, &ptr);
        st = ((id(*)(Class, SEL, IOSurfaceRef, long))objc_msgSend)(NSClassFromString(@"_ANEPerformanceStatsIOSurface"),
                                                                   @selector(objectWithIOSurface:statType:), s, atol(pst));
    }
    id r = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(NSClassFromString(@"_ANERequest"),
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        [req valueForKey:@"inputArray"], [req valueForKey:@"inputIndexArray"], [req valueForKey:@"outputArray"],
        [req valueForKey:@"outputIndexArray"], nil, st ? @[st] : nil, [req valueForKey:@"procedureIndex"]);
    unsigned oldMask = ((unsigned(*)(id, SEL))objc_msgSend)(mdl, @selector(perfStatsMask));
    if (!getenv("ANE_RT_PERFMASK")) ((void(*)(id, SEL, unsigned))objc_msgSend)(mdl, @selector(setPerfStatsMask:), 0xffffffff);
    double best = 1e18;
    for (int i = 0; i < reps; i++) {
        unsigned msk = getenv("DB_PSMASK") ? (unsigned)strtoul(getenv("DB_PSMASK"), 0, 0) : 1;
        if (!evalQ(mdl, r, 21, @{@"kANEFPerformanceStatsMaskKey": @(msk)})) break;
        id ps = [r valueForKey:@"perfStats"]; if ([ps isKindOfClass:NSArray.class]) ps = [ps firstObject];
        unsigned long long ns = 0;
        @try { ns = ((unsigned long long(*)(id, SEL))objc_msgSend)(ps, @selector(hwExecutionTime)); } @catch (id ex) {}
        if (i == 0 && getenv("DB_VERBOSE")) {
            NSLog(@"perfStats: %@ arr=%@", ps, [r valueForKey:@"perfStatsArray"]);
            id arr = [r valueForKey:@"perfStatsArray"];
            if ([arr count]) { IOSurfaceRef sf = (__bridge IOSurfaceRef)[[arr[0] valueForKey:@"stats"] valueForKey:@"ioSurface"];
                if (!sf) sf = (__bridge IOSurfaceRef)[arr[0] valueForKey:@"stats"];
                uint32_t *w = IOSurfaceGetBaseAddress(sf); printf("  stats words:"); for (int k = 0; k < 16; k++) printf(" %08x", w[k]); printf("\n"); }
        }
        if (ns && ns / 1e3 < best) best = ns / 1e3;
    }
    ((void(*)(id, SEL, unsigned))objc_msgSend)(mdl, @selector(setPerfStatsMask:), oldMask);
    return best < 1e17 ? best : -1;
}

// Async submission: a completion handler on the request makes evaluateWithQoS return before the ANE finishes
// (up to queueDepth requests in flight). Measures submit cost and back-to-back throughput.
static double asyncThroughput(id mdl, id req, int n, int depth, BOOL verbose) {
    id r = rebuildRequest(req);
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block int calls = 0;
    void (^h)(uint64_t, uint64_t) = ^(uint64_t a, uint64_t b) {
        if (verbose && calls == 0) printf("  completion handler args: a=0x%llx b=0x%llx (thread %p)\n", a, b, (void *)pthread_self());
        calls++;
        dispatch_semaphore_signal(done);
    };
    ((void(*)(id, SEL, id))objc_msgSend)(r, @selector(setCompletionHandler:), h);
    double sub = 0, t0 = now_us();
    int inflight = 0;
    for (int i = 0; i < n; i++) {
        if (inflight >= depth) { dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER); inflight--; }
        double ts = now_us();
        if (!evalQ(mdl, r, 21, @{})) return -1;
        sub += now_us() - ts; inflight++;
    }
    while (inflight-- > 0) dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    double tot = now_us() - t0;
    printf("  async depth %-2d: %8.1f us/eval throughput, submit call %6.1f us (handler calls %d)\n", depth, tot / n, sub / n, calls);
    return tot / n;
}

static void benchProc(const char *name, ANEProgram *prog, int pi, int n, BOOL full) {
    id mdl = [prog aneModel], req = [prog aneRequest:pi];
    printf("\n== %s (procedure %d), n=%d\n", name, pi, n);
    double base = timeit("evaluateWithQoS:21 opts @{} (baseline)", n, ^{ return evalQ(mdl, req, 21, @{}); });
    double hw = hwTimeUs(mdl, req, 10);
    if (hw > 0) printf("  hw execution time (perf stats)                 %8.1f us  -> host overhead ~ %.1f us\n", hw, base - hw);
    else printf("  hw execution time: not reported\n");
    printf("  model queueDepth=%d\n", ((char(*)(id, SEL))objc_msgSend)(mdl, @selector(queueDepth)));
    for (int d = 1; d <= 4; d *= 2) asyncThroughput(mdl, req, n, d, d == 1);
    if (!full) return;
    for (unsigned q = 0; q <= 33; q += (q < 9 ? 9 : 4 * 2)) {
        char t[64]; snprintf(t, 64, "evaluateWithQoS:%u", q);
        timeit(t, n, ^{ return evalQ(mdl, req, q, @{}); });
    }
    timeit("rebuild _ANERequest + eval", n, ^{ return evalQ(mdl, rebuildRequest(req), 21, @{}); });
    for (NSString *k in @[@"kANEFDisableIOFencesUseSharedEventsKey", @"kANEFEnableLateLatchKey", @"kANEFSkipPreparePhaseKey",
                          @"kANEFEnableFWToFWSignal", @"kANEFEnablePowerSavingKey", @"kANEFKeepModelMemoryWiredKey"]) {
        NSDictionary *o = @{k: @YES};
        timeit([k UTF8String] + 5, n, ^{ return evalQ(mdl, req, 21, o); });
    }
    id client = [mdl valueForKey:@"sharedConnection"], amdl = [mdl valueForKey:@"model"];
    timeit("_ANEClient evaluateWithModel:qos:21", n, ^{
        NSError *e = nil;
        return ((BOOL(*)(id, SEL, id, id, id, unsigned, NSError **))objc_msgSend)(client, @selector(evaluateWithModel:options:request:qos:error:), amdl, @{}, req, 21, &e);
    });
    timeit("_ANEClient doEvaluateDirectWithModel:qos:21", n, ^{
        NSError *e = nil;
        return ((BOOL(*)(id, SEL, id, id, id, unsigned, NSError **))objc_msgSend)(client, @selector(doEvaluateDirectWithModel:options:request:qos:error:), amdl, @{}, req, 21, &e);
    });
    {
        BOOL rt = ((BOOL(*)(id, SEL))objc_msgSend)(client, @selector(beginRealTimeTask));
        printf("  beginRealTimeTask -> %d\n", rt);
        timeit("_ANEClient evaluateRealTimeWithModel", n, ^{
            NSError *e = nil;
            BOOL ok = ((BOOL(*)(id, SEL, id, id, id, NSError **))objc_msgSend)(client, @selector(evaluateRealTimeWithModel:options:request:error:), amdl, @{}, req, &e);
            static int once; if (!ok && !once++) NSLog(@"realtime err %@", e);
            return ok;
        });
        timeit("evaluateWithQoS:0 inside realtime task", n, ^{ return evalQ(mdl, req, 0, @{}); });
        ((BOOL(*)(id, SEL))objc_msgSend)(client, @selector(endRealTimeTask));
    }
    // Map the request's IOSurfaces once (cacheInference) and evaluate the same request again.
    NSError *e = nil;
    BOOL mapped = ((BOOL(*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(mdl, @selector(mapIOSurfacesWithRequest:cacheInference:error:), req, YES, &e);
    printf("  mapIOSurfacesWithRequest:cacheInference:YES -> %d %s\n", mapped, e ? e.description.UTF8String : "");
    if (mapped) {
        timeit("eval after mapIOSurfaces(cacheInference)", n, ^{ return evalQ(mdl, req, 21, @{}); });
        ((void(*)(id, SEL, id))objc_msgSend)(mdl, @selector(unmapIOSurfacesWithRequest:), req);
    }
}


// ---------------------------------------------------------------------------------------------------------------
// One DiT block exactly like DiTRunner.layer (24 chunks x {p0_qkv, attn, p1_post} + the CPU copies), run
//   mode 0: synchronous (current engine)
//   mode 1: synchronous, attention output surface bound as p1_post's b_o (no o_o -> b_o copy)
//   mode 2: pipelined: double-buffered procedures, async submit, CPU copies overlap the ANE, attn+post queued
//           back-to-back (relies on in-order execution of one process's requests)
// Returns ms per block; out receives the final x for the correctness comparison.
enum { C_ = 128, H_ = 4096, NH_ = 32, HD_ = 128 };
static size_t lbytes(ANEProgram *p, int proc, BOOL out, int i, size_t logical) {
    NSDictionary *l = out ? [p outputLayout:i procedure:proc] : [p inputLayout:i procedure:proc];
    size_t rs = [l[@"RowStride"] unsignedLongValue], w = [l[@"Width"] unsignedLongValue];
    if (l.count && rs != w * 2) { static int once; if (!once++) NSLog(@"note: padded layout %@", l); }
    return logical;
}
static double runBlock(ANEProgram *b, ANEProgram *a, int mode, int n, int T, int k0, int kvRows,
                       const _Float16 *x0, const _Float16 *cosb, const _Float16 *sinb, _Float16 *x, BOOL *orderOK) {
    memcpy(x, x0, (size_t)n * C_ * H_ * 2);
    _Float16 *qs = malloc((size_t)n * NH_ * C_ * HD_ * 2);
    // procedure indices: qkv[2], attn[2], post[2]
    static int Q[2], A[3], P[3], setup = -1;
    if (setup < 0) {
        Q[0] = 0; P[0] = 1; A[0] = 0;
        Q[1] = [b cloneProcedure:0];
        [b bindSurface:[b inputSurface:3 procedure:0] isOutput:NO index:3 procedure:Q[1]];  // shared modulation
        for (int k = 1; k < 3; k++) {
            P[k] = [b cloneProcedure:1]; A[k] = [a cloneProcedure:0];
            for (int i = 2; i < 5; i++) [b bindSurface:[b inputSurface:i procedure:1] isOutput:NO index:i procedure:P[k]];
            [a bindSurface:[a inputSurface:1 procedure:0] isOutput:NO index:1 procedure:A[k]];  // shared K/V
            [a bindSurface:[a inputSurface:2 procedure:0] isOutput:NO index:2 procedure:A[k]];
        }
        setup = 0;
    }
    if (mode >= 1 && setup == 0) {  // p1_post copy k reads attention copy k's output surface (same layout)
        for (int k = 0; k < 3; k++) [b bindSurface:[a outputSurface:0 procedure:A[k]] isOutput:NO index:1 procedure:P[k]];
        setup = 1;
    }
    _Float16 *KT = [a inputPtr:1 procedure:0], *VT = [a inputPtr:2 procedure:0];
    size_t xs = C_ * H_ * 2, cs = C_ * HD_ * 2, qsz = NH_ * C_ * HD_ * 2;
    NSError *e = nil;
    double t0 = now_us();
    if (mode < 2) {
        for (int c = 0; c < n; c++) {
            memcpy([b inputPtr:0 procedure:0], x + (size_t)c * C_ * H_, xs);
            memcpy([b inputPtr:1 procedure:0], cosb + (size_t)c * C_ * HD_, cs);
            memcpy([b inputPtr:2 procedure:0], sinb + (size_t)c * C_ * HD_, cs);
            if (![b eval:0 error:&e]) { NSLog(@"%@", e); return -1; }
            int nr = MIN(C_, kvRows - c * C_);
            _Float16 *ok = [b outputPtr:0 procedure:0], *ov = [b outputPtr:1 procedure:0];
            for (int h = 0; h < NH_ && nr > 0; h++) {
                memcpy(KT + ((size_t)h * T + k0 + c * C_) * HD_, ok + (size_t)h * C_ * HD_, nr * HD_ * 2);
                memcpy(VT + ((size_t)h * T + k0 + c * C_) * HD_, ov + (size_t)h * C_ * HD_, nr * HD_ * 2);
            }
            memcpy(qs + (size_t)c * NH_ * C_ * HD_, [b outputPtr:2 procedure:0], qsz);
        }
        for (int c = 0; c < n; c++) {
            memcpy([a inputPtr:0 procedure:0], qs + (size_t)c * NH_ * C_ * HD_, qsz);
            if (![a eval:0 error:&e]) { NSLog(@"%@", e); return -1; }
            memcpy([b inputPtr:0 procedure:1], x + (size_t)c * C_ * H_, xs);
            if (mode == 0) memcpy([b inputPtr:1 procedure:1], [a outputPtr:0 procedure:0], xs);
            if (![b eval:1 error:&e]) { NSLog(@"%@", e); return -1; }
            memcpy(x + (size_t)c * C_ * H_, [b outputPtr:0 procedure:1], xs);
        }
    } else {
        // phase 1: qkv, double-buffered; the CPU consumes chunk c-1 while the ANE runs chunk c
        void (^consumeQKV)(int) = ^(int c) {
            int q = Q[c & 1];
            int nr = MIN(C_, kvRows - c * C_);
            _Float16 *ok = [b outputPtr:0 procedure:q], *ov = [b outputPtr:1 procedure:q];
            for (int h = 0; h < NH_ && nr > 0; h++) {
                memcpy(KT + ((size_t)h * T + k0 + c * C_) * HD_, ok + (size_t)h * C_ * HD_, nr * HD_ * 2);
                memcpy(VT + ((size_t)h * T + k0 + c * C_) * HD_, ov + (size_t)h * C_ * HD_, nr * HD_ * 2);
            }
            memcpy(qs + (size_t)c * NH_ * C_ * HD_, [b outputPtr:2 procedure:q], qsz);
        };
        for (int c = 0; c < n; c++) {
            int q = Q[c & 1];
            memcpy([b inputPtr:0 procedure:q], x + (size_t)c * C_ * H_, xs);
            memcpy([b inputPtr:1 procedure:q], cosb + (size_t)c * C_ * HD_, cs);
            memcpy([b inputPtr:2 procedure:q], sinb + (size_t)c * C_ * HD_, cs);
            if (![b submit:q error:&e]) { NSLog(@"%@", e); return -1; }
            if (c > 0) { if (![b wait:Q[(c - 1) & 1] error:&e]) { NSLog(@"%@", e); return -1; } consumeQKV(c - 1); }
        }
        if (![b wait:Q[(n - 1) & 1] error:&e]) return -1;
        consumeQKV(n - 1);
        if (mode == 2) {
        // phase 2: attn(c) and post(c) queued back-to-back (post reads attn's output surface directly) - UNSAFE:
        // the ANE starts reading the next request's inputs before the previous request has finished writing.
        for (int c = 0; c < n; c++) {
            int i = c % 3;
            memcpy([a inputPtr:0 procedure:A[i]], qs + (size_t)c * NH_ * C_ * HD_, qsz);
            memcpy([b inputPtr:0 procedure:P[i]], x + (size_t)c * C_ * H_, xs);
            if (![a submit:A[i] error:&e] || ![b submit:P[i] error:&e]) { NSLog(@"%@", e); return -1; }
            if (c > 0) {
                int j = (c - 1) % 3;
                if (![a wait:A[j] error:&e] || ![b wait:P[j] error:&e]) { NSLog(@"%@", e); return -1; }
                memcpy(x + (size_t)(c - 1) * C_ * H_, [b outputPtr:0 procedure:P[j]], xs);
            }
        }
        int j = (n - 1) % 3;
        if (![a wait:A[j] error:&e] || ![b wait:P[j] error:&e]) return -1;
        memcpy(x + (size_t)(n - 1) * C_ * H_, [b outputPtr:0 procedure:P[j]], xs);
        } else if (mode == 3) {
            // phase 2 synchronous (zero-copy b_o)
            for (int c = 0; c < n; c++) {
                memcpy([a inputPtr:0 procedure:A[0]], qs + (size_t)c * NH_ * C_ * HD_, qsz);
                if (![a eval:A[0] error:&e]) return -1;
                memcpy([b inputPtr:0 procedure:P[0]], x + (size_t)c * C_ * H_, xs);
                if (![b eval:P[0] error:&e]) return -1;
                memcpy(x + (size_t)c * C_ * H_, [b outputPtr:0 procedure:P[0]], xs);
            }
        } else {
            // phase 2 host-fenced pipeline: a request is submitted only after every request it reads from (RAW) or
            // whose inputs it overwrites (WAR) has completed, while one independent request is always queued ahead.
            // Order on the ANE: A0 A1 P0 A2 P1 A3 P2 ...  (attention / post copies triple-buffered).
            #define SUBMIT_A(c) do { int _i = (c) % 3; memcpy([a inputPtr:0 procedure:A[_i]], qs + (size_t)(c) * NH_ * C_ * HD_, qsz); \
                if (![a submit:A[_i] error:&e]) { NSLog(@"%@", e); return -1; } } while (0)
            SUBMIT_A(0);
            if (n > 1) SUBMIT_A(1);
            for (int c = 0; c < n; c++) {
                int i = c % 3;
                if (![a wait:A[i] error:&e]) return -1;                       // RAW: post(c) reads attn(c)
                memcpy([b inputPtr:0 procedure:P[i]], x + (size_t)c * C_ * H_, xs);
                if (![b submit:P[i] error:&e]) return -1;
                if (c > 0) {
                    int j = (c - 1) % 3;
                    if (![b wait:P[j] error:&e]) return -1;                   // WAR: attn(c+2) overwrites post(c-1)'s b_o
                    memcpy(x + (size_t)(c - 1) * C_ * H_, [b outputPtr:0 procedure:P[j]], xs);
                }
                if (c + 2 < n) SUBMIT_A(c + 2);
            }
            int j = (n - 1) % 3;
            if (![b wait:P[j] error:&e]) return -1;
            memcpy(x + (size_t)(n - 1) * C_ * H_, [b outputPtr:0 procedure:P[j]], xs);
        }
    }
    double t = now_us() - t0;
    free(qs);
    return t / 1e3;
}

static void compare(const char *tag, const _Float16 *ref, const _Float16 *y, size_t n) {
    double dot = 0, na = 0, nb = 0, mx = 0; size_t diff = 0;
    for (size_t i = 0; i < n; i++) {
        double p = ref[i], q = y[i];
        dot += p * q; na += p * p; nb += q * q;
        if (fabs(p - q) > mx) mx = fabs(p - q);
        if (*(uint16_t *)&ref[i] != *(uint16_t *)&y[i]) diff++;
    }
    printf("  %-28s cos %.7f  max|d| %.4g  differing values %zu / %zu\n", tag, dot / sqrt(na * nb + 1e-30), mx, diff, n);
}

static void pipeBench(NSString *pack, int reps) {
    int n = 24, T = 3140, k0 = 80, kvRows = 3060;
    ANEProgram *b = blockProgram(pack, @"dit_b00");
    ANEProgram *a = attnProgram(128, T);
    if (!a || !b) return;
    size_t nx = (size_t)n * C_ * H_;
    _Float16 *x0 = malloc(nx * 2), *cb = malloc((size_t)n * C_ * HD_ * 2), *sb = malloc((size_t)n * C_ * HD_ * 2);
    _Float16 *ref = malloc(nx * 2), *y = malloc(nx * 2);
    srand48(1);
    for (size_t i = 0; i < nx; i++) x0[i] = (_Float16)(drand48() * 2 - 1);
    for (size_t i = 0; i < (size_t)n * C_ * HD_; i++) { double ang = drand48() * 6.283; cb[i] = (_Float16)cos(ang); sb[i] = (_Float16)sin(ang); }
    // modulation inputs (shift/scale/gates) of p1_post / p0_qkv: small random values
    for (int pi = 0; pi < 2; pi++) {
        int first = pi == 0 ? 3 : 2, cnt = pi == 0 ? 4 : 5;
        for (int i = first; i < cnt; i++) {
            _Float16 *m = [b inputPtr:i procedure:pi];
            for (int k = 0; k < H_; k++) m[k] = (_Float16)(0.1 * (drand48() * 2 - 1));
        }
    }
    // text K/V rows (0..k0) of the attention inputs: random, fixed
    _Float16 *KT = [a inputPtr:1 procedure:0], *VT = [a inputPtr:2 procedure:0];
    for (int h = 0; h < NH_; h++) for (int r = 0; r < k0; r++) for (int d = 0; d < HD_; d++) {
        KT[((size_t)h * T + r) * HD_ + d] = (_Float16)(drand48() * 2 - 1); VT[((size_t)h * T + r) * HD_ + d] = (_Float16)(drand48() * 2 - 1);
    }
    const char *names[] = {"sync (engine today)", "sync + zero-copy b_o", "pipelined, attn+post b2b", "pipelined qkv only",
                           "pipelined, host-fenced"};
    double best[5] = {1e9, 1e9, 1e9, 1e9, 1e9}, all[5][64]; int na = 0;
    BOOL ok = YES;
    runBlock(b, a, 0, n, T, k0, kvRows, x0, cb, sb, ref, &ok);  // warm-up + reference
    for (int r = 0; r < reps; r++) {
        for (int m = 0; m < 5; m++) {
            double t = runBlock(b, a, m, n, T, k0, kvRows, x0, cb, sb, y, &ok);
            if (t > 0 && t < best[m]) best[m] = t;
            if (r < 64) all[m][r] = t;
            if (r == reps - 1 || r == 0) { char tg[64]; snprintf(tg, 64, "%s r%d", names[m], r); compare(tg, ref, y, nx); }
        }
    }
    na = reps < 64 ? reps : 64;
    double med[5];
    for (int m = 0; m < 5; m++) { qsort(all[m], na, sizeof(double), cmpd); med[m] = all[m][na / 2]; }
    for (int m = 0; m < 5; m++)
        printf("  %-28s min %7.1f  med %7.1f ms/block -> x32 = %.3f s/step (min %+.1f / med %+.1f ms/block vs sync)\n",
               names[m], best[m], med[m], med[m] * 32 / 1e3, best[m] - best[0], med[m] - med[0]);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *mode = argc > 1 ? argv[1] : "tiny";
        NSString *pack = argc > 2 ? @(argv[2]) : @"/Volumes/Transcend/Developer/qwen-image-ane/models/ane_phone/dit_lut4";
        BOOL full = !getenv("DB_QUICK");
        if (!strcmp(mode, "tiny") || !strcmp(mode, "all")) {
            ANEProgram *t = tinyProgram(64, 64);
            if (t) benchProc("tiny add 1x64x1x64", t, 0, 500, full);
            ANEProgram *t2 = tinyProgram(256, 1024);
            if (t2) benchProc("add 1x256x1x1024 (512 KB io)", t2, 0, 300, NO);
        }
        if (!strcmp(mode, "pipe")) pipeBench(pack, getenv("DB_REPS") ? atoi(getenv("DB_REPS")) : 3);
        if (!strcmp(mode, "block") || !strcmp(mode, "all")) {
            ANEProgram *b = blockProgram(pack, @"dit_b00");
            ANEProgram *a = attnProgram(128, 3140);
            if (b) { benchProc("dit_b00 p0_qkv", b, 0, 40, full); benchProc("dit_b00 p1_post", b, 1, 40, full); }
            if (a) benchProc("attn C128 T3140", a, 0, 40, full);
        }
    }
    return 0;
}
