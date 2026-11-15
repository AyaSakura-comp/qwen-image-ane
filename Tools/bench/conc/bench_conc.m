// bench_conc.m — concurrency / pipelining micro-benchmark of ONE DiT block at 720p (24 chunks of 128, T = 3140).
// Compares DiTRunner.layer's strictly serial schedule (memcpy in, eval, memcpy out) with:
//   probe : two threads submitting evals at the same time (does ANE throughput rise or do they serialise?)
//   zc    : zero-copy surface binding (per-chunk x / q surfaces, attention o_o == post b_o), K/V still copied
//   zcp   : zc + K/V copy on a helper thread overlapping the next qkv eval (double-buffered k/v outputs)
//   zc2   : zcp + attention / post submitted from two threads (two evals in flight)
// Outputs are compared with the serial baseline (bit-exact expected).
// Build: see Tools/bench/conc/build.sh.  Run under Tools/bench/ane_lock.sh.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#import <objc/message.h>
#import <mach/mach_time.h>
#import <pthread.h>
#import <math.h>
#import "ane_rt.h"

#define C_ 128
#define NH 32
#define HD 128
#define HID 4096
static int NC = 24, T = 3140, L0 = 80;  // chunks, keys, text rows (k0)

static double tbs;  // mach ticks -> seconds
static inline uint64_t now(void) { return mach_absolute_time(); }
static inline double ms(uint64_t d) { return d * tbs * 1e3; }

static Class gReq, gIO;
typedef struct { id model; NSArray *iIn, *iOut; int proc; } ProcH;

static ProcH proch(ANEProgram *p, int pi) {
    ProcH h; h.model = [p valueForKey:@"model"]; h.proc = pi;
    NSArray *procs = [p valueForKey:@"procs"];
    h.iIn = [procs[pi] valueForKey:@"iIn"]; h.iOut = [procs[pi] valueForKey:@"iOut"];
    return h;
}
static id mkreq(ProcH h, IOSurfaceRef *ins, int nin, IOSurfaceRef *outs, int nout) {
    NSMutableArray *wi = [NSMutableArray array], *wo = [NSMutableArray array];
    for (int i = 0; i < nin; i++) [wi addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(gIO, @selector(objectWithIOSurface:), ins[i])];
    for (int i = 0; i < nout; i++) [wo addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(gIO, @selector(objectWithIOSurface:), outs[i])];
    return ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(gReq,
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        wi, h.iIn, wo, h.iOut, nil, nil, @(h.proc));
}
static void ev(ProcH h, id req) {
    NSError *e = nil;
    BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(h.model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, req, &e);
    if (!ok) { fprintf(stderr, "eval failed: %s\n", e.description.UTF8String); exit(1); }
}
static void mapreq(ProcH h, id req) {
    NSError *e = nil;
    BOOL ok = ((BOOL(*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(h.model, @selector(mapIOSurfacesWithRequest:cacheInference:error:), req, YES, &e);
    if (!ok) fprintf(stderr, "map failed: %s\n", e.description.UTF8String);
}
static IOSurfaceRef surf(size_t bytes, void **ptr) { return ane_rt_make_surface(bytes, ptr); }
static void *base(IOSurfaceRef s) { return IOSurfaceGetBaseAddress(s); }

static uint32_t rs = 12345;
static float frand(void) { rs = rs * 1664525u + 1013904223u; return ((rs >> 8) / 16777216.0f) * 2 - 1; }
static void fill(_Float16 *p, size_t n, float scale, float off) { for (size_t i = 0; i < n; i++) p[i] = (_Float16)(off + scale * frand()); }

static ANEProgram *loadBlock(NSString *pack, NSString *name) {
    NSDictionary *man = [NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:[pack stringByAppendingPathComponent:@"manifest.json"]] options:0 error:nil];
    NSDictionary *e = man[@"programs"][name];
    NSString *mil = [NSString stringWithContentsOfFile:[pack stringByAppendingPathComponent:e[@"mil"]] encoding:NSUTF8StringEncoding error:nil];
    NSMutableArray *procs = [NSMutableArray array];
    for (NSDictionary *p in e[@"procs"]) {
        NSMutableArray *ins = [NSMutableArray array], *outs = [NSMutableArray array];
        for (NSArray *t in p[@"inputs"]) { size_t n = 2; for (NSNumber *d in t[1]) n *= d.unsignedLongValue; [ins addObject:@(n)]; }
        for (NSArray *t in p[@"outputs"]) { size_t n = 2; for (NSNumber *d in t[1]) n *= d.unsignedLongValue; [outs addObject:@(n)]; }
        [procs addObject:@{@"in": ins, @"out": outs}];
    }
    NSError *err = nil;
    ANEProgram *p = [ANEProgram compileMIL:mil weights:nil hashes:e[@"ane_hashes"] procedures:procs error:&err];
    if (!p) {
        NSData *w = [NSData dataWithContentsOfFile:[pack stringByAppendingPathComponent:e[@"bin"]] options:NSDataReadingMappedAlways error:nil];
        p = [ANEProgram compileMIL:mil weights:w procedures:procs error:&err];
    }
    if (!p) { fprintf(stderr, "load %s: %s\n", name.UTF8String, err.description.UTF8String); exit(1); }
    return p;
}

static ANEProgram *loadAttn(int variant) {
    NSString *mil = [NSString stringWithFormat:@"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3500.14.1\"}, {\"coremlc-version\", \"3500.32.1\"}})]\n{\n"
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
        "    } -> (o_o);\n}\n", C_, T, T, C_, C_, T, C_, T, C_, C_, C_];
    if (variant)  // same graph, different op name -> different hash -> a second, independent program instance
        mil = [mil stringByReplacingOccurrencesOfString:@"name = string(\"bF\")" withString:[NSString stringWithFormat:@"name = string(\"bF%d\")", variant]];
    NSArray *procs = @[@{@"in": @[@(NH * C_ * HD * 2), @(NH * T * HD * 2), @(NH * T * HD * 2)], @"out": @[@(C_ * HID * 2)]}];
    NSError *err = nil;
    ANEProgram *p = [ANEProgram compileMIL:mil weights:nil procedures:procs error:&err];
    if (!p) { fprintf(stderr, "attn: %s\n", err.description.UTF8String); exit(1); }
    return p;
}

// ---------------------------------------------------------------------------------------------------------------
static ANEProgram *blk, *att, *blk2, *att2;
static ProcH hq, hp, ha;
// host data
static _Float16 *x0, *xs, *cosH, *sinH, *kvText;  // x0: initial x [NC*C*H]; xs: serial result
static size_t XB = C_ * HID * 2, QB = NH * C_ * HD * 2;

static void checkLayouts(void) {
    for (int pi = 0; pi < 2; pi++) for (int io = 0; io < 2; io++) {
        NSArray *names = io ? [blk outputNames:pi] : [blk inputNames:pi];
        for (int i = 0; i < (int)names.count; i++) {
            NSDictionary *l = io ? [blk outputLayout:i procedure:pi] : [blk inputLayout:i procedure:pi];
            IOSurfaceRef s = io ? [blk outputSurface:i procedure:pi] : [blk inputSurface:i procedure:pi];
            printf("  blk p%d %s %-12s C%-5d H%-5d W%-5d rs%-6d ps%-8d alloc %zu\n", pi, io ? "out" : "in ", [names[i] UTF8String],
                   [l[@"Channels"] intValue], [l[@"Height"] intValue], [l[@"Width"] intValue], [l[@"RowStride"] intValue], [l[@"PlaneStride"] intValue], IOSurfaceGetAllocSize(s));
        }
    }
    for (int io = 0; io < 2; io++) {
        NSArray *names = io ? [att outputNames:0] : [att inputNames:0];
        for (int i = 0; i < (int)names.count; i++) {
            NSDictionary *l = io ? [att outputLayout:i procedure:0] : [att inputLayout:i procedure:0];
            IOSurfaceRef s = io ? [att outputSurface:i procedure:0] : [att inputSurface:i procedure:0];
            printf("  att    %s %-12s C%-5d H%-5d W%-5d rs%-6d ps%-8d alloc %zu\n", io ? "out" : "in ", [names[i] UTF8String],
                   [l[@"Channels"] intValue], [l[@"Height"] intValue], [l[@"Width"] intValue], [l[@"RowStride"] intValue], [l[@"PlaneStride"] intValue], IOSurfaceGetAllocSize(s));
        }
    }
}

// --- trace: per-eval start/end stamps
typedef struct { char kind; int c; uint64_t t0, t1; } Ev;
static Ev trace[8192]; static int ntrace; static pthread_mutex_t trmu = PTHREAD_MUTEX_INITIALIZER;
static void rec(char k, int c, uint64_t t0, uint64_t t1) { pthread_mutex_lock(&trmu); trace[ntrace++] = (Ev){k, c, t0, t1}; pthread_mutex_unlock(&trmu); }
static int cmpEv(const void *a, const void *b) { const Ev *x = a, *y = b; return x->t0 < y->t0 ? -1 : x->t0 > y->t0; }
static void summarize(const char *tag, uint64_t T0, uint64_t T1) {
    qsort(trace, ntrace, sizeof(Ev), cmpEv);
    double sum[3] = {0}; int cnt[3] = {0};
    // union of busy intervals (any eval in flight) -> idle = wall - union
    double busy = 0; uint64_t cs = 0, ce = 0;
    for (int i = 0; i < ntrace; i++) {
        int k = trace[i].kind == 'q' ? 0 : trace[i].kind == 'a' ? 1 : 2;
        sum[k] += ms(trace[i].t1 - trace[i].t0); cnt[k]++;
        if (i == 0 || trace[i].t0 > ce) { if (i) busy += ms(ce - cs); cs = trace[i].t0; ce = trace[i].t1; }
        else if (trace[i].t1 > ce) ce = trace[i].t1;
    }
    if (ntrace) busy += ms(ce - cs);
    double wall = ms(T1 - T0);
    if (getenv("GAPS")) {  // idle stretches (no eval in flight) longer than 0.3 ms
        uint64_t e = trace[0].t1; int last = 0;
        printf("         first eval starts %.2f ms after T0\n", ms(trace[0].t0 - T0));
        for (int i = 1; i < ntrace; i++) {
            if (trace[i].t0 > e && ms(trace[i].t0 - e) > 0.3)
                printf("         gap %.2f ms after %c%d, before %c%d\n", ms(trace[i].t0 - e), trace[last].kind, trace[last].c, trace[i].kind, trace[i].c);
            if (trace[i].t1 > e) { e = trace[i].t1; last = i; }
        }
    }
    printf("%-8s wall %7.1f ms | eval sums qkv %6.1f attn %6.1f post %6.1f (= %6.1f) | no-eval-in-flight %5.1f ms\n",
           tag, wall, sum[0], sum[1], sum[2], sum[0] + sum[1] + sum[2], wall - busy);
}

// ---------------------------------------------------------------------------------------------------------------
// S0: exact replica of DiTRunner.layer (image path, mask == nil)
static double runSerial(int verbose) {
    _Float16 *x = xs; memcpy(x, x0, (size_t)NC * XB);
    _Float16 *ax = [blk inputPtr:0 procedure:0], *dc = [blk inputPtr:1 procedure:0], *ds = [blk inputPtr:2 procedure:0];
    _Float16 *ok = [blk outputPtr:0 procedure:0], *ov = [blk outputPtr:1 procedure:0], *oq = [blk outputPtr:2 procedure:0];
    _Float16 *KT = [att inputPtr:1 procedure:0], *VT = [att inputPtr:2 procedure:0], *aq = [att inputPtr:0 procedure:0];
    _Float16 *oo = [att outputPtr:0 procedure:0];
    _Float16 *px = [blk inputPtr:0 procedure:1], *pb = [blk inputPtr:1 procedure:1], *pox = [blk outputPtr:0 procedure:1];
    for (int h = 0; h < NH; h++) { memcpy(KT + (size_t)h * T * HD, kvText + (size_t)h * L0 * HD, L0 * HD * 2);
                                   memcpy(VT + (size_t)h * T * HD, kvText + (size_t)(NH + h) * L0 * HD, L0 * HD * 2); }
    static _Float16 *qs; if (!qs) qs = malloc((size_t)NC * QB);
    int S = T - L0;
    ntrace = 0; uint64_t tcopy = 0;
    uint64_t T0 = now();
    NSError *e = nil;
    for (int c = 0; c < NC; c++) {
        uint64_t t0 = now();
        memcpy(ax, x + (size_t)c * C_ * HID, XB); memcpy(dc, cosH + (size_t)c * C_ * HD, C_ * HD * 2); memcpy(ds, sinH + (size_t)c * C_ * HD, C_ * HD * 2);
        uint64_t t1 = now(); tcopy += t1 - t0;
        [blk eval:0 error:&e];
        t0 = now(); rec('q', c, t1, t0);
        int nr = S - c * C_; if (nr > C_) nr = C_;
        if (nr > 0) for (int h = 0; h < NH; h++) {
            memcpy(KT + ((size_t)h * T + L0 + c * C_) * HD, ok + (size_t)h * C_ * HD, nr * HD * 2);
            memcpy(VT + ((size_t)h * T + L0 + c * C_) * HD, ov + (size_t)h * C_ * HD, nr * HD * 2);
        }
        memcpy(qs + (size_t)c * NH * C_ * HD, oq, QB);
        tcopy += now() - t0;
    }
    for (int c = 0; c < NC; c++) {
        uint64_t t0 = now();
        memcpy(aq, qs + (size_t)c * NH * C_ * HD, QB);
        uint64_t t1 = now(); tcopy += t1 - t0;
        [att eval:0 error:&e];
        t0 = now(); rec('a', c, t1, t0);
        memcpy(px, x + (size_t)c * C_ * HID, XB); memcpy(pb, oo, XB);
        t1 = now(); tcopy += t1 - t0;
        [blk eval:1 error:&e];
        t0 = now(); rec('p', c, t1, t0);
        memcpy(x + (size_t)c * C_ * HID, pox, XB);
        tcopy += now() - t0;
    }
    uint64_t T1 = now();
    if (verbose) { summarize("serial", T0, T1); printf("         cpu copies %.1f ms\n", ms(tcopy)); }
    return ms(T1 - T0);
}

// ---------------------------------------------------------------------------------------------------------------
// zero-copy surfaces
static IOSurfaceRef *xin, *xout, *qsf, *csf, *snf, kb[2], vb[2], osf[2], s1, g1, s2, g2, KS, VS;
static __strong id *rq, *ra[2], *rp[2];  // rq[c] (k/v -> buffer c%2), ra[c][o], rp[c][o]

static void setupZeroCopy(void) {
    void *p;
    xin = calloc(NC, sizeof(IOSurfaceRef)); xout = calloc(NC, sizeof(IOSurfaceRef)); qsf = calloc(NC, sizeof(IOSurfaceRef));
    csf = calloc(NC, sizeof(IOSurfaceRef)); snf = calloc(NC, sizeof(IOSurfaceRef));
    size_t csB = IOSurfaceGetAllocSize([blk inputSurface:1 procedure:0]);
    size_t xB = IOSurfaceGetAllocSize([blk inputSurface:0 procedure:0]);
    size_t qB = IOSurfaceGetAllocSize([blk outputSurface:2 procedure:0]);
    for (int c = 0; c < NC; c++) {
        xin[c] = surf(xB, &p); xout[c] = surf(xB, &p); qsf[c] = surf(qB, &p);
        csf[c] = surf(csB, &p); memcpy(p, cosH + (size_t)c * C_ * HD, C_ * HD * 2);
        snf[c] = surf(csB, &p); memcpy(p, sinH + (size_t)c * C_ * HD, C_ * HD * 2);
    }
    for (int i = 0; i < 2; i++) { kb[i] = surf(qB, &p); vb[i] = surf(qB, &p); osf[i] = surf(xB, &p); }
    s1 = [blk inputSurface:3 procedure:0]; g1 = [blk inputSurface:2 procedure:1]; s2 = [blk inputSurface:3 procedure:1]; g2 = [blk inputSurface:4 procedure:1];
    KS = [att inputSurface:1 procedure:0]; VS = [att inputSurface:2 procedure:0];
    rq = (__strong id *)calloc(NC, sizeof(id));
    for (int i = 0; i < 2; i++) { ra[i] = (__strong id *)calloc(NC, sizeof(id)); rp[i] = (__strong id *)calloc(NC, sizeof(id)); }
    for (int c = 0; c < NC; c++) {
        IOSurfaceRef qi[4] = {xin[c], csf[c], snf[c], s1}, qo[3] = {kb[c % 2], vb[c % 2], qsf[c]};
        rq[c] = mkreq(hq, qi, 4, qo, 3);
        for (int o = 0; o < 2; o++) {
            IOSurfaceRef ai[3] = {qsf[c], KS, VS}, ao[1] = {osf[o]};
            ra[o][c] = mkreq(ha, ai, 3, ao, 1);
            IOSurfaceRef pi_[5] = {xin[c], osf[o], g1, s2, g2}, po[1] = {xout[c]};
            rp[o][c] = mkreq(hp, pi_, 5, po, 1);
        }
    }
    if (getenv("MAP")) {
        for (int c = 0; c < NC; c++) { mapreq(hq, rq[c]); for (int o = 0; o < 2; o++) { mapreq(ha, ra[o][c]); mapreq(hp, rp[o][c]); } }
        printf("(surfaces pre-mapped with cacheInference)\n");
    }
}
static void zcReset(void) {
    for (int c = 0; c < NC; c++) memcpy(base(xin[c]), x0 + (size_t)c * C_ * HID, XB);
    _Float16 *KT = base(KS), *VT = base(VS);
    for (int h = 0; h < NH; h++) { memcpy(KT + (size_t)h * T * HD, kvText + (size_t)h * L0 * HD, L0 * HD * 2);
                                   memcpy(VT + (size_t)h * T * HD, kvText + (size_t)(NH + h) * L0 * HD, L0 * HD * 2); }
}
static void copyKV(int c) {
    int S = T - L0, nr = S - c * C_; if (nr > C_) nr = C_;
    _Float16 *KT = base(KS), *VT = base(VS), *ok = base(kb[c % 2]), *ov = base(vb[c % 2]);
    if (nr > 0) for (int h = 0; h < NH; h++) {
        memcpy(KT + ((size_t)h * T + L0 + c * C_) * HD, ok + (size_t)h * C_ * HD, nr * HD * 2);
        memcpy(VT + ((size_t)h * T + L0 + c * C_) * HD, ov + (size_t)h * C_ * HD, nr * HD * 2);
    }
}
static void zcCheck(const char *tag) {
    double dot = 0, na = 0, nb = 0, mx = 0; size_t neq = 0;
    for (int c = 0; c < NC; c++) {
        _Float16 *a = base(xout[c]), *b = xs + (size_t)c * C_ * HID;
        for (size_t i = 0; i < (size_t)C_ * HID; i++) {
            double u = a[i], v = b[i]; dot += u * v; na += u * u; nb += v * v;
            double d = fabs(u - v); if (d > mx) mx = d; if (a[i] != b[i]) neq++;
        }
    }
    printf("         check %s vs serial: cos %.7f max|d| %.3g, %zu/%zu values differ\n", tag, dot / sqrt(na * nb), mx, neq, (size_t)NC * C_ * HID);
}

// zc: single thread, no x/q/o copies; K/V copied inline
static double runZC(int verbose) {
    zcReset(); ntrace = 0;
    uint64_t T0 = now(), tcopy = 0;
    for (int c = 0; c < NC; c++) {
        uint64_t t0 = now(); ev(hq, rq[c]); uint64_t t1 = now(); rec('q', c, t0, t1);
        copyKV(c); tcopy += now() - t1;
    }
    for (int c = 0; c < NC; c++) {
        uint64_t t0 = now(); ev(ha, ra[c % 2][c]); uint64_t t1 = now(); rec('a', c, t0, t1);
        ev(hp, rp[c % 2][c]); rec('p', c, t1, now());
    }
    uint64_t T1 = now();
    if (verbose) { summarize("zc", T0, T1); printf("         cpu copies %.1f ms\n", ms(tcopy)); zcCheck("zc"); }
    return ms(T1 - T0);
}

// zcp: K/V copy of chunk c on a helper queue while qkv c+1 runs (k/v outputs double-buffered)
static double runZCP(int verbose) {
    zcReset(); ntrace = 0;
    dispatch_queue_t cq = dispatch_queue_create("kvcopy", DISPATCH_QUEUE_SERIAL);
    dispatch_semaphore_t d0 = dispatch_semaphore_create(0), d1 = dispatch_semaphore_create(0);  // created at 0: libdispatch traps if freed below its initial value
    dispatch_semaphore_signal(d0); dispatch_semaphore_signal(d1);
    uint64_t T0 = now();
    for (int c = 0; c < NC; c++) {
        dispatch_semaphore_wait(c % 2 ? d1 : d0, DISPATCH_TIME_FOREVER);  // copy of chunk c-2 finished with kb[c%2]
        uint64_t t0 = now(); ev(hq, rq[c]); rec('q', c, t0, now());
        dispatch_async(cq, ^{ copyKV(c); dispatch_semaphore_signal(c % 2 ? d1 : d0); });
    }
    dispatch_semaphore_wait(d0, DISPATCH_TIME_FOREVER); dispatch_semaphore_wait(d1, DISPATCH_TIME_FOREVER);
    for (int c = 0; c < NC; c++) {
        uint64_t t0 = now(); ev(ha, ra[c % 2][c]); uint64_t t1 = now(); rec('a', c, t0, t1);
        ev(hp, rp[c % 2][c]); rec('p', c, t1, now());
    }
    uint64_t T1 = now();
    if (verbose) { summarize("zcp", T0, T1); zcCheck("zcp"); }
    return ms(T1 - T0);
}

// zc2: zcp + attention on one thread, post on another: attn c+1 is queued while post c runs (o double-buffered)
static double runZC2(int verbose) {
    zcReset(); ntrace = 0;
    dispatch_queue_t cq = dispatch_queue_create("kvcopy", DISPATCH_QUEUE_SERIAL);
    dispatch_semaphore_t d0 = dispatch_semaphore_create(0), d1 = dispatch_semaphore_create(0);  // created at 0: libdispatch traps if freed below its initial value
    dispatch_semaphore_signal(d0); dispatch_semaphore_signal(d1);
    uint64_t T0 = now();
    for (int c = 0; c < NC; c++) {
        dispatch_semaphore_wait(c % 2 ? d1 : d0, DISPATCH_TIME_FOREVER);
        uint64_t t0 = now(); ev(hq, rq[c]); rec('q', c, t0, now());
        dispatch_async(cq, ^{ copyKV(c); dispatch_semaphore_signal(c % 2 ? d1 : d0); });
    }
    dispatch_semaphore_wait(d0, DISPATCH_TIME_FOREVER); dispatch_semaphore_wait(d1, DISPATCH_TIME_FOREVER);
    dispatch_semaphore_t f0 = dispatch_semaphore_create(0), f1 = dispatch_semaphore_create(0);
    dispatch_semaphore_signal(f0); dispatch_semaphore_signal(f1);
    dispatch_semaphore_t oFull = dispatch_semaphore_create(0);
    dispatch_group_t g = dispatch_group_create();
    dispatch_group_async(g, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
        for (int c = 0; c < NC; c++) {
            dispatch_semaphore_wait(oFull, DISPATCH_TIME_FOREVER);
            uint64_t t0 = now(); ev(hp, rp[c % 2][c]); rec('p', c, t0, now());
            dispatch_semaphore_signal(c % 2 ? f1 : f0);
        }
    });
    for (int c = 0; c < NC; c++) {
        dispatch_semaphore_wait(c % 2 ? f1 : f0, DISPATCH_TIME_FOREVER);
        uint64_t t0 = now(); ev(ha, ra[c % 2][c]); rec('a', c, t0, now());
        dispatch_semaphore_signal(oFull);
    }
    dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
    uint64_t T1 = now();
    if (verbose) { summarize("zc2", T0, T1); zcCheck("zc2"); }
    return ms(T1 - T0);
}


// ---------------------------------------------------------------------------------------------------------------
// chain: NB consecutive blocks (programs dit_b00 / dit_b01 alternating, as distinct programs would be in the
// engine) with cross-block pipelining. Block b uses parity p = b % 2 for its program, its x surface set
// (reads X[p], writes X[1-p]) and its attention K/V surface set. Four threads, synchronised by progress counters:
//   Q: qkv(b,c)  needs post(b-1,c)            -> q[c], kb/vb[c%2]
//   K: K/V copy  needs qkv(b,c), attn(b-2,*)  -> KV set p (text rows at c == 0)
//   A: attn(b,c) needs all K/V of b, post(b,c-2) (o[c%2] free)
//   P: post(b,c) needs attn(b,c)
static int NB = 8;
static IOSurfaceRef X[2][64], KSs[2], VSs[2];
static __strong id rqB[2][64], raB[2][64], rpB[2][64];
static ProcH hqB[2], hpB[2];
static pthread_mutex_t cmu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t ccv = PTHREAD_COND_INITIALIZER;
static volatile long nQ, nK, nA, nP;
static int SPIN = 1;
static inline void waitc(volatile long *ctr, long v) {
    if (*ctr >= v) return;
    if (SPIN) { uint64_t t0 = now(); while (*ctr < v && ms(now() - t0) < 1.0) __asm__ volatile("yield"); if (*ctr >= v) return; }
    pthread_mutex_lock(&cmu); while (*ctr < v) pthread_cond_wait(&ccv, &cmu); pthread_mutex_unlock(&cmu); }
static inline void inc(volatile long *ctr) { pthread_mutex_lock(&cmu); (*ctr)++; pthread_cond_broadcast(&ccv); pthread_mutex_unlock(&cmu); }

static void setupChain(void) {
    void *p; size_t xB = IOSurfaceGetAllocSize(xin[0]);
    size_t kvB = IOSurfaceGetAllocSize(KS);
    for (int q = 0; q < 2; q++) for (int c = 0; c < NC; c++) X[q][c] = surf(xB, &p);
    KSs[0] = KS; VSs[0] = VS; KSs[1] = surf(kvB, &p); VSs[1] = surf(kvB, &p);
    ANEProgram *bp[2] = {blk, blk2};
    for (int q = 0; q < 2; q++) {
        hqB[q] = proch(bp[q], 0); hpB[q] = proch(bp[q], 1);
        IOSurfaceRef ms1 = [bp[q] inputSurface:3 procedure:0], mg1 = [bp[q] inputSurface:2 procedure:1],
                     ms2 = [bp[q] inputSurface:3 procedure:1], mg2 = [bp[q] inputSurface:4 procedure:1];
        for (int c = 0; c < NC; c++) {
            IOSurfaceRef qi[4] = {X[q][c], csf[c], snf[c], ms1}, qo[3] = {kb[c % 2], vb[c % 2], qsf[c]};
            rqB[q][c] = mkreq(hqB[q], qi, 4, qo, 3);
            IOSurfaceRef ai[3] = {qsf[c], KSs[q], VSs[q]}, ao[1] = {osf[c % 2]};
            raB[q][c] = mkreq(ha, ai, 3, ao, 1);
            IOSurfaceRef pi_[5] = {X[q][c], osf[c % 2], mg1, ms2, mg2}, po[1] = {X[1 - q][c]};
            rpB[q][c] = mkreq(hpB[q], pi_, 5, po, 1);
        }
    }
}
static void chainCopy(int b, int c) {
    int q = b % 2, S = T - L0, nr = S - c * C_; if (nr > C_) nr = C_;
    _Float16 *KT = base(KSs[q]), *VT = base(VSs[q]), *ok = base(kb[c % 2]), *ov = base(vb[c % 2]);
    if (c == 0) for (int h = 0; h < NH; h++) {  // this block's text K/V rows
        memcpy(KT + (size_t)h * T * HD, kvText + (size_t)h * L0 * HD, L0 * HD * 2);
        memcpy(VT + (size_t)h * T * HD, kvText + (size_t)(NH + h) * L0 * HD, L0 * HD * 2);
    }
    if (nr > 0) for (int h = 0; h < NH; h++) {
        memcpy(KT + ((size_t)h * T + L0 + c * C_) * HD, ok + (size_t)h * C_ * HD, nr * HD * 2);
        memcpy(VT + ((size_t)h * T + L0 + c * C_) * HD, ov + (size_t)h * C_ * HD, nr * HD * 2);
    }
}
static void chainReset(void) { for (int c = 0; c < NC; c++) memcpy(base(X[0][c]), x0 + (size_t)c * C_ * HID, XB); }
static _Float16 *chainRef;
static void chainSave(void) {  // result of NB blocks lives in X[NB % 2]
    if (!chainRef) chainRef = malloc((size_t)NC * XB);
    for (int c = 0; c < NC; c++) memcpy(chainRef + (size_t)c * C_ * HID, base(X[NB % 2][c]), XB);
}
static void chainCheck(const char *tag) {
    double dot = 0, na = 0, nb = 0, mx = 0; size_t neq = 0;
    for (int c = 0; c < NC; c++) {
        _Float16 *a = base(X[NB % 2][c]), *b = chainRef + (size_t)c * C_ * HID;
        for (size_t i = 0; i < (size_t)C_ * HID; i++) {
            double u = a[i], v = b[i]; dot += u * v; na += u * u; nb += v * v;
            double d = fabs(u - v); if (d > mx) mx = d; if (a[i] != b[i]) neq++;
        }
    }
    printf("         check %s vs serial chain: cos %.7f max|d| %.3g, %zu values differ\n", tag, dot / sqrt(na * nb), mx, neq);
}
// serial order (the DiTRunner schedule, zero-copy surfaces): reference + timing
static int HOSTCOPY = 0;  // 1: also move the x/cos/sin/q/o bytes DiTRunner.layer copies (to scratch: timing only)
static _Float16 *hx, *hq_;
static double runChainSerial(int verbose) {
    if (!hx) { hx = malloc((size_t)NC * XB); hq_ = malloc((size_t)NC * QB); memcpy(hx, x0, (size_t)NC * XB); }
    static void *sx, *sq, *so, *sc;  // scratch surfaces of the same sizes (timing emulation only, never read by the ANE)
    if (!sx) { void *p; surf(XB, &sx); surf(QB, &sq); surf(XB, &so); surf(C_ * HD * 2, &sc); (void)p; }
    chainReset(); ntrace = 0; uint64_t tcopy = 0, T0 = now();
    for (int b = 0; b < NB; b++) {
        int q = b % 2;
        for (int c = 0; c < NC; c++) {
            uint64_t t0 = now();
            if (HOSTCOPY) { memcpy(sx, hx + (size_t)c * C_ * HID, XB); memcpy(sc, cosH + (size_t)c * C_ * HD, C_ * HD * 2); memcpy(sc, sinH + (size_t)c * C_ * HD, C_ * HD * 2); }
            uint64_t t1 = now(); tcopy += t1 - t0;
            ev(hqB[q], rqB[q][c]); t0 = now(); rec('q', c, t1, t0);
            chainCopy(b, c);
            if (HOSTCOPY) memcpy(hq_ + (size_t)c * NH * C_ * HD, sq, QB);
            tcopy += now() - t0;
        }
        for (int c = 0; c < NC; c++) {
            uint64_t t0 = now();
            if (HOSTCOPY) memcpy(sq, hq_ + (size_t)c * NH * C_ * HD, QB);
            uint64_t t1 = now(); tcopy += t1 - t0;
            ev(ha, raB[q][c]); t0 = now(); rec('a', c, t1, t0);
            if (HOSTCOPY) { memcpy(sx, hx + (size_t)c * C_ * HID, XB); memcpy(sx, so, XB); }
            t1 = now(); tcopy += t1 - t0;
            ev(hpB[q], rpB[q][c]); t0 = now(); rec('p', c, t1, t0);
            if (HOSTCOPY) memcpy(hx + (size_t)c * C_ * HID, so, XB);
            tcopy += now() - t0;
        }
    }
    uint64_t T1 = now();
    if (verbose) { summarize("chainS", T0, T1); printf("         (%d blocks) cpu copies %.1f ms\n", NB, ms(tcopy)); }
    return ms(T1 - T0) / NB;
}
static double runChainPipe(int verbose) {
    chainReset(); ntrace = 0; nQ = nK = nA = nP = 0;
    long N = (long)NB * NC;
    dispatch_group_t g = dispatch_group_create();
    dispatch_queue_t gq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    uint64_t T0 = now();
    dispatch_group_async(g, gq, ^{  // Q
        for (long i = 0; i < N; i++) { int b = (int)(i / NC), c = (int)(i % NC);
            waitc(&nP, i - NC + 1);   // post(b-1, c) wrote X[b%2][c]; also attn(b-1,c) done reading q[c]
            waitc(&nK, i - 1);        // kb/vb[c%2] consumed by the copy of i-2
            uint64_t t0 = now(); ev(hqB[b % 2], rqB[b % 2][c]); rec('q', (int)i, t0, now()); inc(&nQ); }
    });
    dispatch_group_async(g, gq, ^{  // K
        for (long i = 0; i < N; i++) { int b = (int)(i / NC), c = (int)(i % NC);
            waitc(&nQ, i + 1); if (c == 0) waitc(&nA, (long)(b - 1) * NC);  // KV set b%2 free (attn of b-2 done)
            chainCopy(b, c); inc(&nK); }
    });
    dispatch_group_async(g, gq, ^{  // A
        for (long i = 0; i < N; i++) { int b = (int)(i / NC), c = (int)(i % NC);
            waitc(&nK, (long)(b + 1) * NC); waitc(&nP, i - 1);  // all K/V of b; o[c%2] free
            uint64_t t0 = now(); ev(ha, raB[b % 2][c]); rec('a', (int)i, t0, now()); inc(&nA); }
    });
    dispatch_group_async(g, gq, ^{  // P
        for (long i = 0; i < N; i++) { int b = (int)(i / NC), c = (int)(i % NC);
            waitc(&nA, i + 1);
            uint64_t t0 = now(); ev(hpB[b % 2], rpB[b % 2][c]); rec('p', (int)i, t0, now()); inc(&nP); }
    });
    dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
    uint64_t T1 = now();
    if (verbose) { summarize("chainP", T0, T1); chainCheck("chainP"); }
    return ms(T1 - T0) / NB;
}

// ---------------------------------------------------------------------------------------------------------------
// probes: N evals of A on thread 1 and N evals of B on thread 2 at the same time vs serial
static double timeLoop(ProcH h, id r, int n) { uint64_t t0 = now(); for (int i = 0; i < n; i++) ev(h, r); return ms(now() - t0); }
static void probePair(const char *tag, ProcH ha_, id ra_, ProcH hb_, id rb_, int n) {
    double best[3] = {1e9, 1e9, 1e9};
    for (int rep = 0; rep < 3; rep++) {
        double a = timeLoop(ha_, ra_, n), b = timeLoop(hb_, rb_, n);
        __block double ta = 0, tb = 0;
        dispatch_group_t g = dispatch_group_create();
        uint64_t t0 = now();
        dispatch_group_async(g, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{ ta = timeLoop(ha_, ra_, n); });
        dispatch_group_async(g, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{ tb = timeLoop(hb_, rb_, n); });
        dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
        double par = ms(now() - t0);
        if (a + b < best[0]) best[0] = a + b;
        if (par < best[1]) best[1] = par;
        if (a < best[2]) best[2] = a;
    }
    printf("probe %-22s serial %7.1f ms  two threads %7.1f ms  (%+.1f%%)  [A alone %.2f ms/eval]\n", tag, best[0], best[1],
           100 * (best[1] / best[0] - 1), best[2] / n);
}

// per-eval overhead: tiny program (1x64 add) to measure the bare round trip
static void probeOverhead(void) {
    NSString *mil = @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3500.14.1\"}, {\"coremlc-version\", \"3500.32.1\"}})]\n{\n"
        "    func main<ios18>(tensor<fp16, [1, 64, 1, 32]> a_x) {\n"
        "        fp16 one = const()[name = string(\"one\"), val = fp16(1)];\n"
        "        tensor<fp16, [1, 64, 1, 32]> o_y = add(x = a_x, y = one)[name = string(\"o_y\")];\n"
        "    } -> (o_y);\n}\n";
    NSError *err = nil;
    ANEProgram *p = [ANEProgram compileMIL:mil weights:nil procedures:@[@{@"in": @[@4096], @"out": @[@4096]}] error:&err];
    if (!p) { printf("tiny: %s\n", err.description.UTF8String); return; }
    ProcH h = proch(p, 0);
    id r = [[p valueForKey:@"procs"][0] valueForKey:@"request"];
    for (int i = 0; i < 50; i++) ev(h, r);
    double t = timeLoop(h, r, 500);
    printf("probe tiny-eval round trip: %.1f us/eval (serial)\n", t / 500 * 1e3);
    __block double ta = 0, tb = 0;
    dispatch_group_t g = dispatch_group_create();
    uint64_t t0 = now();
    // second request with own surfaces for the 2nd thread
    void *pp; IOSurfaceRef i2 = surf(4096, &pp), o2 = surf(4096, &pp);
    id r2 = mkreq(h, &i2, 1, &o2, 1);
    dispatch_group_async(g, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{ ta = timeLoop(h, r, 500); });
    dispatch_group_async(g, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{ tb = timeLoop(h, r2, 500); });
    dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
    printf("probe tiny-eval two threads: 1000 evals in %.1f ms = %.1f us/eval\n", ms(now() - t0), ms(now() - t0) / 1000 * 1e3);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, NULL, _IOLBF, 0); mach_timebase_info_data_t tb; mach_timebase_info(&tb); tbs = (double)tb.numer / tb.denom / 1e9;
        gReq = NSClassFromString(@"_ANERequest"); gIO = NSClassFromString(@"_ANEIOSurfaceObject");
        NSString *pack = @"/Volumes/Transcend/Developer/qwen-image-ane/models/ane_phone/dit_lut4";
        int reps = argc > 1 ? atoi(argv[1]) : 5;
        const char *mode = argc > 2 ? argv[2] : "all";
        if (!ane_rt_available()) { fprintf(stderr, "no ANE\n"); return 1; }
        blk = loadBlock(pack, @"dit_b00");
        att = loadAttn(0);
        gReq = NSClassFromString(@"_ANERequest"); gIO = NSClassFromString(@"_ANEIOSurfaceObject");
        hq = proch(blk, 0); hp = proch(blk, 1); ha = proch(att, 0);
        if (getenv("LAYOUTS")) checkLayouts();
        if (!strcmp(mode, "prep")) { loadAttn(1); loadAttn(2); printf("prepared\n"); return 0; }
        // inputs: x ~ U(-1,1)*2, rope tables in [-1,1], modulation near identity, text K/V
        x0 = malloc((size_t)NC * XB); xs = malloc((size_t)NC * XB);
        cosH = malloc((size_t)NC * C_ * HD * 2); sinH = malloc((size_t)NC * C_ * HD * 2);
        kvText = malloc((size_t)2 * NH * L0 * HD * 2);
        fill(x0, (size_t)NC * C_ * HID, 2.0f, 0); fill(kvText, (size_t)2 * NH * L0 * HD, 1.0f, 0);
        for (size_t i = 0; i < (size_t)NC * C_ * HD; i++) { float a = (i % 977) * 0.37f; cosH[i] = (_Float16)cosf(a); sinH[i] = (_Float16)sinf(a); }
        fill([blk inputPtr:3 procedure:0], HID, 0.1f, 1.0f);   // f_s1 = 1+s1
        fill([blk inputPtr:2 procedure:1], HID, 0.1f, 0.0f);   // g_g1
        fill([blk inputPtr:3 procedure:1], HID, 0.1f, 1.0f);   // h_s2
        fill([blk inputPtr:4 procedure:1], HID, 0.1f, 0.0f);   // i_g2
        setupZeroCopy();
        if (!strcmp(mode, "all") || !strcmp(mode, "probe")) {
            probeOverhead();
            id rqq = [[blk valueForKey:@"procs"][0] valueForKey:@"request"], rpp = [[blk valueForKey:@"procs"][1] valueForKey:@"request"];
            id raa = [[att valueForKey:@"procs"][0] valueForKey:@"request"];
            probePair("qkv || qkv (2 reqs)", hq, rq[0], hq, rq[1], 24);
            probePair("post || post (2 reqs)", hp, rp[0][0], hp, rp[1][1], 24);
            probePair("qkv || post (same prog)", hq, rqq, hp, rpp, 24);
            probePair("attn || post", ha, raa, hp, rpp, 24);
            probePair("attn || attn (2 reqs)", ha, ra[0][0], ha, ra[1][1], 24);
            probePair("attn || qkv", ha, raa, hq, rqq, 24);
            blk2 = loadBlock(pack, @"dit_b01"); att2 = loadAttn(1);
            ProcH hq2 = proch(blk2, 0), hp2 = proch(blk2, 1), ha2 = proch(att2, 0);
            id rq2 = [[blk2 valueForKey:@"procs"][0] valueForKey:@"request"], rp2 = [[blk2 valueForKey:@"procs"][1] valueForKey:@"request"];
            id ra2 = [[att2 valueForKey:@"procs"][0] valueForKey:@"request"];
            probePair("attnA || attnB (2 progs)", ha, raa, ha2, ra2, 24);
            probePair("post b00 || post b01", hp, rpp, hp2, rp2, 24);
            probePair("qkv b01 || post b00", hq2, rq2, hp, rpp, 24);
            probePair("qkv b00 || qkv b01", hq, rqq, hq2, rq2, 24);
            // three streams: attn || post b00 || qkv b01
            {
                double best = 1e9, bs = 1e9;
                for (int rep = 0; rep < 3; rep++) {
                    double s0 = timeLoop(ha, raa, 24) + timeLoop(hp, rpp, 24) + timeLoop(hq2, rq2, 24);
                    dispatch_group_t g = dispatch_group_create(); uint64_t t0 = now();
                    dispatch_queue_t gq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
                    dispatch_group_async(g, gq, ^{ timeLoop(ha, raa, 24); });
                    dispatch_group_async(g, gq, ^{ timeLoop(hp, rpp, 24); });
                    dispatch_group_async(g, gq, ^{ timeLoop(hq2, rq2, 24); });
                    dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
                    double par = ms(now() - t0); if (par < best) best = par; if (s0 < bs) bs = s0;
                }
                printf("probe attn||post||qkv(b01)   serial %7.1f ms  three threads %7.1f ms  (%+.1f%%)\n", bs, best, 100 * (best / bs - 1));
            }
            {
                double best = 1e9, bs = 1e9;
                for (int rep = 0; rep < 3; rep++) {
                    double s0 = timeLoop(ha, raa, 24) + timeLoop(ha2, ra2, 24) + timeLoop(hp, rpp, 24);
                    dispatch_group_t g = dispatch_group_create(); uint64_t t0 = now();
                    dispatch_queue_t gq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
                    dispatch_group_async(g, gq, ^{ timeLoop(ha, raa, 24); });
                    dispatch_group_async(g, gq, ^{ timeLoop(ha2, ra2, 24); });
                    dispatch_group_async(g, gq, ^{ timeLoop(hp, rpp, 24); });
                    dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
                    double par = ms(now() - t0); if (par < best) best = par; if (s0 < bs) bs = s0;
                }
                printf("probe attnA||attnB||post     serial %7.1f ms  three threads %7.1f ms  (%+.1f%%)\n", bs, best, 100 * (best / bs - 1));
            }
        }
        if (!strcmp(mode, "all") || !strcmp(mode, "chain")) {
            if (getenv("NB")) NB = atoi(getenv("NB"));
            if (!blk2) blk2 = loadBlock(pack, @"dit_b01");
            fill([blk2 inputPtr:3 procedure:0], HID, 0.1f, 1.0f); fill([blk2 inputPtr:2 procedure:1], HID, 0.1f, 0.0f);
            fill([blk2 inputPtr:3 procedure:1], HID, 0.1f, 1.0f); fill([blk2 inputPtr:4 procedure:1], HID, 0.1f, 0.0f);
            setupChain();
            runChainSerial(0); chainSave(); runChainPipe(0); chainCheck("warm-up chainP");
            double b0 = 1e9, b1 = 1e9, b2 = 1e9, b3 = 1e9;
            for (int r = 0; r < reps; r++) {
                int vb_ = r == reps - 1;
                HOSTCOPY = 1; if (vb_) printf("[serial order + DiTRunner host copies]\n");
                double v = runChainSerial(vb_); if (v < b2) b2 = v;
                HOSTCOPY = 0; if (vb_) printf("[serial order, zero-copy surfaces]\n");
                v = runChainSerial(vb_); if (v < b0) b0 = v;
                SPIN = 1; if (vb_) printf("[pipelined, spin-wait]\n");
                v = runChainPipe(vb_); if (v < b1) b1 = v;
                SPIN = 0; if (vb_) printf("[pipelined, condvar wait]\n");
                v = runChainPipe(vb_); if (v < b3) b3 = v;
            }
            printf("CHAIN BEST of %d (%d blocks), ms/block: serial+copies %.1f | serial zero-copy %.1f (%+.1f%%) | pipelined spin %.1f (%+.1f%%) | pipelined condvar %.1f (%+.1f%%)\n",
                   reps, NB, b2, b0, 100 * (b0 / b2 - 1), b1, 100 * (b1 / b2 - 1), b3, 100 * (b3 / b2 - 1));
            printf("  -> x32 s/step: %.2f / %.2f / %.2f / %.2f\n", b2 * 32e-3, b0 * 32e-3, b1 * 32e-3, b3 * 32e-3);
        }
        if (!strcmp(mode, "all") || !strcmp(mode, "block")) {
            runSerial(0); runZC(0); runZCP(0); runZC2(0);  // warm-up
            double b[4] = {1e9, 1e9, 1e9, 1e9};
            for (int r = 0; r < reps; r++) {
                double v;
                v = runSerial(r == reps - 1); if (v < b[0]) b[0] = v;
                v = runZC(r == reps - 1); if (v < b[1]) b[1] = v;
                v = runZCP(r == reps - 1); if (v < b[2]) b[2] = v;
                v = runZC2(r == reps - 1); if (v < b[3]) b[3] = v;
            }
            printf("BEST of %d: serial %.1f  zc %.1f  zcp %.1f  zc2 %.1f ms/block  -> x32: %.2f / %.2f / %.2f / %.2f s/step\n", reps,
                   b[0], b[1], b[2], b[3], b[0] * 32e-3, b[1] * 32e-3, b[2] * 32e-3, b[3] * 32e-3);
        }
    }
    return 0;
}
