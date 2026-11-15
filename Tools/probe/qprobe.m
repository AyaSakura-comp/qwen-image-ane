// qprobe.m — ANE roofline probe for Qwen-Image-2.1 DiT-shaped work (hidden 4096, MLP 12288, 32 heads x 128).
// Build: make. Run: ./qprobe ffn|conv|sdpa|block [S...]
#import <Foundation/Foundation.h>
#import "ane_rt.h"
#include <mach/mach_time.h>
#include <math.h>

static double now_ms(void) {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e6;
}
static uint32_t rng = 12345;
static float frand(void) { rng = rng * 1664525u + 1013904223u; return ((rng >> 8) & 0xFFFF) / 65535.0f * 2.f - 1.f; }
static NSString *HDR = @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3500.14.1\"}, {\"coremlc-version\", \"3500.32.1\"}})]\n{\n";
static NSString *BLOB(uint64_t off) { return [NSString stringWithFormat:@"BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu))", off]; }
static int gBits = 4, gGroup = 8;

// LUT weight [N, K] (or [N, K, 1, 1] for conv) with random palette.
static void emitLUT(NSMutableString *m, ANEBlobBuilder *b, NSString *name, int N, int K, BOOL conv) {
    int E = 1 << gBits;
    void *pi = NULL, *pl = NULL;
    size_t ib = (size_t)N * K * gBits / 8;
    uint32_t code = gBits == 4 ? 11 : (gBits == 8 ? 3 : (gBits == 6 ? 13 : (gBits == 3 ? 12 : 10)));
    uint64_t offI = [b appendZeroed:ib dtype:code payload:&pi];
    uint8_t *ip = pi; for (size_t i = 0; i < ib; i++) { rng = rng * 1664525u + 1013904223u; ip[i] = rng >> 24; }
    uint64_t offL = [b appendZeroed:(size_t)(N / gGroup) * E * 2 dtype:1 payload:&pl];
    _Float16 *lut = pl;
    for (int g = 0; g < N / gGroup; g++) for (int e = 0; e < E; e++) lut[g * E + e] = (_Float16)((e - (E - 1) / 2.f) / E * 0.04f);
    if (conv) {
        [m appendFormat:@"        tensor<fp16, [%d, %d, 1, 1]> %@ = constexpr_lut_to_dense(indices = tensor<uint%d, [%d, %d, 1, 1]>(%@), lut = tensor<fp16, [%d, 1, 1, 1, %d, 1]>(%@))[name = string(\"%@\")];\n",
            N, K, name, gBits, N, K, BLOB(offI), N / gGroup, E, BLOB(offL), name];
    } else {
        [m appendFormat:@"        tensor<fp16, [%d, %d]> %@ = constexpr_lut_to_dense(indices = tensor<uint%d, [%d, %d]>(%@), lut = tensor<fp16, [%d, 1, %d, 1]>(%@))[name = string(\"%@\")];\n",
            N, K, name, gBits, N, K, BLOB(offI), N / gGroup, E, BLOB(offL), name];
    }
}

static void bench(NSString *tag, NSString *mil, NSData *w, NSArray *ins, NSArray *outs, double flops, double wbytes) {
    NSError *err = nil;
    double t0 = now_ms();
    ANEProgram *p = [ANEProgram compileMIL:mil weights:w procedures:@[@{@"in": ins, @"out": outs}] error:&err];
    double tc = now_ms() - t0;
    if (!p) { printf("%-28s COMPILE FAIL (%.1fs): %s\n", tag.UTF8String, tc / 1000, err.description.UTF8String); return; }
    for (NSUInteger i = 0; i < ins.count; i++) {
        _Float16 *x = [p inputPtr:(int)i procedure:0];
        size_t n = [ins[i] unsignedLongValue] / 2;
        for (size_t j = 0; j < n; j++) x[j] = (_Float16)(frand() * 0.5f);
    }
    if (![p eval:0 error:&err]) { printf("%-28s EVAL FAIL: %s\n", tag.UTF8String, err.description.UTF8String); return; }
    for (int i = 0; i < 2; i++) [p eval:0 error:nil];
    int it = 5;
    double t1 = now_ms();
    for (int i = 0; i < it; i++) [p eval:0 error:nil];
    double ms = (now_ms() - t1) / it;
    _Float16 *y = [p outputPtr:0 procedure:0];
    printf("%-28s %8.2f ms  %6.2f TFLOPS  %6.1f GB/s  (compile+load %.1fs, cached %d)  y0=%g\n", tag.UTF8String, ms,
           flops / (ms / 1000) / 1e12, wbytes / (ms / 1000) / 1e9, tc / 1000, p.loadedFromCache, (float)y[0]);
}

static void testFFN(int S, BOOL conv) {
    const int H = 4096, F = 12288;
    ANEBlobBuilder *b = [ANEBlobBuilder new];
    NSMutableString *m = [NSMutableString stringWithString:HDR];
    if (!conv) {
        [m appendFormat:@"    func main<ios18>(tensor<fp16, [1, %d, %d]> x) {\n", S, H];
        emitLUT(m, b, @"Wg", F, H, NO); emitLUT(m, b, @"Wu", F, H, NO); emitLUT(m, b, @"Wd", H, F, NO);
        [m appendFormat:@"        tensor<fp16, [1, %d, %d]> g = linear(weight = Wg, x = x)[name = string(\"g\")];\n", S, F];
        [m appendFormat:@"        tensor<fp16, [1, %d, %d]> u = linear(weight = Wu, x = x)[name = string(\"u\")];\n", S, F];
        [m appendFormat:@"        tensor<fp16, [1, %d, %d]> a = silu(x = g)[name = string(\"a\")];\n", S, F];
        [m appendFormat:@"        tensor<fp16, [1, %d, %d]> h = mul(x = a, y = u)[name = string(\"h\")];\n", S, F];
        [m appendFormat:@"        tensor<fp16, [1, %d, %d]> y = linear(weight = Wd, x = h)[name = string(\"y\")];\n    } -> (y);\n}\n", S, H];
    } else {
        [m appendFormat:@"    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n", H, S];
        emitLUT(m, b, @"Wg", F, H, YES); emitLUT(m, b, @"Wu", F, H, YES); emitLUT(m, b, @"Wd", H, F, YES);
        [m appendString:@"        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
                        "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
                        "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
                        "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
                        "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"];
        [m appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> g = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wg, x = x)[name = string(\"g\")];\n", F, S];
        [m appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> u = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wu, x = x)[name = string(\"u\")];\n", F, S];
        [m appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> a = silu(x = g)[name = string(\"a\")];\n", F, S];
        [m appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> h = mul(x = a, y = u)[name = string(\"h\")];\n", F, S];
        [m appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> y = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wd, x = h)[name = string(\"y\")];\n    } -> (y);\n}\n", H, S];
    }
    double params = 3.0 * H * F;
    bench([NSString stringWithFormat:@"ffn %s lut%d S=%d", conv ? "conv" : "lin", gBits, S], m, [b finish], @[@(S * H * 2)], @[@(S * H * 2)], 2 * params * S, params * gBits / 8);
}

// SDPA: q [1,32,S,128], k,v [1,32,T,128] -> o [1,32,S,128]
static void testSDPA(int S, int T) {
    const int NH = 32, D = 128;
    NSMutableString *m = [NSMutableString stringWithString:HDR];
    [m appendFormat:@"    func main<ios18>(tensor<fp16, [1, %d, %d, %d]> a_q, tensor<fp16, [1, %d, %d, %d]> b_k, tensor<fp16, [1, %d, %d, %d]> c_v) {\n", NH, S, D, NH, T, D, NH, T, D];
    [m appendString:@"        bool bF = const()[name = string(\"bF\"), val = bool(false)];\n        bool bT = const()[name = string(\"bT\"), val = bool(true)];\n"
                    "        int32 ax = const()[name = string(\"ax\"), val = int32(-1)];\n"];
    [m appendFormat:@"        fp16 sc = const()[name = string(\"sc\"), val = fp16(%a)];\n", (double)(_Float16)(1.0 / sqrt(D))];
    [m appendFormat:@"        tensor<fp16, [1, %d, %d, %d]> qs = mul(x = a_q, y = sc)[name = string(\"qs\")];\n", NH, S, D];
    [m appendFormat:@"        tensor<fp16, [1, %d, %d, %d]> s = matmul(transpose_x = bF, transpose_y = bT, x = qs, y = b_k)[name = string(\"s\")];\n", NH, S, T];
    [m appendFormat:@"        tensor<fp16, [1, %d, %d, %d]> a = softmax(axis = ax, x = s)[name = string(\"a\")];\n", NH, S, T];
    [m appendFormat:@"        tensor<fp16, [1, %d, %d, %d]> o = matmul(transpose_x = bF, transpose_y = bF, x = a, y = c_v)[name = string(\"o\")];\n    } -> (o);\n}\n", NH, S, D];
    double fl = 4.0 * NH * S * T * D;
    bench([NSString stringWithFormat:@"sdpa S=%d T=%d", S, T], m, nil, @[@(NH * S * D * 2), @(NH * T * D * 2), @(NH * T * D * 2)], @[@(NH * S * D * 2)], fl, 0);
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (!ane_rt_available()) { printf("ANE unavailable\n"); return 1; }
        const char *mode = argc > 1 ? argv[1] : "ffn";
        if (getenv("BITS")) gBits = atoi(getenv("BITS"));
        if (getenv("GROUP")) gGroup = atoi(getenv("GROUP"));
        int Ss[8], nS = 0;
        for (int i = 2; i < argc && nS < 8; i++) Ss[nS++] = atoi(argv[i]);
        if (nS == 0) { Ss[0] = 256; Ss[1] = 1024; nS = 2; }
        for (int i = 0; i < nS; i++) {
            if (!strcmp(mode, "ffn")) testFFN(Ss[i], NO);
            else if (!strcmp(mode, "conv")) testFFN(Ss[i], YES);
            else if (!strcmp(mode, "sdpa")) testSDPA(Ss[i], Ss[i] + 256);
        }
    }
    return 0;
}
