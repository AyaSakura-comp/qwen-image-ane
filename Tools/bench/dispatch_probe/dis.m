#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <dlfcn.h>
// Mini decoder: prints calls (BL), and ADRP+ADD/LDR resolved addresses (selectors / cstrings / symbols).
#include <ptrauth.h>
static uint64_t adrpAdd(uint64_t a) {
    uint32_t *p = (uint32_t *)a;
    int64_t imm = ((int64_t)(((p[0] >> 5) & 0x7FFFF) << 2 | ((p[0] >> 29) & 3)) << 43) >> 43;
    return (a & ~0xFFFULL) + (imm << 12) + ((p[1] >> 10) & 0xFFF);
}
static const char *stubName(uint64_t a, char *buf) {
    uint32_t *p = (uint32_t *)a;
    if ((p[0] & 0x9F000000) != 0x90000000 || (p[1] & 0xFFC00000) != 0x91000000) return NULL;
    uint64_t x = adrpAdd(a);
    if ((p[0] & 31) == 1) { snprintf(buf, 256, "[msg %s]", (const char *)x); return buf; }
    if ((p[0] & 31) == 17 && p[2] == 0xf9400230) {
        void *v = ptrauth_strip(*(void **)x, ptrauth_key_asia);
        Dl_info di; if (dladdr(v, &di) && di.dli_sname) { snprintf(buf, 256, "%s", di.dli_sname); return buf; }
    }
    return NULL;
}
static const char *nameAt(uint64_t a, char *buf) {
    Dl_info di; if (dladdr((void *)a, &di) && di.dli_sname) { snprintf(buf, 256, "%s+%lld", di.dli_sname, (long long)(a - (uint64_t)di.dli_saddr)); return buf; }
    return NULL;
}
int main(int argc, char **argv) {
    dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    Class c = objc_getClass(argv[1]); BOOL meta = argv[2][0] == '+';
    Method m = class_getInstanceMethod(meta ? object_getClass(c) : c, sel_registerName(argv[2] + 1));
    uint32_t *f = (uint32_t *)method_getImplementation(m);
    Dl_info d0; dladdr(f, &d0);
    uint64_t regs[32] = {0};
    for (int i = 0; i < 1500; i++) {
        uint64_t pc = (uint64_t)(f + i); uint32_t w = f[i];
        Dl_info di; if (i > 0 && dladdr((void *)pc, &di) && di.dli_saddr == (void *)pc) break;
        char b[256];
        if ((w & 0xFC000000) == 0x94000000 || (w & 0xFC000000) == 0x14000000) {
            int64_t off = ((int64_t)(w << 6) >> 6) * 4; uint64_t t = pc + off;
            const char *n = stubName(t, b) ?: nameAt(t, b);
            if (!n || strncmp(n, d0.dli_sname ?: "", 20)) { if (n) printf("%4d %s %s\n", i, (w >> 31) ? "bl" : "b ", n); else { uint32_t *q = (uint32_t *)t; printf("%4d %s ? %08x %08x %08x %08x\n", i, (w >> 31) ? "bl" : "b ", q[0], q[1], q[2], q[3]); } }
        } else if ((w & 0x9F000000) == 0x90000000) {
            int rd = w & 31; int64_t imm = ((int64_t)(((w >> 5) & 0x7FFFF) << 2 | ((w >> 29) & 3)) << 43) >> 43;
            regs[rd] = (pc & ~0xFFFULL) + (imm << 12);
        } else if ((w & 0xFFC00000) == 0x91000000) { // add imm
            int rd = w & 31, rn = (w >> 5) & 31; uint64_t a = regs[rn] + ((w >> 10) & 0xFFF);
            if (regs[rn]) { const char *n = nameAt(a, b); const char *s = (const char *)a;
                if (n) printf("%4d   &%s\n", i, n); else if (s[0] >= 32 && s[0] < 127) printf("%4d   \"%.120s\"\n", i, s); }
            regs[rd] = 0;
        } else if ((w & 0xFFC00000) == 0xF9400000) { // ldr x, [xn, imm*8]
            int rn = (w >> 5) & 31; uint64_t a = regs[rn] + ((w >> 10) & 0xFFF) * 8;
            if (regs[rn]) { uint64_t v = *(uint64_t *)a; const char *s = (const char *)v; char b2[256];
                const char *n = nameAt(a, b);
                if (v > 0x100000000ULL && v < 0x400000000ULL && s[0] >= 32 && s[0] < 127 && strlen(s) < 200) printf("%4d   sel/str %s\n", i, s);
                else if (n) printf("%4d   [%s] -> %s\n", i, n, nameAt(v, b2) ?: "");
            }
            regs[(w & 31)] = 0;
        }
    }
}
