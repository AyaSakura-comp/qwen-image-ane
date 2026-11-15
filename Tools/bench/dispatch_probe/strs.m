#import <Foundation/Foundation.h>
#import <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach-o/getsect.h>
int main(int argc, char **argv) {
    dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    for (uint32_t i = 0; i < _dyld_image_count(); i++) {
        const char *n = _dyld_get_image_name(i);
        if (!strstr(n, argv[1])) continue;
        unsigned long sz; const struct mach_header_64 *h = (const void *)_dyld_get_image_header(i);
        const char *sects[] = {"__cstring", "__oslogstring", "__objc_methname"};
        for (int s = 0; s < 3; s++) {
        uint8_t *d = getsectiondata(h, "__TEXT", sects[s], &sz);
        if (!d) continue;
        printf("## %s %s %lu\n", n, sects[s], sz);
        for (unsigned long o = 0; o < sz; ) { const char *c = (const char *)d + o; size_t l = strlen(c); if (l) printf("%s\n", c); o += l + 1; }
        }
    }
}
