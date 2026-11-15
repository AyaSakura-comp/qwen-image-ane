#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <dlfcn.h>
static void dump(const char *cn) {
    Class c = objc_getClass(cn); if (!c) { printf("== %s missing\n", cn); return; }
    printf("== %s : %s\n", cn, class_getName(class_getSuperclass(c)));
    for (int meta = 0; meta < 2; meta++) {
        unsigned n; Method *m = class_copyMethodList(meta ? object_getClass(c) : c, &n);
        for (unsigned i = 0; i < n; i++) printf("  %c %s  %s\n", meta ? '+' : '-', sel_getName(method_getName(m[i])), method_getTypeEncoding(m[i]));
        free(m);
    }
    unsigned n; objc_property_t *p = class_copyPropertyList(c, &n);
    for (unsigned i = 0; i < n; i++) printf("  @ %s  %s\n", property_getName(p[i]), property_getAttributes(p[i]));
    free(p);
}
int main(int argc, char **argv) {
    dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    if (argc > 1) { for (int i = 1; i < argc; i++) dump(argv[i]); return 0; }
    unsigned n; const char **names = objc_copyClassNamesForImage("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/Versions/A/AppleNeuralEngine", &n);
    if (!names) names = objc_copyClassNamesForImage("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", &n);
    for (unsigned i = 0; i < n; i++) printf("%s\n", names[i]);
}
