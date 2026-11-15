// qa_bridge.m — C API over ane_rt for ctypes (Python prototype) and plain-C callers.
#import "ane_rt.h"
#import "qa_bridge.h"
#include <string.h>

void *qa_compile(const char *milPath, const char *weightPath, int nProcs, const int *nIn, const int *nOut,
                 const uint64_t *sizes, char *err, int errLen) {
    @autoreleasepool {
        NSError *e = nil;
        NSString *mil = [NSString stringWithContentsOfFile:@(milPath) encoding:NSUTF8StringEncoding error:&e];
        if (!mil) { if (err) snprintf(err, errLen, "read mil: %s", e.description.UTF8String); return NULL; }
        NSData *w = nil;
        if (weightPath && weightPath[0]) {
            w = [NSData dataWithContentsOfFile:@(weightPath) options:NSDataReadingMappedAlways error:&e];
            if (!w) { if (err) snprintf(err, errLen, "read weights: %s", e.description.UTF8String); return NULL; }
        }
        NSMutableArray *procs = [NSMutableArray array];
        int k = 0;
        for (int p = 0; p < nProcs; p++) {
            NSMutableArray *ins = [NSMutableArray array], *outs = [NSMutableArray array];
            for (int i = 0; i < nIn[p]; i++) [ins addObject:@(sizes[k++])];
            for (int i = 0; i < nOut[p]; i++) [outs addObject:@(sizes[k++])];
            [procs addObject:@{@"in": ins, @"out": outs}];
        }
        ANEProgram *prog = [ANEProgram compileMIL:mil weights:w procedures:procs error:&e];
        if (!prog) { if (err) snprintf(err, errLen, "%s", e.description.UTF8String); return NULL; }
        return (__bridge_retained void *)prog;
    }
}

int qa_eval(void *h, int proc) {
    @autoreleasepool {
        NSError *e = nil;
        BOOL ok = [(__bridge ANEProgram *)h eval:proc error:&e];
        if (!ok) fprintf(stderr, "qa_eval: %s\n", e.description.UTF8String);
        return ok ? 0 : -1;
    }
}

void *qa_in(void *h, int proc, int i) { return [(__bridge ANEProgram *)h inputPtr:i procedure:proc]; }
void *qa_out(void *h, int proc, int i) { return [(__bridge ANEProgram *)h outputPtr:i procedure:proc]; }

int qa_name(void *h, int proc, int isOut, int i, char *buf, int len) {
    ANEProgram *p = (__bridge ANEProgram *)h;
    NSArray *names = isOut ? [p outputNames:proc] : [p inputNames:proc];
    if (i >= (int)names.count) return -1;
    snprintf(buf, len, "%s", [names[i] UTF8String]);
    return 0;
}

int qa_layout(void *h, int proc, int isOut, int i, int64_t *out8) {
    ANEProgram *p = (__bridge ANEProgram *)h;
    NSDictionary *d = isOut ? [p outputLayout:i procedure:proc] : [p inputLayout:i procedure:proc];
    NSArray *keys = @[@"Batches", @"Channels", @"Height", @"Width", @"RowStride", @"PlaneStride", @"BatchStride", @"Depth"];
    for (int k = 0; k < 8; k++) out8[k] = [d[keys[k]] longLongValue];
    return d.count ? 0 : -1;
}

double qa_compile_seconds(void *h) { return [(__bridge ANEProgram *)h compileSeconds]; }
double qa_load_seconds(void *h) { return [(__bridge ANEProgram *)h loadSeconds]; }
int qa_cached(void *h) { return [(__bridge ANEProgram *)h loadedFromCache]; }
void qa_free(void *h) { if (h) { ANEProgram *p = (__bridge_transfer ANEProgram *)h; p = nil; } }
int qa_compile_count(void) { return ane_rt_compile_count(); }

void *qa_surface_new(uint64_t bytes, void **ptr) { return (void *)ane_rt_make_surface((size_t)bytes, ptr); }
void qa_surface_free(void *s) { if (s) CFRelease((IOSurfaceRef)s); }
void qa_bind(void *h, int proc, int isOut, int i, void *surf) {
    [(__bridge ANEProgram *)h bindSurface:(IOSurfaceRef)surf isOutput:isOut index:i procedure:proc];
}
void qa_bind_offset(void *h, int proc, int isOut, int i, void *surf, uint64_t off) {
    [(__bridge ANEProgram *)h bindSurface:(IOSurfaceRef)surf offset:off isOutput:isOut index:i procedure:proc];
}
int qa_snapshot(void *h, int proc) { return [(__bridge ANEProgram *)h snapshotRequest:proc]; }
int qa_eval_snapshot(void *h, int proc, int idx) {
    @autoreleasepool {
        NSError *e = nil;
        BOOL ok = [(__bridge ANEProgram *)h evalSnapshot:idx procedure:proc error:&e];
        if (!ok) fprintf(stderr, "qa_eval_snapshot: %s\n", e.description.UTF8String);
        return ok ? 0 : -1;
    }
}
