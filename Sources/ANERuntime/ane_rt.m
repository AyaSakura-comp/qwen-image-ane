// ane_rt.m — see ane_rt.h
#import "ane_rt.h"
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#include <mach/mach_time.h>

static Class gDesc, gInMem, gReq, gIO;
static int gCompileCount = 0;

static bool ane_load(void) {
    static dispatch_once_t once;
    static bool ok = false;
    dispatch_once(&once, ^{
        dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        gDesc  = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        gInMem = NSClassFromString(@"_ANEInMemoryModel");
        gReq   = NSClassFromString(@"_ANERequest");
        gIO    = NSClassFromString(@"_ANEIOSurfaceObject");
        ok = gDesc && gInMem && gReq && gIO;
    });
    return ok;
}

bool ane_rt_available(void) { return ane_load(); }
int ane_rt_compile_count(void) { return gCompileCount; }

static double now_s(void) {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e9;
}

#pragma mark - Blob

@implementation ANEBlobBuilder {
    NSMutableData *_d;
    uint32_t _count;
}
- (instancetype)init {
    if ((self = [super init])) {
        _d = [NSMutableData dataWithLength:64];
    }
    return self;
}
- (size_t)size { return _d.length; }
- (uint64_t)appendZeroed:(size_t)length dtype:(uint32_t)dtype payload:(void **)payload {
    size_t hdr = _d.length;            // always 64-aligned
    size_t dataOff = hdr + 64;
    size_t padded = (length + 63) & ~(size_t)63;
    [_d increaseLengthBy:64 + padded];
    uint8_t *h = (uint8_t *)_d.mutableBytes + hdr;
    *(uint32_t *)(h + 0) = 0xDEADBEEF;
    *(uint32_t *)(h + 4) = dtype;
    *(uint64_t *)(h + 8) = (uint64_t)length;
    *(uint64_t *)(h + 16) = (uint64_t)dataOff;
    _count++;
    *payload = (uint8_t *)_d.mutableBytes + dataOff;
    return hdr;
}
- (uint64_t)append:(const void *)bytes length:(size_t)length dtype:(uint32_t)dtype {
    void *p = NULL;
    uint64_t off = [self appendZeroed:length dtype:dtype payload:&p];
    memcpy(p, bytes, length);
    return off;
}
- (NSData *)finish {
    uint8_t *g = (uint8_t *)_d.mutableBytes;
    *(uint32_t *)(g + 0) = _count;
    *(uint32_t *)(g + 4) = 2;
    return _d;
}
@end

#pragma mark - Program

@interface ANEProc : NSObject
@property (nonatomic, strong) id request;
@property (nonatomic, assign) IOSurfaceRef *ins;
@property (nonatomic, assign) IOSurfaceRef *outs;
@property (nonatomic, assign) void **inPtrs;
@property (nonatomic, assign) void **outPtrs;
@property (nonatomic, assign) int nIn, nOut;
@property (nonatomic, strong) NSArray<NSString *> *inNames;
@property (nonatomic, strong) NSArray<NSString *> *outNames;
@property (nonatomic, strong) NSMutableArray *wIn, *wOut, *iIn, *iOut;
@property (nonatomic, assign) int procIndex;
@property (nonatomic, strong) NSArray<NSDictionary *> *inLayouts;
@property (nonatomic, strong) NSArray<NSDictionary *> *outLayouts;
// Async path: a second request (same surfaces) carrying a completion handler, so evaluateWithQoS returns as soon
// as the work is queued; `done` counts finished evaluations, `pending` the ones submitted but not yet waited for.
@property (nonatomic, strong) id asyncRequest;
@property (nonatomic, strong) dispatch_semaphore_t done;
@property (nonatomic, assign) int pending;
@property (atomic, assign) int failed;
@end
@implementation ANEProc
- (void)dealloc {
    for (int i = 0; i < _nIn; i++) CFRelease(_ins[i]);
    for (int i = 0; i < _nOut; i++) CFRelease(_outs[i]);
    free(_ins); free(_outs); free(_inPtrs); free(_outPtrs);
}
@end

IOSurfaceRef ane_rt_make_surface(size_t bytes, void **ptr);
static IOSurfaceRef make_surface(size_t bytes, void **ptr) { return ane_rt_make_surface(bytes, ptr); }
IOSurfaceRef ane_rt_make_surface(size_t bytes, void **ptr) {
    if (bytes < 64) bytes = 64;
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(bytes),
        (id)kIOSurfaceHeight: @1,
        (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow: @(bytes),
        (id)kIOSurfaceAllocSize: @(bytes),
        (id)kIOSurfacePixelFormat: @0
    });
    IOSurfaceLock(s, 0, NULL);
    *ptr = IOSurfaceGetBaseAddress(s);
    memset(*ptr, 0, bytes);
    IOSurfaceUnlock(s, 0, NULL);
    return s;
}

static void build_requests(ANEProc *pr) {
    pr.request = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(gReq,
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        pr.wIn, pr.iIn, pr.wOut, pr.iOut, nil, nil, @(pr.procIndex));
    pr.asyncRequest = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(gReq,
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        pr.wIn, pr.iIn, pr.wOut, pr.iOut, nil, nil, @(pr.procIndex));
    if (!pr.done) pr.done = dispatch_semaphore_create(0);
    dispatch_semaphore_t done = pr.done;
    __weak ANEProc *weak = pr;
    // Called on a framework notification thread when the ANE signals completion. The block is declared with integer
    // arguments (BOOL success, NSError *error in registers): ABI-safe without retaining a possibly-NULL error object.
    void (^h)(uint64_t, uint64_t) = ^(uint64_t ok, uint64_t err) {
        if (!(ok & 0xff) || err) weak.failed = 1;
        dispatch_semaphore_signal(done);
    };
    ((void(*)(id, SEL, id))objc_msgSend)(pr.asyncRequest, @selector(setCompletionHandler:), h);
}

@implementation ANEProgram {
    id _model;
    BOOL _wasCached;
    NSString *_tmpDir;
    NSMutableArray<ANEProc *> *_procs;
}

static id make_model(NSData *milData, NSData *weights, NSString *weightsHash, NSDictionary *perFileHashes, NSString *hex) {
    // Hash-only mode: aned finds compiled programs by SHA256(MIL)_SHA256(weights); once a program is compiled, a
    // placeholder blob plus the real hashes loads it (the weight file itself is no longer needed on the device).
    NSData *w = weights ?: (weightsHash ? [NSMutableData dataWithLength:128] : nil);
    NSDictionary *wdict = w ? @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": w}} : @{};
    id desc = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(gDesc, @selector(modelWithMILText:weights:optionsPlist:), milData, wdict, nil);
    if (!desc) return nil;
    if (!weights && weightsHash) {
        [desc setValue:weightsHash forKey:@"weightsHash"];
        if (perFileHashes) [desc setValue:perFileHashes forKey:@"perFileHashes"];
    }
    id mdl = ((id(*)(Class, SEL, id))objc_msgSend)(gInMem, @selector(inMemoryModelWithDescriptor:), desc);
    if (!weights && weightsHash) {
        if (hex) [mdl setValue:hex forKey:@"hexStringIdentifier"];
        if (perFileHashes) [mdl setValue:perFileHashes forKey:@"perFileHashes"];
    }
    return mdl;
}

+ (NSDictionary *)hashesForMIL:(NSString *)mil weights:(NSData *)weights {
    if (!ane_load()) return @{};
    @autoreleasepool {
        id mdl = make_model([mil dataUsingEncoding:NSUTF8StringEncoding], weights, nil, nil, nil);
        id desc = [mdl valueForKey:@"descriptor"];
        NSMutableDictionary *d = [NSMutableDictionary dictionary];
        d[@"hex"] = [mdl valueForKey:@"hexStringIdentifier"];
        if ([desc valueForKey:@"weightsHash"]) d[@"weights_hash"] = [desc valueForKey:@"weightsHash"];
        if ([desc valueForKey:@"perFileHashes"]) d[@"per_file_hashes"] = [desc valueForKey:@"perFileHashes"];
        return d;
    }
}

+ (BOOL)isCompiledMIL:(NSString *)mil hashes:(NSDictionary *)h {
    if (!ane_load()) return NO;
    @autoreleasepool {
        id mdl = make_model([mil dataUsingEncoding:NSUTF8StringEncoding], nil, h[@"weights_hash"], h[@"per_file_hashes"], h[@"hex"]);
        return mdl && ((BOOL(*)(id, SEL))objc_msgSend)(mdl, @selector(compiledModelExists));
    }
}

+ (instancetype)compileMIL:(NSString *)mil weights:(NSData *)weights procedures:(NSArray<NSDictionary *> *)procs error:(NSError **)error {
    return [self compileMIL:mil weights:weights hashes:nil procedures:procs error:error];
}

+ (instancetype)compileMIL:(NSString *)mil weights:(NSData *)weights hashes:(NSDictionary *)hashes procedures:(NSArray<NSDictionary *> *)procs error:(NSError **)error {
    if (!ane_load()) {
        if (error) *error = [NSError errorWithDomain:@"ANE" code:-1 userInfo:@{NSLocalizedDescriptionKey: @"AppleNeuralEngine.framework unavailable"}];
        return nil;
    }
    ANEProgram *p = [ANEProgram new];
    NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
    NSDictionary *wdict = weights ? @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": weights}} : @{};
    id desc = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(gDesc, @selector(modelWithMILText:weights:optionsPlist:), milData, wdict, nil);
    if (!desc) {
        if (error) *error = [NSError errorWithDomain:@"ANE" code:-2 userInfo:@{NSLocalizedDescriptionKey: @"descriptor creation failed"}];
        return nil;
    }
    id mdl = make_model(milData, weights, hashes[@"weights_hash"], hashes[@"per_file_hashes"], hashes[@"hex"]);
    NSString *hx = ((id(*)(id, SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
    NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
    NSFileManager *fm = NSFileManager.defaultManager;
    // Source files are only needed to compile; a cached program (td/data) loads without them.
    void (^writeSources)(void) = ^{
        [fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
        [milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:NO];
        if (weights) [weights writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"] atomically:NO];
    };

    NSError *e = nil;
    double t0 = now_s();
    // aned keeps compiled programs keyed by the model hash: reuse them instead of recompiling every launch.
    BOOL cached = NO;
    if ([mdl respondsToSelector:@selector(compiledModelExists)]) {
        cached = ((BOOL(*)(id, SEL))objc_msgSend)(mdl, @selector(compiledModelExists));
    }
    BOOL ok = YES;
    if (!cached && !weights && hashes[@"weights_hash"]) {
        if (error) *error = [NSError errorWithDomain:@"ANE" code:-3 userInfo:@{NSLocalizedDescriptionKey: @"not compiled on this device and the weights are not present (re-push them)"}];
        return nil;
    }
    if (!cached) {
        writeSources();
        ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(mdl, @selector(compileWithQoS:options:error:), 21, @{}, &e);
        gCompileCount++;
    }
    double t1 = now_s();
    if (!ok) { [fm removeItemAtPath:td error:nil]; if (error) *error = e; return nil; }
    if (getenv("ANE_RT_PERFMASK"))  // experiments: ask the driver for per-request performance stats
        ((void(*)(id, SEL, unsigned))objc_msgSend)(mdl, @selector(setPerfStatsMask:), (unsigned)strtoul(getenv("ANE_RT_PERFMASK"), 0, 0));
    ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(mdl, @selector(loadWithQoS:options:error:), 21, @{}, &e);
    if (!ok && cached) {
        // Stale cache entry: compile for real and retry.
        e = nil;
        writeSources();
        ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(mdl, @selector(compileWithQoS:options:error:), 21, @{}, &e);
        gCompileCount++;
        if (ok) ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(mdl, @selector(loadWithQoS:options:error:), 21, @{}, &e);
    }
    double t2 = now_s();
    if (!ok) { [fm removeItemAtPath:td error:nil]; if (error) *error = e; return nil; }
    p->_wasCached = cached;
    if (getenv("ANE_RT_DEBUG")) {
        id attrs = nil;
        @try { attrs = ((id(*)(id, SEL))objc_msgSend)(mdl, @selector(modelAttributes)); } @catch (id ex) {}
        NSLog(@"ANE model attributes: %@", attrs);
    }
    // The compiled program (`data`) in td is aned's cache for this model hash: keep it, but the weight copy is no
    // longer needed once compiled + loaded (halves the disk footprint; set ANE_RT_KEEP_WEIGHTS to keep it).
    if (weights && !getenv("ANE_RT_KEEP_WEIGHTS"))
        [fm removeItemAtPath:[td stringByAppendingPathComponent:@"weights/weight.bin"] error:nil];
    p->_compileSeconds = t1 - t0;
    p->_loadSeconds = t2 - t1;
    p->_model = mdl;
    p->_tmpDir = td;

    // Global symbol indices per procedure (multi-function programs number symbols across all functions).
    NSArray *procInfo = nil, *inSymAll = nil, *outSymAll = nil, *netStatus = nil;
    @try {
        NSDictionary *attrs = ((id(*)(id, SEL))objc_msgSend)(mdl, @selector(modelAttributes));
        procInfo = attrs[@"ANEFModelDescription"][@"ANEFModelProcedures"];
        inSymAll = attrs[@"ANEFModelDescription"][@"kANEFModelInputSymbolsArrayKey"];
        outSymAll = attrs[@"ANEFModelDescription"][@"kANEFModelOutputSymbolsArrayKey"];
        netStatus = attrs[@"NetworkStatusList"];
    } @catch (id ex) {}
    NSUInteger symIn = 0, symOut = 0;
    NSMutableArray *list = [NSMutableArray array];
    for (NSUInteger pi = 0; pi < procs.count; pi++) {
        NSArray *inSyms = nil, *outSyms = nil;
        if (pi < procInfo.count) {
            inSyms = procInfo[pi][@"ANEFModelInputSymbolIndexArray"];
            outSyms = procInfo[pi][@"ANEFModelOutputSymbolIndexArray"];
        }
        // Buffer layouts reported by the compiler (rows are padded to >= 64 bytes, planes may be padded too).
        NSMutableDictionary *layouts = [NSMutableDictionary dictionary];
        if (pi < netStatus.count) {
            for (NSString *key in @[@"LiveInputList", @"LiveOutputList"])
                for (NSDictionary *d in netStatus[pi][key]) if (d[@"Name"]) layouts[d[@"Name"]] = d;
        }
        NSArray *ins = procs[pi][@"in"], *outs = procs[pi][@"out"];
        ANEProc *pr = [ANEProc new];
        pr.nIn = (int)ins.count; pr.nOut = (int)outs.count;
        pr.ins = calloc(ins.count, sizeof(IOSurfaceRef)); pr.outs = calloc(outs.count, sizeof(IOSurfaceRef));
        pr.inPtrs = calloc(ins.count, sizeof(void *)); pr.outPtrs = calloc(outs.count, sizeof(void *));
        NSMutableArray *wi = [NSMutableArray array], *ii = [NSMutableArray array];
        NSMutableArray *wo = [NSMutableArray array], *oi = [NSMutableArray array];
        NSMutableArray *inN = [NSMutableArray array], *outN = [NSMutableArray array];
        NSMutableArray *inL = [NSMutableArray array], *outL = [NSMutableArray array];
        for (NSUInteger i = 0; i < ins.count; i++) {
            NSNumber *sym = (i < inSyms.count) ? inSyms[i] : @(symIn + i);
            NSString *nm = (sym.unsignedIntegerValue < inSymAll.count) ? inSymAll[sym.unsignedIntegerValue] : @"?";
            NSDictionary *lay = layouts[nm] ?: @{};
            size_t need = (size_t)[lay[@"BatchStride"] unsignedLongLongValue] * MAX(1, [lay[@"Batches"] unsignedLongLongValue]);
            pr.ins[i] = make_surface(MAX([ins[i] unsignedLongValue], need), &pr.inPtrs[i]);
            [wi addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(gIO, @selector(objectWithIOSurface:), pr.ins[i])];
            [ii addObject:sym]; [inN addObject:nm]; [inL addObject:lay];
        }
        for (NSUInteger i = 0; i < outs.count; i++) {
            NSNumber *sym = (i < outSyms.count) ? outSyms[i] : @(symOut + i);
            NSString *nm = (sym.unsignedIntegerValue < outSymAll.count) ? outSymAll[sym.unsignedIntegerValue] : @"?";
            NSDictionary *lay = layouts[nm] ?: @{};
            size_t need = (size_t)[lay[@"BatchStride"] unsignedLongLongValue] * MAX(1, [lay[@"Batches"] unsignedLongLongValue]);
            pr.outs[i] = make_surface(MAX([outs[i] unsignedLongValue], need), &pr.outPtrs[i]);
            [wo addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(gIO, @selector(objectWithIOSurface:), pr.outs[i])];
            [oi addObject:sym]; [outN addObject:nm]; [outL addObject:lay];
        }
        symIn += ins.count; symOut += outs.count;
        pr.inNames = inN; pr.outNames = outN;
        pr.inLayouts = inL; pr.outLayouts = outL;
        pr.wIn = wi; pr.wOut = wo; pr.iIn = ii; pr.iOut = oi; pr.procIndex = (int)pi;
        build_requests(pr);
        [list addObject:pr];
    }
    p->_procs = list;
    return p;
}

- (BOOL)loadedFromCache { return _wasCached; }

+ (BOOL)isCompiledMIL:(NSString *)mil weights:(NSData *)weights {
    if (!ane_load()) return NO;
    @autoreleasepool {
        NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
        NSDictionary *wdict = weights ? @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": weights}} : @{};
        id desc = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(gDesc, @selector(modelWithMILText:weights:optionsPlist:), milData, wdict, nil);
        if (!desc) return NO;
        id mdl = ((id(*)(Class, SEL, id))objc_msgSend)(gInMem, @selector(inMemoryModelWithDescriptor:), desc);
        if (![mdl respondsToSelector:@selector(compiledModelExists)]) return NO;
        return ((BOOL(*)(id, SEL))objc_msgSend)(mdl, @selector(compiledModelExists));
    }
}

- (void)bindSurface:(IOSurfaceRef)surf isOutput:(BOOL)isOut index:(int)i procedure:(int)p {
    ANEProc *pr = _procs[p];
    id obj = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(gIO, @selector(objectWithIOSurface:), surf);
    CFRetain(surf);
    if (isOut) {
        CFRelease(pr.outs[i]); pr.outs[i] = surf; pr.wOut[i] = obj;
        pr.outPtrs[i] = IOSurfaceGetBaseAddress(surf);
    } else {
        CFRelease(pr.ins[i]); pr.ins[i] = surf; pr.wIn[i] = obj;
        pr.inPtrs[i] = IOSurfaceGetBaseAddress(surf);
    }
    if (pr.pending) [self wait:p error:nil];
    build_requests(pr);
}

- (BOOL)submit:(int)pi error:(NSError **)error {
    ANEProc *pr = _procs[pi];
    NSError *e = nil;
    BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(_model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, pr.asyncRequest, &e);
    if (ok) pr.pending++;
    else if (error) *error = e;
    return ok;
}

- (BOOL)wait:(int)pi error:(NSError **)error {
    ANEProc *pr = _procs[pi];
    for (; pr.pending > 0; pr.pending--) dispatch_semaphore_wait(pr.done, DISPATCH_TIME_FOREVER);
    if (pr.failed) {
        pr.failed = 0;
        if (error) *error = [NSError errorWithDomain:@"ANE" code:-4 userInfo:@{NSLocalizedDescriptionKey: @"async evaluation failed"}];
        return NO;
    }
    return YES;
}

- (int)pending:(int)pi { return _procs[pi].pending; }

- (int)cloneProcedure:(int)pi {
    ANEProc *src = _procs[pi];
    ANEProc *pr = [ANEProc new];
    pr.nIn = src.nIn; pr.nOut = src.nOut;
    pr.ins = calloc(src.nIn, sizeof(IOSurfaceRef)); pr.outs = calloc(src.nOut, sizeof(IOSurfaceRef));
    pr.inPtrs = calloc(src.nIn, sizeof(void *)); pr.outPtrs = calloc(src.nOut, sizeof(void *));
    NSMutableArray *wi = [NSMutableArray array], *wo = [NSMutableArray array];
    for (int i = 0; i < src.nIn; i++) {
        pr.ins[i] = make_surface(IOSurfaceGetAllocSize(src.ins[i]), &pr.inPtrs[i]);
        [wi addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(gIO, @selector(objectWithIOSurface:), pr.ins[i])];
    }
    for (int i = 0; i < src.nOut; i++) {
        pr.outs[i] = make_surface(IOSurfaceGetAllocSize(src.outs[i]), &pr.outPtrs[i]);
        [wo addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(gIO, @selector(objectWithIOSurface:), pr.outs[i])];
    }
    pr.wIn = wi; pr.wOut = wo; pr.iIn = [src.iIn mutableCopy]; pr.iOut = [src.iOut mutableCopy];
    pr.inNames = src.inNames; pr.outNames = src.outNames; pr.inLayouts = src.inLayouts; pr.outLayouts = src.outLayouts;
    pr.procIndex = src.procIndex;
    build_requests(pr);
    [_procs addObject:pr];
    return (int)_procs.count - 1;
}

- (BOOL)eval:(int)pi error:(NSError **)error {
    NSError *e = nil;
    BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(_model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, _procs[pi].request, &e);
    if (!ok && error) *error = e;
    return ok;
}

- (id)aneModel { return _model; }
- (id)aneRequest:(int)p { return _procs[p].request; }
- (NSDictionary *)inputLayout:(int)i procedure:(int)p { return _procs[p].inLayouts[i]; }
- (NSDictionary *)outputLayout:(int)i procedure:(int)p { return _procs[p].outLayouts[i]; }
- (NSArray<NSString *> *)inputNames:(int)p { return _procs[p].inNames; }
- (NSArray<NSString *> *)outputNames:(int)p { return _procs[p].outNames; }
- (IOSurfaceRef)inputSurface:(int)i procedure:(int)p { return _procs[p].ins[i]; }
- (IOSurfaceRef)outputSurface:(int)i procedure:(int)p { return _procs[p].outs[i]; }
- (void *)inputPtr:(int)i procedure:(int)p { return _procs[p].inPtrs[i]; }
- (void *)outputPtr:(int)i procedure:(int)p { return _procs[p].outPtrs[i]; }

- (void)dealloc {
    for (NSUInteger i = 0; i < _procs.count; i++) if (_procs[i].pending) [self wait:(int)i error:nil];
    if (_model) {
        NSError *e = nil;
        ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(_model, @selector(unloadWithQoS:error:), 21, &e);
    }
    // _tmpDir holds the compiled program (aned cache): keep it for the next load.
}
@end
