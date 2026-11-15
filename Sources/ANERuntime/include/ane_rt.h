// ane_rt.h — minimal direct Apple Neural Engine runtime (no CoreML).
// Compiles MIL text + weight blob in memory via the private AppleNeuralEngine.framework
// (_ANEInMemoryModelDescriptor / _ANEInMemoryModel / _ANERequest / _ANEIOSurfaceObject)
// and runs it with IOSurface-backed inputs/outputs.
// Approach adapted from github.com/maderix/ANE (MIT). Private API: not App Store safe.
#pragma once
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#include <stdint.h>
#include <stdbool.h>

NS_ASSUME_NONNULL_BEGIN

/// Builds a MIL weight.bin blob (64-byte file header + per-tensor 64-byte chunk headers, 64-byte aligned).
@interface ANEBlobBuilder : NSObject
/// Appends raw tensor bytes; returns the BLOBFILE offset (chunk header position) to use in MIL.
/// dtype codes: 1=fp16, 2=fp32, 3=uint8, 4=int8, 8=int4, 11=uint4.
- (uint64_t)append:(const void *)bytes length:(size_t)length dtype:(uint32_t)dtype;
/// Reserves space and returns a writable pointer to the payload (valid until the next append/finish).
- (uint64_t)appendZeroed:(size_t)length dtype:(uint32_t)dtype payload:(void * _Nullable * _Nonnull)payload;
- (NSData *)finish;
@property (nonatomic, readonly) size_t size;
@end

/// One compiled + loaded ANE program with one procedure per MIL function (in declaration order).
@interface ANEProgram : NSObject
+ (nullable instancetype)compileMIL:(NSString *)mil
                            weights:(nullable NSData *)weights
                         procedures:(NSArray<NSDictionary *> *)procs   // each: @{@"in": @[@bytes...], @"out": @[@bytes...]}
                              error:(NSError * _Nullable * _Nullable)error;
/// {hex, weights_hash, per_file_hashes} identifying a program in aned's compiled-model cache (computed on a Mac).
+ (NSDictionary *)hashesForMIL:(NSString *)mil weights:(nullable NSData *)weights;
/// Cache check from the hashes alone (no weight file needed, nothing hashed).
+ (BOOL)isCompiledMIL:(NSString *)mil hashes:(NSDictionary *)hashes;
/// weights == nil && hashes != nil: load an already-compiled program without its weight file (fails if not cached).
+ (nullable instancetype)compileMIL:(NSString *)mil
                            weights:(nullable NSData *)weights
                             hashes:(nullable NSDictionary *)hashes
                         procedures:(NSArray<NSDictionary *> *)procs
                              error:(NSError * _Nullable * _Nullable)error;
/// YES when aned already holds the compiled program for this MIL + weights (no load, no compile).
+ (BOOL)isCompiledMIL:(NSString *)mil weights:(nullable NSData *)weights;
/// Synchronous evaluation of procedure `p`.
- (BOOL)eval:(int)p error:(NSError * _Nullable * _Nullable)error;
/// Asynchronous evaluation: queues procedure `p` on the ANE and returns immediately (the ANE runs queued requests of a
/// process in submission order). Do not touch its output surfaces (or overwrite its inputs) before -wait:.
- (BOOL)submit:(int)p error:(NSError * _Nullable * _Nullable)error;
/// Blocks until every submitted evaluation of `p` has finished; NO if one of them failed.
- (BOOL)wait:(int)p error:(NSError * _Nullable * _Nullable)error;
- (int)pending:(int)p;
/// Adds a copy of procedure `p` with its own fresh I/O surfaces (double buffering); returns the new procedure index.
- (int)cloneProcedure:(int)p;
- (IOSurfaceRef)inputSurface:(int)i procedure:(int)p;
- (IOSurfaceRef)outputSurface:(int)i procedure:(int)p;
- (void *)inputPtr:(int)i procedure:(int)p;   // base address (surface stays CPU-mapped)
- (void *)outputPtr:(int)i procedure:(int)p;
/// Symbol names of the procedure's inputs / outputs in surface order (from the compiled model description).
/// Compiler-reported buffer layout (Batches, Channels, Height, Width, RowStride, PlaneStride, BatchStride, ...).
- (NSDictionary *)inputLayout:(int)i procedure:(int)p;
- (NSDictionary *)outputLayout:(int)i procedure:(int)p;
- (NSArray<NSString *> *)inputNames:(int)p;
- (NSArray<NSString *> *)outputNames:(int)p;
/// Replace a procedure's input/output surface (e.g. one buffer shared by many programs); rebuilds the request.
- (void)bindSurface:(IOSurfaceRef)surf isOutput:(BOOL)isOut index:(int)i procedure:(int)p;
/// Private framework objects (_ANEInMemoryModel / _ANERequest of procedure p) for experiments.
- (id)aneModel;
- (id)aneRequest:(int)p;
@property (nonatomic, readonly) double compileSeconds;
/// YES when aned already had the compiled program (compile was skipped).
@property (nonatomic, readonly) BOOL loadedFromCache;
@property (nonatomic, readonly) double loadSeconds;
@end

/// Allocates a CPU-mapped IOSurface usable as an ANE input/output (caller owns it: CFRelease).
IOSurfaceRef ane_rt_make_surface(size_t bytes, void * _Nullable * _Nonnull ptr) CF_RETURNS_RETAINED;

/// Number of in-memory compiles performed by this process.
int ane_rt_compile_count(void);
bool ane_rt_available(void);

NS_ASSUME_NONNULL_END
