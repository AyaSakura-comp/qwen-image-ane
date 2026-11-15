// qa_bridge.h — C API over ane_rt (compile MIL+weights from files, eval procedures, raw surface pointers).
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/// sizes: for each procedure, nIn[p] input byte sizes then nOut[p] output byte sizes (surface order = sorted names).
void *qa_compile(const char *milPath, const char *weightPath, int nProcs, const int *nIn, const int *nOut,
                 const uint64_t *sizes, char *err, int errLen);
int qa_eval(void *h, int proc);
void *qa_in(void *h, int proc, int i);
void *qa_out(void *h, int proc, int i);
int qa_name(void *h, int proc, int isOut, int i, char *buf, int len);
/// out8 = Batches, Channels, Height, Width, RowStride, PlaneStride, BatchStride, Depth (bytes for strides).
int qa_layout(void *h, int proc, int isOut, int i, int64_t *out8);
double qa_compile_seconds(void *h);
double qa_load_seconds(void *h);
int qa_cached(void *h);
void qa_free(void *h);
int qa_compile_count(void);
/// Shared surfaces: allocate (returns IOSurfaceRef, *ptr = CPU base address), free, bind into a procedure slot.
void *qa_surface_new(uint64_t bytes, void **ptr);
void qa_surface_free(void *s);
void qa_bind(void *h, int proc, int isOut, int i, void *surf);
/// Bind with a byte offset into the surface (several chunk tensors inside one big surface, zero-copy).
void qa_bind_offset(void *h, int proc, int isOut, int i, void *surf, uint64_t off);
/// Save the current bindings of a procedure as a request; evaluate a saved request (no rebinding cost per chunk).
int qa_snapshot(void *h, int proc);
int qa_eval_snapshot(void *h, int proc, int idx);
#ifdef __cplusplus
}
#endif
