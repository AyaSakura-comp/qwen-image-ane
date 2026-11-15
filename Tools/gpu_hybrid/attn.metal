// Flash attention (fp16 in/out, fp32 accumulate) for the Qwen-Image DiT on the Apple GPU.
// Layouts match the ANE programs so the same IOSurfaces are used without copies:
//   Q: per 128-query chunk [32 heads][128][128]; chunks concatenated (q row i -> chunk i/128) — p0_qkv o2_q
//   K, V: [32][T][128] — the attention program's b_k / c_v surfaces
//   O: token-major [rows][4096] (head h at columns h*128..) — p1_post b_o
// q is already scaled by 1/sqrt(128) (folded into norm_q). One threadgroup = NSG simdgroups x (8*RB) query rows of one head.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef RB
#define RB 1
#endif
#ifndef NSG
#define NSG 4
#endif
#define BK 32
#define D 128
#define BQ (NSG * 8 * RB)

kernel void attn(device const half *Q [[buffer(0)]], device const half *K [[buffer(1)]],
                 device const half *V [[buffer(2)]], device half *O [[buffer(3)]],
                 constant uint &T [[buffer(4)]],
                 uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half Ks[BK * D];
    threadgroup half Vs[BK * D];
    const uint h = tg.y;
    const uint q0 = tg.x * BQ + sg * 8 * RB;
    // simdgroup 8x8 fragment layout: this thread owns (fm, fn) and (fm, fn + 1)
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;

    simdgroup_half8x8 qf[RB][16];
    simdgroup_float8x8 of[RB][16];
    float m[RB], l[RB];
    for (short r = 0; r < RB; r++) {
        uint i = q0 + r * 8;
        device const half *qp = Q + (i / 128) * (32 * 128 * 128) + h * (128 * 128) + (i % 128) * 128;
        for (short d = 0; d < 16; d++) {
            simdgroup_load(qf[r][d], qp + d * 8, 128);
            of[r][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        m[r] = -INFINITY;
        l[r] = 0.0f;
    }
    device const half4 *Kh = (device const half4 *)(K + h * T * D);
    device const half4 *Vh = (device const half4 *)(V + h * T * D);
    for (uint k0 = 0; k0 < T; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < BK * D / 4; e += NSG * 32) {
            uint key = k0 + e / (D / 4);
            half4 kv = half4(0), vv = half4(0);
            if (key < T) { kv = Kh[k0 * (D / 4) + e]; vv = Vh[k0 * (D / 4) + e]; }
            ((threadgroup half4 *)Ks)[e] = kv;
            ((threadgroup half4 *)Vs)[e] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 s[RB][4];
        for (short r = 0; r < RB; r++)
            for (short kb = 0; kb < 4; kb++) s[r][kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (short kb = 0; kb < 4; kb++) {
            for (short d = 0; d < 16; d++) {
                simdgroup_half8x8 kf;
                simdgroup_load(kf, Ks + kb * 8 * D + d * 8, D, ulong2(0, 0), true);
                for (short r = 0; r < RB; r++) simdgroup_multiply_accumulate(s[r][kb], qf[r][d], kf, s[r][kb]);
            }
        }
        simdgroup_half8x8 pf[RB][4];
        for (short r = 0; r < RB; r++) {
            float mx = m[r];
            for (short kb = 0; kb < 4; kb++) {
                for (short j = 0; j < 2; j++) {
                    float v = s[r][kb].thread_elements()[j];
                    if (k0 + kb * 8 + fn + j >= T) { v = -INFINITY; s[r][kb].thread_elements()[j] = v; }
                    mx = max(mx, v);
                }
            }
            mx = max(mx, simd_shuffle_xor(mx, 1));
            mx = max(mx, simd_shuffle_xor(mx, 8));
            float corr = exp(m[r] - mx);
            float rs = 0.0f;
            for (short kb = 0; kb < 4; kb++) {
                for (short j = 0; j < 2; j++) {
                    float p = exp(s[r][kb].thread_elements()[j] - mx);
                    rs += p;
                    pf[r][kb].thread_elements()[j] = half(p);
                }
            }
            rs += simd_shuffle_xor(rs, 1);
            rs += simd_shuffle_xor(rs, 8);
            l[r] = l[r] * corr + rs;
            m[r] = mx;
            for (short d = 0; d < 16; d++) {
                of[r][d].thread_elements()[0] *= corr;
                of[r][d].thread_elements()[1] *= corr;
            }
        }
        for (short d = 0; d < 16; d++) {
            for (short kb = 0; kb < 4; kb++) {
                simdgroup_half8x8 vf;
                simdgroup_load(vf, Vs + kb * 8 * D + d * 8, D);
                for (short r = 0; r < RB; r++) simdgroup_multiply_accumulate(of[r][d], pf[r][kb], vf, of[r][d]);
            }
        }
    }
    for (short r = 0; r < RB; r++) {
        float inv = 1.0f / l[r];
        device half *op = O + (q0 + r * 8) * 4096 + h * 128;
        for (short d = 0; d < 16; d++) {
            simdgroup_half8x8 oh;
            oh.thread_elements()[0] = half(of[r][d].thread_elements()[0] * inv);
            oh.thread_elements()[1] = half(of[r][d].thread_elements()[1] * inv);
            simdgroup_store(oh, op + d * 8, 4096);
        }
    }
}

// Copy one chunk's K and V ([32][128][128], first nr rows) into the [32][T][128] attention buffers at row row0.
kernel void gather_kv(device const half4 *ks [[buffer(0)]], device const half4 *vs [[buffer(1)]],
                      device half4 *kd [[buffer(2)]], device half4 *vd [[buffer(3)]],
                      constant uint4 &p [[buffer(4)]],  // T, row0, nr
                      uint3 gid [[thread_position_in_grid]]) {
    uint d4 = gid.x, r = gid.y, h = gid.z;
    if (r >= p.z) return;
    uint di = (h * p.x + p.y + r) * 32 + d4, si = (h * 128 + r) * 32 + d4;
    kd[di] = ks[si];
    vd[di] = vs[si];
}
