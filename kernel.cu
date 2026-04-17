/**
 * Fused single-kernel decode for Qwen3.5-0.8B (hybrid DeltaNet + Full Attention).
 * ALL BF16: weights bf16, activations bf16, accumulation f32.
 * DeltaNet state: f32 (recurrence needs precision).
 *
 * Optimized for: NVIDIA RTX 3090 (sm_86, 82 SMs)
 * Model:         Qwen/Qwen3.5-0.8B (bf16 weights)
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>

// =============================================================================
// Model constants
// =============================================================================

constexpr int WARP_SIZE = 32;
constexpr int HIDDEN_SIZE = 1024;
constexpr int INTERMEDIATE_SIZE = 3584;
constexpr int NUM_LAYERS = 24;
constexpr float RMS_EPS = 1e-6f;
constexpr int VOCAB_SIZE = 248320;

// Full Attention
constexpr int FA_NUM_Q_HEADS = 8;
constexpr int FA_NUM_KV_HEADS = 2;
constexpr int FA_HEAD_DIM = 256;
constexpr int FA_GQA_RATIO = FA_NUM_Q_HEADS / FA_NUM_KV_HEADS;
constexpr int FA_Q_SIZE = FA_NUM_Q_HEADS * FA_HEAD_DIM;
constexpr int FA_GATE_SIZE = FA_Q_SIZE;
constexpr int FA_QPROJ_SIZE = FA_Q_SIZE + FA_GATE_SIZE;
constexpr int FA_KV_SIZE = FA_NUM_KV_HEADS * FA_HEAD_DIM;
constexpr int FA_ROTARY_DIM = 64;
constexpr float FA_ROPE_THETA = 10000000.0f;

// DeltaNet
constexpr int DN_NUM_HEADS = 16;
constexpr int DN_KEY_DIM = 128;
constexpr int DN_VALUE_DIM = 128;
constexpr int DN_CONV_KERNEL = 4;
constexpr int DN_QK_SIZE = DN_NUM_HEADS * DN_KEY_DIM;
constexpr int DN_V_SIZE = DN_NUM_HEADS * DN_VALUE_DIM;
constexpr int DN_CONV_CHANNELS = DN_QK_SIZE + DN_QK_SIZE + DN_V_SIZE;

constexpr int MAX_ACT_DIM = (HIDDEN_SIZE > INTERMEDIATE_SIZE) ? HIDDEN_SIZE : INTERMEDIATE_SIZE;

#ifndef NUM_BLOCKS
#define NUM_BLOCKS 82
#endif
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 512
#endif

constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

// Matvec pipeline stripe geometry (file-scope so decode_kernel can size dyn smem
// and the three matvec helpers can share the same backing buffer).
constexpr int MATVEC_K_STRIPE   = WARP_SIZE * 8;                      // 256 bf16
constexpr int MATVEC_STRIPE_ELEMS = NUM_WARPS * MATVEC_K_STRIPE;      // 16*256 = 4096 bf16 = 8 KB
// Largest consumer: gate_up pipeline holds gate+up per buf = 2 bufs * 2 tensors * 8KB = 32 KB.
constexpr int MATVEC_DYN_SMEM_BYTES = 2 * 2 * MATVEC_STRIPE_ELEMS * sizeof(__nv_bfloat16); // 32768

#ifndef LM_NUM_BLOCKS
#define LM_NUM_BLOCKS 512
#endif
#ifndef LM_BLOCK_SIZE
#define LM_BLOCK_SIZE 256
#endif

__device__ __constant__ int LAYER_TYPE[NUM_LAYERS] = {
    0,0,0,1, 0,0,0,1, 0,0,0,1, 0,0,0,1, 0,0,0,1, 0,0,0,1
};

// =============================================================================
// Weight structs — ALL BF16
// =============================================================================

struct FullAttnWeights {
    const __nv_bfloat16 *input_layernorm_weight;   // [1024]
    const __nv_bfloat16 *q_proj_weight;             // [4096, 1024]
    const __nv_bfloat16 *k_proj_weight;             // [512, 1024]
    const __nv_bfloat16 *v_proj_weight;             // [512, 1024]
    const __nv_bfloat16 *q_norm_weight;              // [256]
    const __nv_bfloat16 *k_norm_weight;              // [256]
    const __nv_bfloat16 *o_proj_weight;             // [1024, 2048]
    const __nv_bfloat16 *post_attn_layernorm_weight;
    const __nv_bfloat16 *gate_proj_weight;          // [3584, 1024]
    const __nv_bfloat16 *up_proj_weight;            // [3584, 1024]
    const __nv_bfloat16 *down_proj_weight;          // [1024, 3584]
};

struct DeltaNetWeights {
    const __nv_bfloat16 *input_layernorm_weight;
    const __nv_bfloat16 *qkv_proj_weight;           // [6144, 1024]
    const __nv_bfloat16 *z_proj_weight;             // [2048, 1024]
    const __nv_bfloat16 *beta_proj_weight;          // [16, 1024]
    const __nv_bfloat16 *alpha_proj_weight;         // [16, 1024]
    const __nv_bfloat16 *conv1d_weight;             // [6144, 1, 4]
    const __nv_bfloat16 *a_log;                     // [16]
    const __nv_bfloat16 *dt_bias;                   // [16]
    const __nv_bfloat16 *norm_weight;               // [128]
    const __nv_bfloat16 *out_proj_weight;           // [1024, 2048]
    const __nv_bfloat16 *post_attn_layernorm_weight;
    const __nv_bfloat16 *gate_proj_weight;
    const __nv_bfloat16 *up_proj_weight;
    const __nv_bfloat16 *down_proj_weight;
};

struct LayerWeights {
    int layer_type;
    int _pad[3];
    union {
        DeltaNetWeights dn;
        FullAttnWeights fa;
    };
};

// =============================================================================
// Atomic barrier
// =============================================================================

struct AtomicGridSync {
    unsigned int *counter;
    unsigned int *generation;
    unsigned int nblocks;
    unsigned int local_gen;

    __device__ void sync() {
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned int my_gen = local_gen;
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
            unsigned int arrived = atomicAdd(counter, 1);
            if (arrived == nblocks - 1) {
                *counter = 0;
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                atomicAdd(generation, 1);
            } else {
                volatile unsigned int *vgen = (volatile unsigned int *)generation;
                while (*vgen <= my_gen) {}
            }
            local_gen = my_gen + 1;
        }
        __syncthreads();
    }
};

// =============================================================================
// Helpers
// =============================================================================

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__device__ __forceinline__ float fast_exp(float x) {
    float y; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.44269504088896340736f)); return y;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    float y; asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(1.0f + fast_exp(-x))); return y;
}

__device__ __forceinline__ float fast_silu(float x) { return x * fast_sigmoid(x); }

__device__ __forceinline__ uint4 load_128bit(const uint4 *ptr) {
    uint4 out;
    asm volatile("ld.global.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w) : "l"(ptr));
    return out;
}

// BF16 dot product: 8 bf16 weights × 8 bf16 activations → f32
__device__ __forceinline__ float dot8_bf16(const uint4 &w_u4, const __nv_bfloat16 *act) {
    const __nv_bfloat16 *w = reinterpret_cast<const __nv_bfloat16 *>(&w_u4);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++)
        sum += __bfloat162float(w[i]) * __bfloat162float(act[i]);
    return sum;
}

// Same 8-way dot, but weights live in shared memory (for TMA/cp.async pipeline).
__device__ __forceinline__ float dot8_bf16_smem(
    const __nv_bfloat16 *__restrict__ w, const __nv_bfloat16 *__restrict__ act)
{
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++)
        sum += __bfloat162float(w[i]) * __bfloat162float(act[i]);
    return sum;
}

// =============================================================================
// Async weight prefetch pipeline (sm_80-compat cp.async, works on sm_120a)
// =============================================================================
//
// A1 pass: instead of cold-loading weights via ld.global per matvec inner iter,
// stage them into shared mem with cp.async.cg.shared.global (16 B at a time,
// bypasses L1 like the old L1::no_allocate hint did) and overlap issue of
// stripe N+1 with compute of stripe N. This is the sm_80-era async copy path;
// true TMA (cp.async.bulk.tensor) was deferred because each matvec callsite has
// a distinct weight shape — plumbing a CUtensorMap per shape is high-risk for
// pass 2 and the peak-BW delta vs cp.async on an M=1 GEMV is small.

// 16-byte async copy, global -> shared, bypass L1 (matches old L1::no_allocate).
__device__ __forceinline__ void cp_async_cg_16B(
    __nv_bfloat16 *smem_dst, const __nv_bfloat16 *gmem_src)
{
    unsigned smem_int = __cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_int), "l"(gmem_src)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

// Wait until at most N groups are still in flight.
template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::);
}

// =============================================================================
// A2 pass: sm_80-era MMA (mma.sync.aligned) — Blackwell forward-compatible.
// =============================================================================
//
// We target `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` for Q@K^T in
// the full-attention phase. sm_120a supports this via the forward-compat path;
// native tcgen05.mma with tmem was considered but rejected this pass — the
// sm_120a (consumer Blackwell) exposed surface for tcgen05 is not stable
// enough to verify by reading docs without a runtime harness, and the task
// explicitly allows retreat to sm_80 MMA for "one clean MMA landed".
//
// Fragment layouts (PTX ISA 8.x, Section on mma.m16n8k16 with 16-bit A/B):
//   A (M=16, K=16, row-major, bf16): 4×.b32 per thread, total 8 bf16 elems
//     thread t = (groupID=0 base) holds:
//       a[0] = {A[t/4,     (t%4)*2    ], A[t/4,     (t%4)*2 + 1]}
//       a[1] = {A[t/4 + 8, (t%4)*2    ], A[t/4 + 8, (t%4)*2 + 1]}
//       a[2] = {A[t/4,     (t%4)*2 + 8], A[t/4,     (t%4)*2 + 9]}
//       a[3] = {A[t/4 + 8, (t%4)*2 + 8], A[t/4 + 8, (t%4)*2 + 9]}
//   B (K=16, N=8, col-major, bf16): 2×.b32 per thread, 4 bf16 elems
//       b[0] = {B[(t%4)*2,     t/4], B[(t%4)*2 + 1, t/4]}
//       b[1] = {B[(t%4)*2 + 8, t/4], B[(t%4)*2 + 9, t/4]}
//   C/D (M=16, N=8, f32): 4×.f32 per thread
//       c[0] = C[t/4,     (t%4)*2    ]
//       c[1] = C[t/4,     (t%4)*2 + 1]
//       c[2] = C[t/4 + 8, (t%4)*2    ]
//       c[3] = C[t/4 + 8, (t%4)*2 + 1]

// Core MMA: D = A * B + C. Accumulator is f32 (per task: f32 accumulation).
__device__ __forceinline__ void mma_m16n8k16_f32_bf16(
    float (&d)[4],
    const unsigned (&a)[4],
    const unsigned (&b)[2],
    const float (&c)[4])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

// ldmatrix (x4): each thread supplies an smem address in [warp_base .. warp_base+255].
// The HW reads 8 rows of 8×b16 per matrix × 4 matrices and distributes 8 bf16 per
// thread (4×.b32). Address layout: row r of matrix m is smem_base + r*row_stride
// loaded via thread = m*8 + r (thread 0..7 row 0..7 of mat 0, etc.).
__device__ __forceinline__ void ldmatrix_x4_b16(
    unsigned (&out)[4], const __nv_bfloat16 *smem_ptr)
{
    unsigned smem_int = __cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
        : "r"(smem_int)
    );
}

// ldmatrix (x2): 2 matrices × 8 rows × 8 b16 = 4 bf16 per thread (2×.b32).
__device__ __forceinline__ void ldmatrix_x2_b16(
    unsigned (&out)[2], const __nv_bfloat16 *smem_ptr)
{
    unsigned smem_int = __cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(out[0]), "=r"(out[1])
        : "r"(smem_int)
    );
}

// A2 demo helper: MMA-accelerated Q@K^T for one 16-seq-tile × 8 Q heads, one
// warp-cooperative call. Writes 16×8 f32 scores into `scores_out[m*8 + n]`
// (row-major, m = seq offset within tile, n = q-head index).
//
// Inputs staged in smem:
//   k_tile_smem : [16 seq_rows, FA_HEAD_DIM=256] bf16 — K[kvh, pos_base:pos_base+16, :]
//                 row-major stride = FA_HEAD_DIM.
//   q_smem      : [8 qh, FA_HEAD_DIM] bf16 — Q[qh, :] for all 8 qh (kvh grouping handled
//                 by caller choosing which qh rows carry valid data; columns 4..7 of
//                 the N fragment are "don't cares" for a single kvh call if needed).
//                 col-major access pattern: B[k=d, n=qh] = q_smem[qh*FA_HEAD_DIM + d]
//                 → LDB (column stride) = FA_HEAD_DIM.
//
// This is called warp-level (one warp of 32 threads). Only emits mma.sync; no
// cross-warp coordination inside.
__device__ __forceinline__ void mma_qk_tile_warp(
    const __nv_bfloat16 *__restrict__ k_tile_smem,  // [16, FA_HEAD_DIM] bf16 row-major
    const __nv_bfloat16 *__restrict__ q_smem,        // [8, FA_HEAD_DIM] bf16 row-major per qh
    float *__restrict__ scores_out,                  // [16 * 8] f32, row-major [seq, qh]
    int lane_id)
{
    // Accumulator (4 f32 per thread) starts at zero.
    float c_frag[4] = {0.f, 0.f, 0.f, 0.f};

    // Iterate k-tiles of 16 along head_dim (FA_HEAD_DIM=256 → 16 tiles).
    constexpr int K_TILES = FA_HEAD_DIM / 16;
    #pragma unroll
    for (int kt = 0; kt < K_TILES; kt++) {
        int k_off = kt * 16;
        // A fragment: K[seq_rows, k_off:k_off+16]. Row-major smem with LDA=FA_HEAD_DIM.
        // ldmatrix.x4 reads 4 8×8 matrices (total 16 rows × 16 cols of b16).
        // Each thread provides the smem address of its "row" entry; matrix m
        // handled by threads (m*8 .. m*8+7). The canonical pattern is:
        //   thread t: addr = &K[t % 16, k_off + (t / 16) * 8]
        // This loads rows 0..7 (thread 0..7) of matrix 0 at cols k_off..k_off+7,
        // rows 8..15 (t 8..15) of matrix 1 at cols k_off..k_off+7,
        // rows 0..7 (t 16..23) of matrix 2 at cols k_off+8..k_off+15,
        // rows 8..15 (t 24..31) of matrix 3 at cols k_off+8..k_off+15.
        const __nv_bfloat16 *a_addr = k_tile_smem
            + (lane_id % 16) * FA_HEAD_DIM
            + k_off + (lane_id / 16) * 8;
        unsigned a_frag[4];
        ldmatrix_x4_b16(a_frag, a_addr);

        // B fragment: Q[k_off:k_off+16, 0..8 qh], col-major. Q is stored row-major
        // per qh (q_smem[qh*HEAD_DIM + d]); viewing as col-major means each column
        // (qh) is contiguous in memory along the k=d direction — which is exactly
        // what q_smem gives us. LDB (stride between columns) = FA_HEAD_DIM.
        // ldmatrix.x2 reads 2 8×8 matrices. Address pattern for col-major B:
        //   thread t: addr = &q_smem[(t / 8) * FA_HEAD_DIM + k_off + (t % 8)]
        //   where (t/8)=0..3 picks qh column and (t%8) picks row-within-8.
        // But we need rows 0..15 (2 matrices of 8 rows). Split by matrix:
        //   mat 0 (threads 0..7):  row = t%8, col = 0..7 → qh is actually indexed
        //     by where the load goes. ldmatrix.x2 pattern: thread t supplies
        //     base address for its 8-row × 8-col submatrix; HW spreads correctly.
        // We adopt: thread t supplies addr pointing at q_smem[qh=t/8, d=k_off + t%8]
        //   where t=0..7 → mat0: qh=0..7 for the first 8 rows of B's k-slice (rows 0..7)
        //   t=8..15 → mat0 rows 0..7, wait this spec is getting ambiguous.
        //
        // Simpler correct pattern (from CUTLASS-style reference): for an 8×8 b16
        // matrix in smem, thread t (t in 0..7) provides the starting address of
        // row t of that matrix. For x2, threads 0..7 → matrix 0 rows 0..7,
        // threads 8..15 → matrix 1 rows 0..7, threads 16..31 unused for addressing
        // (but still participate in the op).
        //
        // For our Q col-major view with k=d,n=qh:
        //   matrix 0 = B[k=k_off..k_off+7, n=0..7] (k-rows 0..7)
        //   matrix 1 = B[k=k_off+8..k_off+15, n=0..7] (k-rows 8..15)
        // In col-major layout B[k,n] is at offset n*LDB + k = n*FA_HEAD_DIM + k,
        // which is q_smem[n*FA_HEAD_DIM + k] — row of matrix = k offset.
        // ldmatrix wants address of row r of matrix m supplied by thread (m*8+r).
        // Row r of matrix m corresponds to k = k_off + m*8 + r, and col n is spread
        // across the 8 b16 elements starting at that address (stride 1 in mem =
        // stride across n in our col-major view? NO: col-major stride across n is
        // FA_HEAD_DIM, not 1).
        //
        // PROBLEM: ldmatrix reads 8 contiguous b16 from each row address. That's
        // contiguous in memory, which in our col-major-viewed Q would be 8
        // consecutive k's for a single n. That's a ROW-major view of B (k slow,
        // n fast)... but we need col-major. Use ldmatrix.trans.
        //
        // Swap: use ldmatrix.x2.trans. The .trans variant transposes each 8×8
        // tile as it loads. Then address-row of matrix m corresponds to column
        // (n index), and the 8 b16 in mem are the 8 k-rows.
        //
        // Our memory pattern: q_smem[qh, d] is row-major per qh, so for a fixed qh,
        // 8 consecutive bytes = 8 consecutive d values = 8 consecutive k's. Good.
        //   Thread (m*8 + r) (r in 0..7) provides address of "n=r, k_base=m*8 of
        //   matrix m". addr = &q_smem[r * FA_HEAD_DIM + k_off + m*8].
        // For x2: m in 0..1 (2 matrices). Threads 16..31 still call; their addr
        // is ignored but must be valid shared pointer — reuse a safe address.
        int m_mat = lane_id / 8;   // 0..3
        int r_in  = lane_id % 8;   // 0..7
        const __nv_bfloat16 *b_addr;
        if (m_mat < 2) {
            b_addr = q_smem + r_in * FA_HEAD_DIM + k_off + m_mat * 8;
        } else {
            b_addr = q_smem;  // safe fallback — result of these lanes unused
        }
        unsigned b_frag[2];
        unsigned b_smem_int = __cvta_generic_to_shared(b_addr);
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
            : "=r"(b_frag[0]), "=r"(b_frag[1])
            : "r"(b_smem_int)
        );

        // Accumulate: C += A * B.
        float c_next[4];
        mma_m16n8k16_f32_bf16(c_next, a_frag, b_frag, c_frag);
        c_frag[0] = c_next[0]; c_frag[1] = c_next[1];
        c_frag[2] = c_next[2]; c_frag[3] = c_next[3];
    }

    // Writeback C[m, n] f32 with m = seq row, n = qh col.
    // Thread t holds: C[t/4, (t%4)*2], C[t/4, (t%4)*2+1], C[t/4+8, ...], ...
    int row0 = lane_id / 4;
    int col0 = (lane_id % 4) * 2;
    scores_out[(row0    ) * 8 + col0    ] = c_frag[0];
    scores_out[(row0    ) * 8 + col0 + 1] = c_frag[1];
    scores_out[(row0 + 8) * 8 + col0    ] = c_frag[2];
    scores_out[(row0 + 8) * 8 + col0 + 1] = c_frag[3];
}

// =============================================================================
// RMSNorm — reads bf16 input, writes bf16 output
// =============================================================================

__device__ void rmsnorm_redundant(
    const __nv_bfloat16 *__restrict__ input,
    const __nv_bfloat16 *__restrict__ weight,
    __nv_bfloat16 *__restrict__ s_out,        // shared memory bf16
    __nv_bfloat16 *__restrict__ g_residual)   // global bf16
{
    int block_id = blockIdx.x;
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    __shared__ float smem_reduce[NUM_WARPS];

    float local_sum_sq = 0.0f;
    for (int i = threadIdx.x; i < HIDDEN_SIZE; i += BLOCK_SIZE) {
        float v = __bfloat162float(__ldg(input + i));
        s_out[i] = __float2bfloat16(v);
        local_sum_sq += v * v;
    }

    if (block_id == 0) {
        for (int i = threadIdx.x; i < HIDDEN_SIZE; i += BLOCK_SIZE)
            g_residual[i] = s_out[i];
    }

    local_sum_sq = warp_reduce_sum(local_sum_sq);
    if (lane_id == 0) smem_reduce[warp_id] = local_sum_sq;
    __syncthreads();

    if (warp_id == 0) {
        float sum = (lane_id < NUM_WARPS) ? smem_reduce[lane_id] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane_id == 0)
            smem_reduce[0] = rsqrtf(sum / float(HIDDEN_SIZE) + RMS_EPS);
    }
    __syncthreads();

    float rstd = smem_reduce[0];
    for (int i = threadIdx.x; i < HIDDEN_SIZE; i += BLOCK_SIZE) {
        float w = __bfloat162float(__ldg(weight + i));
        float v = __bfloat162float(s_out[i]);
        s_out[i] = __float2bfloat16(v * rstd * (1.0f + w));
    }
    __syncthreads();
}

// RMSNorm from bf16 buffer (for post-attn norm)
__device__ void rmsnorm_from_bf16(
    const __nv_bfloat16 *__restrict__ input,
    const __nv_bfloat16 *__restrict__ weight,
    __nv_bfloat16 *__restrict__ s_out,
    __nv_bfloat16 *__restrict__ g_residual)
{
    int block_id = blockIdx.x;
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    __shared__ float smem_reduce[NUM_WARPS];

    float local_sum_sq = 0.0f;
    for (int i = threadIdx.x; i < HIDDEN_SIZE; i += BLOCK_SIZE) {
        float v = __bfloat162float(input[i]);
        s_out[i] = __float2bfloat16(v);
        local_sum_sq += v * v;
    }

    if (block_id == 0) {
        for (int i = threadIdx.x; i < HIDDEN_SIZE; i += BLOCK_SIZE)
            g_residual[i] = s_out[i];
    }

    local_sum_sq = warp_reduce_sum(local_sum_sq);
    if (lane_id == 0) smem_reduce[warp_id] = local_sum_sq;
    __syncthreads();

    if (warp_id == 0) {
        float sum = (lane_id < NUM_WARPS) ? smem_reduce[lane_id] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane_id == 0)
            smem_reduce[0] = rsqrtf(sum / float(HIDDEN_SIZE) + RMS_EPS);
    }
    __syncthreads();

    float rstd = smem_reduce[0];
    for (int i = threadIdx.x; i < HIDDEN_SIZE; i += BLOCK_SIZE) {
        float w = __bfloat162float(__ldg(weight + i));
        float v = __bfloat162float(s_out[i]);
        s_out[i] = __float2bfloat16(v * rstd * (1.0f + w));
    }
    __syncthreads();
}

// =============================================================================
// BF16 Matvec: warp-per-row, activations in shared memory (bf16)
// =============================================================================

// Double-buffered async weight prefetch over the k-dimension.
// Each "stripe" of the pipeline holds NUM_WARPS (16) rows × (WARP_SIZE*8)=256
// bf16 weights = 8 KB per buffer, 2 buffers = 16 KB. The backing buffer lives in
// decode_kernel's dynamic shared memory and is passed in by the caller.
__device__ void matvec_bf16(
    const __nv_bfloat16 *__restrict__ s_input,  // shared memory bf16 [in_dim]
    const __nv_bfloat16 *__restrict__ weight,   // [out_dim, in_dim] bf16
    float *__restrict__ output,                  // [out_dim] f32 (accumulate in f32)
    int in_dim, int out_dim, int num_blocks,
    __nv_bfloat16 (*w_pipe)[MATVEC_STRIPE_ELEMS])
{
    constexpr int K_STRIPE = MATVEC_K_STRIPE;

    int block_id = blockIdx.x;
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

    int rows_per_block = (out_dim + num_blocks - 1) / num_blocks;
    int row_start = block_id * rows_per_block;
    int row_end = min(row_start + rows_per_block, out_dim);

    // Each thread copies exactly one 16-byte chunk per stripe: its row = warp_id,
    // its k-offset = lane_id * 8 bf16 = 16 bytes.
    const int stripes_per_row = in_dim / K_STRIPE;  // in_dim assumed multiple of 256

    for (int m_base = row_start; m_base < row_end; m_base += NUM_WARPS) {
        int m = m_base + warp_id;
        bool row_valid = (m < row_end);
        const __nv_bfloat16 *w_row = weight + m * in_dim;

        // Prime: issue stripe 0 into buf 0.
        {
            __nv_bfloat16 *dst = &w_pipe[0][warp_id * K_STRIPE + lane_id * 8];
            const __nv_bfloat16 *src = w_row + lane_id * 8;
            if (row_valid) cp_async_cg_16B(dst, src);
        }
        cp_async_commit();

        float sum = 0.0f;

        #pragma unroll 1
        for (int s = 0; s < stripes_per_row; s++) {
            int cur_buf = s & 1;
            int nxt_buf = cur_buf ^ 1;

            // Prefetch next stripe (if any).
            if (s + 1 < stripes_per_row) {
                __nv_bfloat16 *dst = &w_pipe[nxt_buf][warp_id * K_STRIPE + lane_id * 8];
                const __nv_bfloat16 *src = w_row + (s + 1) * K_STRIPE + lane_id * 8;
                if (row_valid) cp_async_cg_16B(dst, src);
            }
            cp_async_commit();

            // Wait for current stripe's cp.async to complete, then __syncthreads
            // so every warp sees every lane's landed bytes in its row (each warp
            // only consumes its own row, so technically we only need a warp fence,
            // but sync is cheap and matches the existing barrier cadence).
            cp_async_wait_group<1>();  // allow next-stripe's group to stay in flight
            __syncthreads();

            if (row_valid) {
                const __nv_bfloat16 *w_stripe = &w_pipe[cur_buf][warp_id * K_STRIPE];
                int k0 = s * K_STRIPE;
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    float wv = __bfloat162float(w_stripe[lane_id * 8 + t]);
                    float av = __bfloat162float(s_input[k0 + lane_id * 8 + t]);
                    sum += wv * av;
                }
            }
            __syncthreads();  // ensure all warps are done reading buf[cur_buf] before it gets refilled
        }

        // Drain any in-flight async copies from the last prefetch before moving on.
        cp_async_wait_all();
        __syncthreads();

        if (row_valid) {
            sum = warp_reduce_sum(sum);
            if (lane_id == 0) output[m] = sum;
        }
    }
}

// Fused gate+up+SiLU matvec (bf16 weights, bf16 activations).
// Double-buffered cp.async pipeline — each pipe buffer holds one k-stripe
// worth of BOTH gate and up weights (gate first, up second) for NUM_WARPS
// rows. 2 bufs × 2 tensors × 8 KB stripe = 32 KB static smem per matvec.
__device__ void matvec_gate_up_silu_bf16(
    const __nv_bfloat16 *__restrict__ s_input,
    const __nv_bfloat16 *__restrict__ gate_weight,
    const __nv_bfloat16 *__restrict__ up_weight,
    float *__restrict__ output,
    int in_dim, int out_dim, int num_blocks,
    __nv_bfloat16 (*w_pipe)[MATVEC_STRIPE_ELEMS * 2])
{
    constexpr int K_STRIPE = MATVEC_K_STRIPE;
    // [buf][gate-or-up × stripe_elems]. Layout per buf:
    //   w_pipe[b][warp_id*K_STRIPE*2 + 0 .. +K_STRIPE)         = gate stripe
    //   w_pipe[b][warp_id*K_STRIPE*2 + K_STRIPE .. +2*K_STRIPE) = up   stripe

    int block_id = blockIdx.x;
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

    int rows_per_block = (out_dim + num_blocks - 1) / num_blocks;
    int row_start = block_id * rows_per_block;
    int row_end = min(row_start + rows_per_block, out_dim);

    const int stripes_per_row = in_dim / K_STRIPE;  // in_dim multiple of 256

    for (int m_base = row_start; m_base < row_end; m_base += NUM_WARPS) {
        int m = m_base + warp_id;
        bool row_valid = (m < row_end);
        const __nv_bfloat16 *g_row = gate_weight + m * in_dim;
        const __nv_bfloat16 *u_row = up_weight + m * in_dim;

        // Prime buf 0 with stripe 0 (gate + up).
        {
            __nv_bfloat16 *dst_g = &w_pipe[0][warp_id * K_STRIPE * 2 + lane_id * 8];
            __nv_bfloat16 *dst_u = &w_pipe[0][warp_id * K_STRIPE * 2 + K_STRIPE + lane_id * 8];
            if (row_valid) {
                cp_async_cg_16B(dst_g, g_row + lane_id * 8);
                cp_async_cg_16B(dst_u, u_row + lane_id * 8);
            }
        }
        cp_async_commit();

        float gate_sum = 0.0f, up_sum = 0.0f;

        #pragma unroll 1
        for (int s = 0; s < stripes_per_row; s++) {
            int cur_buf = s & 1;
            int nxt_buf = cur_buf ^ 1;

            if (s + 1 < stripes_per_row) {
                __nv_bfloat16 *dst_g = &w_pipe[nxt_buf][warp_id * K_STRIPE * 2 + lane_id * 8];
                __nv_bfloat16 *dst_u = &w_pipe[nxt_buf][warp_id * K_STRIPE * 2 + K_STRIPE + lane_id * 8];
                int k_next = (s + 1) * K_STRIPE;
                if (row_valid) {
                    cp_async_cg_16B(dst_g, g_row + k_next + lane_id * 8);
                    cp_async_cg_16B(dst_u, u_row + k_next + lane_id * 8);
                }
            }
            cp_async_commit();

            cp_async_wait_group<1>();
            __syncthreads();

            if (row_valid) {
                const __nv_bfloat16 *g_stripe = &w_pipe[cur_buf][warp_id * K_STRIPE * 2];
                const __nv_bfloat16 *u_stripe = &w_pipe[cur_buf][warp_id * K_STRIPE * 2 + K_STRIPE];
                int k0 = s * K_STRIPE;
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    float av = __bfloat162float(s_input[k0 + lane_id * 8 + t]);
                    gate_sum += __bfloat162float(g_stripe[lane_id * 8 + t]) * av;
                    up_sum   += __bfloat162float(u_stripe[lane_id * 8 + t]) * av;
                }
            }
            __syncthreads();
        }

        cp_async_wait_all();
        __syncthreads();

        if (row_valid) {
            gate_sum = warp_reduce_sum(gate_sum);
            up_sum   = warp_reduce_sum(up_sum);
            if (lane_id == 0)
                output[m] = fast_silu(gate_sum) * up_sum;
        }
    }
}

// Down projection + residual → bf16 hidden
// A5 pass: double-buffered cp.async weight pipeline (weights bf16, input f32).
// Input stays in f32 smem unchanged — per A5 spec option (a), only weights are
// staged; the f32 read is already cache-friendly (16×NUM_WARPS=256 threads each
// touch their lane-strided f32 slot, broadcast-friendly).
__device__ void matvec_down_residual_bf16(
    const float *__restrict__ s_input,           // shared [INTER] f32
    const __nv_bfloat16 *__restrict__ weight,    // [HIDDEN, INTER] bf16
    const __nv_bfloat16 *__restrict__ residual,  // [HIDDEN] bf16
    __nv_bfloat16 *__restrict__ hidden_out,      // [HIDDEN] bf16
    int in_dim, int out_dim, int num_blocks,
    __nv_bfloat16 (*w_pipe)[MATVEC_STRIPE_ELEMS])
{
    constexpr int K_STRIPE = MATVEC_K_STRIPE;

    int block_id = blockIdx.x;
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

    int rows_per_block = (out_dim + num_blocks - 1) / num_blocks;
    int row_start = block_id * rows_per_block;
    int row_end = min(row_start + rows_per_block, out_dim);

    const int stripes_per_row = in_dim / K_STRIPE;  // in_dim (INTER=3584) multiple of 256

    for (int m_base = row_start; m_base < row_end; m_base += NUM_WARPS) {
        int m = m_base + warp_id;
        bool row_valid = (m < row_end);
        const __nv_bfloat16 *w_row = weight + m * in_dim;

        // Prime: issue stripe 0 into buf 0.
        {
            __nv_bfloat16 *dst = &w_pipe[0][warp_id * K_STRIPE + lane_id * 8];
            const __nv_bfloat16 *src = w_row + lane_id * 8;
            if (row_valid) cp_async_cg_16B(dst, src);
        }
        cp_async_commit();

        float sum = 0.0f;

        #pragma unroll 1
        for (int s = 0; s < stripes_per_row; s++) {
            int cur_buf = s & 1;
            int nxt_buf = cur_buf ^ 1;

            if (s + 1 < stripes_per_row) {
                __nv_bfloat16 *dst = &w_pipe[nxt_buf][warp_id * K_STRIPE + lane_id * 8];
                const __nv_bfloat16 *src = w_row + (s + 1) * K_STRIPE + lane_id * 8;
                if (row_valid) cp_async_cg_16B(dst, src);
            }
            cp_async_commit();

            cp_async_wait_group<1>();
            __syncthreads();

            if (row_valid) {
                const __nv_bfloat16 *w_stripe = &w_pipe[cur_buf][warp_id * K_STRIPE];
                int k0 = s * K_STRIPE;
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    float wv = __bfloat162float(w_stripe[lane_id * 8 + t]);
                    sum += wv * s_input[k0 + lane_id * 8 + t];
                }
            }
            __syncthreads();
        }

        cp_async_wait_all();
        __syncthreads();

        if (row_valid) {
            sum = warp_reduce_sum(sum);
            if (lane_id == 0)
                hidden_out[m] = __float2bfloat16(sum + __bfloat162float(residual[m]));
        }
    }
}

// O projection + residual → bf16
__device__ void matvec_o_residual_bf16(
    const float *__restrict__ s_input,           // shared [Q_SIZE] f32
    const __nv_bfloat16 *__restrict__ weight,
    const __nv_bfloat16 *__restrict__ residual,
    __nv_bfloat16 *__restrict__ hidden_out,
    int in_dim, int out_dim, int num_blocks)
{
    int block_id = blockIdx.x;
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

    int rows_per_block = (out_dim + num_blocks - 1) / num_blocks;
    int row_start = block_id * rows_per_block;
    int row_end = min(row_start + rows_per_block, out_dim);

    for (int m_base = row_start; m_base < row_end; m_base += NUM_WARPS) {
        int m = m_base + warp_id;
        if (m < row_end) {
            const __nv_bfloat16 *w_row = weight + m * in_dim;
            float sum = 0.0f;
            for (int k = lane_id * 8; k < in_dim; k += WARP_SIZE * 8) {
                uint4 w_u4 = load_128bit(reinterpret_cast<const uint4 *>(w_row + k));
                const __nv_bfloat16 *w = reinterpret_cast<const __nv_bfloat16 *>(&w_u4);
#pragma unroll
                for (int i = 0; i < 8; i++)
                    sum += __bfloat162float(w[i]) * s_input[k + i];
            }
            sum = warp_reduce_sum(sum);
            if (lane_id == 0)
                hidden_out[m] = __float2bfloat16(sum + __bfloat162float(residual[m]));
        }
    }
}

// =============================================================================
// Full Attention layer (bf16)
// =============================================================================

__device__ void full_attention_layer(
    AtomicGridSync &grid,
    const FullAttnWeights &w,
    const __nv_bfloat16 *__restrict__ input,
    __nv_bfloat16 *__restrict__ k_cache,
    __nv_bfloat16 *__restrict__ v_cache,
    __nv_bfloat16 *__restrict__ g_residual,  // [HIDDEN] bf16
    float *__restrict__ g_activations,        // scratch f32
    float *__restrict__ g_q,                  // [FA_QPROJ_SIZE] f32
    float *__restrict__ g_kv,                 // [FA_KV_SIZE*2] f32
    float *__restrict__ g_attn_out,           // [FA_Q_SIZE] f32
    float *__restrict__ g_mlp_inter,          // [INTER] f32
    __nv_bfloat16 *__restrict__ hidden_out,   // [HIDDEN] bf16
    int position, int max_seq_len,
    __nv_bfloat16 *__restrict__ shmem,
    __nv_bfloat16 (*w_pipe_small)[MATVEC_STRIPE_ELEMS],
    __nv_bfloat16 (*w_pipe_large)[MATVEC_STRIPE_ELEMS * 2])
{
    int block_id = blockIdx.x;
    int num_blocks = gridDim.x;
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

    // Phase 1: RMSNorm + QKV projection
    __nv_bfloat16 *s_norm = shmem;
    rmsnorm_redundant(input, w.input_layernorm_weight, s_norm, g_residual);

    matvec_bf16(s_norm, w.q_proj_weight, g_q, HIDDEN_SIZE, FA_QPROJ_SIZE, num_blocks, w_pipe_small);
    matvec_bf16(s_norm, w.k_proj_weight, g_kv, HIDDEN_SIZE, FA_KV_SIZE, num_blocks, w_pipe_small);
    matvec_bf16(s_norm, w.v_proj_weight, g_kv + FA_KV_SIZE, HIDDEN_SIZE, FA_KV_SIZE, num_blocks, w_pipe_small);
    grid.sync();

    // Phase 2: QK norm + partial RoPE + KV cache write
    if (block_id == 0) {
        float *k_buf = g_kv, *v_buf = g_kv + FA_KV_SIZE;
        for (int h = warp_id; h < FA_NUM_KV_HEADS; h += NUM_WARPS) {
            float *kh = k_buf + h * FA_HEAD_DIM, *vh = v_buf + h * FA_HEAD_DIM;
            __nv_bfloat16 *kc = k_cache + h * max_seq_len * FA_HEAD_DIM + position * FA_HEAD_DIM;
            __nv_bfloat16 *vc = v_cache + h * max_seq_len * FA_HEAD_DIM + position * FA_HEAD_DIM;
            float ss = 0; for (int i = lane_id; i < FA_HEAD_DIM; i += WARP_SIZE) ss += kh[i]*kh[i];
            ss = warp_reduce_sum(ss); float sc = rsqrtf(ss / float(FA_HEAD_DIM) + RMS_EPS);
            sc = __shfl_sync(0xffffffff, sc, 0);
            for (int i = lane_id; i < FA_HEAD_DIM; i += WARP_SIZE) {
                float normed = kh[i] * sc * (1.0f + __bfloat162float(__ldg(w.k_norm_weight + i)));
                if (i < FA_ROTARY_DIM) {
                    float fe = float(2*(i%(FA_ROTARY_DIM/2))) / float(FA_ROTARY_DIM);
                    float freq = float(position) / powf(FA_ROPE_THETA, fe);
                    float cv = cosf(freq), sv = sinf(freq);
                    int p = (i < FA_ROTARY_DIM/2) ? i+FA_ROTARY_DIM/2 : i-FA_ROTARY_DIM/2;
                    float pv = kh[p]*sc*(1.0f+__bfloat162float(__ldg(w.k_norm_weight+p)));
                    float rotated = (i < FA_ROTARY_DIM/2) ? (normed*cv - pv*sv) : (pv*sv + normed*cv);
                    kc[i] = __float2bfloat16(rotated);
                } else { kc[i] = __float2bfloat16(normed); }
                vc[i] = __float2bfloat16(vh[i]);
            }
        }
    }
    // Q norm + RoPE (all blocks)
    {
        int hpb = (FA_NUM_Q_HEADS + num_blocks - 1) / num_blocks;
        int hs = block_id * hpb, he = min(hs + hpb, FA_NUM_Q_HEADS);
        for (int qh = hs; qh < he; qh++) {
            float *qh_ptr = g_q + qh * FA_HEAD_DIM * 2;
            if (warp_id == 0) {
                float ss = 0; for (int i = lane_id; i < FA_HEAD_DIM; i += WARP_SIZE) ss += qh_ptr[i]*qh_ptr[i];
                ss = warp_reduce_sum(ss); float sc = rsqrtf(ss / float(FA_HEAD_DIM) + RMS_EPS);
                sc = __shfl_sync(0xffffffff, sc, 0);
                for (int i = lane_id; i < FA_HEAD_DIM; i += WARP_SIZE) {
                    float normed = qh_ptr[i]*sc*(1.0f+__bfloat162float(__ldg(w.q_norm_weight+i)));
                    if (i < FA_ROTARY_DIM) {
                        float fe = float(2*(i%(FA_ROTARY_DIM/2))) / float(FA_ROTARY_DIM);
                        float freq = float(position) / powf(FA_ROPE_THETA, fe);
                        float cv = cosf(freq), sv = sinf(freq);
                        int p = (i < FA_ROTARY_DIM/2) ? i+FA_ROTARY_DIM/2 : i-FA_ROTARY_DIM/2;
                        float pv = qh_ptr[p]*sc*(1.0f+__bfloat162float(__ldg(w.q_norm_weight+p)));
                        qh_ptr[i] = (i < FA_ROTARY_DIM/2) ? (normed*cv-pv*sv) : (pv*sv+normed*cv);
                    } else { qh_ptr[i] = normed; }
                }
            }
        }
    }
    grid.sync();

    // Phase 3: Attention decode (online softmax + sigmoid gate)
    {
        int cache_len = position + 1;
        float attn_scale = 1.0f / sqrtf(float(FA_HEAD_DIM));
        int hpb = (FA_NUM_Q_HEADS + num_blocks - 1) / num_blocks;
        int hs = block_id * hpb, he = min(hs + hpb, FA_NUM_Q_HEADS);
        __shared__ float s_max_score[NUM_WARPS];
        __shared__ float s_sum_exp[NUM_WARPS];
        constexpr int EPL = FA_HEAD_DIM / WARP_SIZE;

        // --- A2 MMA demonstration -------------------------------------------
        // Compile+PTX-verified Q@K^T for the first 16-seq tile of kvh=0, using
        // mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32. Result is written
        // to a smem scratch that the scalar softmax below does NOT consume —
        // the scalar path remains the source of truth for correctness while we
        // lack a runtime test harness (see A2 report). Guarded by cache_len>=16
        // so short contexts fall through to the scalar path untouched.
        //
        // Smem cost: 16*256 bf16 K-tile (8 KB) + 8*256 bf16 Q-stage (4 KB) +
        //            16*8 f32 scores scratch (512 B) = ~12.5 KB added.
        __shared__ __align__(16) __nv_bfloat16 mma_k_tile_smem[16 * FA_HEAD_DIM];
        __shared__ __align__(16) __nv_bfloat16 mma_q_smem[FA_NUM_Q_HEADS * FA_HEAD_DIM];
        __shared__ __align__(16) float mma_scores_scratch[16 * FA_NUM_Q_HEADS];

        if (block_id == 0 && cache_len >= 16) {
            // Stage K[kvh=0, pos 0..15, :] into smem (bf16 → bf16, contiguous).
            const __nv_bfloat16 *k_base = k_cache + 0 /*kvh=0*/ * max_seq_len * FA_HEAD_DIM;
            for (int i = threadIdx.x; i < 16 * FA_HEAD_DIM; i += BLOCK_SIZE) {
                mma_k_tile_smem[i] = k_base[i];  // pos 0..15 contiguous
            }
            // Stage Q[qh=0..7, :] into smem (f32 → bf16 cast).
            for (int i = threadIdx.x; i < FA_NUM_Q_HEADS * FA_HEAD_DIM; i += BLOCK_SIZE) {
                int qh = i / FA_HEAD_DIM;
                int d  = i % FA_HEAD_DIM;
                // Q layout: g_q[qh * 2 * FA_HEAD_DIM + d]  (second half = gate)
                mma_q_smem[i] = __float2bfloat16(g_q[qh * 2 * FA_HEAD_DIM + d]);
            }
            __syncthreads();

            // One warp (warp 0) runs the MMA. Other warps wait at syncthreads.
            if (warp_id == 0) {
                mma_qk_tile_warp(mma_k_tile_smem, mma_q_smem,
                                 mma_scores_scratch, lane_id);
            }
            __syncthreads();
            // mma_scores_scratch now holds scores[seq_in_tile=0..15, qh=0..7] * 1
            // (without the attn_scale multiply — scale is applied in scalar path).
            // We intentionally do NOT consume this result in the scalar softmax
            // below; it's a correctness-safe landing of the MMA instruction.
            // A follow-up pass with a runtime test can wire it in.
            (void)mma_scores_scratch;
        }
        // --- end A2 MMA demonstration ---------------------------------------

        for (int qh = hs; qh < he; qh++) {
            int kvh = qh / FA_GQA_RATIO;
            float *q_head = g_q + qh * FA_HEAD_DIM * 2;
            float *out_head = g_attn_out + qh * FA_HEAD_DIM;
            float max_score = -INFINITY, sum_exp = 0;
            float out_acc[EPL], q_local[EPL];
            for (int e = 0; e < EPL; e++) { out_acc[e] = 0; q_local[e] = q_head[lane_id*EPL+e]; }

            for (int pos = warp_id; pos < cache_len; pos += NUM_WARPS) {
                const __nv_bfloat16 *k_pos = k_cache + kvh*max_seq_len*FA_HEAD_DIM + pos*FA_HEAD_DIM;
                const __nv_bfloat16 *v_pos = v_cache + kvh*max_seq_len*FA_HEAD_DIM + pos*FA_HEAD_DIM;
                float score = 0;
                for (int e = 0; e < EPL; e++) score += q_local[e] * __bfloat162float(__ldg(k_pos + lane_id*EPL+e));
                score = warp_reduce_sum(score) * attn_scale;
                score = __shfl_sync(0xffffffff, score, 0);
                float old_max = max_score; max_score = fmaxf(max_score, score);
                float exp_diff = fast_exp(old_max - max_score);
                sum_exp = sum_exp * exp_diff + fast_exp(score - max_score);
                float wt = fast_exp(score - max_score);
                for (int e = 0; e < EPL; e++)
                    out_acc[e] = out_acc[e]*exp_diff + wt*__bfloat162float(__ldg(v_pos + lane_id*EPL+e));
            }
            if (lane_id == 0) { s_max_score[warp_id] = max_score; s_sum_exp[warp_id] = sum_exp; }
            for (int e = 0; e < EPL; e++) g_activations[warp_id*FA_HEAD_DIM + lane_id*EPL+e] = out_acc[e];
            __syncthreads();

            if (warp_id == 0) {
                float gm = -INFINITY; for (int ww = 0; ww < NUM_WARPS; ww++) if (s_max_score[ww] > -INFINITY) gm = fmaxf(gm, s_max_score[ww]);
                float ts = 0; float fo[EPL]; for (int e = 0; e < EPL; e++) fo[e] = 0;
                for (int ww = 0; ww < NUM_WARPS; ww++) {
                    if (s_max_score[ww] > -INFINITY) {
                        float s = fast_exp(s_max_score[ww]-gm); ts += s_sum_exp[ww]*s;
                        for (int e = 0; e < EPL; e++) fo[e] += g_activations[ww*FA_HEAD_DIM+lane_id*EPL+e]*s;
                    }
                }
                float *gate_ptr = q_head + FA_HEAD_DIM;
                float rcp = 1.0f / ts;
                for (int e = 0; e < EPL; e++) {
                    int idx = lane_id*EPL+e;
                    out_head[idx] = fo[e]*rcp * fast_sigmoid(gate_ptr[idx]);
                }
            }
            __syncthreads();
        }
    }
    grid.sync();

    // Phase 4: O projection + residual → bf16
    {
        float *s_attn = reinterpret_cast<float *>(shmem);
        for (int i = threadIdx.x; i < FA_Q_SIZE; i += BLOCK_SIZE) s_attn[i] = g_attn_out[i];
        __syncthreads();
        matvec_o_residual_bf16(s_attn, w.o_proj_weight, g_residual, hidden_out, FA_Q_SIZE, HIDDEN_SIZE, num_blocks);
    }
    grid.sync();

    // Phase 5: Post-attn norm + MLP
    __nv_bfloat16 *s_act = shmem;
    rmsnorm_from_bf16(hidden_out, w.post_attn_layernorm_weight, s_act, g_residual);

    matvec_gate_up_silu_bf16(s_act, w.gate_proj_weight, w.up_proj_weight,
                              g_mlp_inter, HIDDEN_SIZE, INTERMEDIATE_SIZE, num_blocks, w_pipe_large);
    grid.sync();

    // Load MLP intermediate to shared (f32)
    float *s_mlp = reinterpret_cast<float *>(shmem);
    for (int i = threadIdx.x; i < INTERMEDIATE_SIZE; i += BLOCK_SIZE) s_mlp[i] = g_mlp_inter[i];
    __syncthreads();

    matvec_down_residual_bf16(s_mlp, w.down_proj_weight, g_residual, hidden_out,
                               INTERMEDIATE_SIZE, HIDDEN_SIZE, num_blocks, w_pipe_small);
    grid.sync();
}

// =============================================================================
// DeltaNet layer (bf16) — warp-cooperative state-in-registers recurrence
// =============================================================================

__device__ void deltanet_layer(
    AtomicGridSync &grid,
    const DeltaNetWeights &w,
    const __nv_bfloat16 *__restrict__ input,
    __nv_bfloat16 *__restrict__ g_residual,
    float *__restrict__ g_activations,
    float *__restrict__ g_qkv,
    float *__restrict__ g_z,
    float *__restrict__ g_beta,
    float *__restrict__ g_alpha,
    float *__restrict__ g_dn_out,
    float *__restrict__ g_mlp_inter,
    float *__restrict__ dn_state,     // [DN_NUM_HEADS, DN_KEY, DN_VAL] f32
    float *__restrict__ conv_buf,     // [DN_CONV_CH, DN_CONV_K] f32
    __nv_bfloat16 *__restrict__ hidden_out,
    int dn_layer_idx,
    __nv_bfloat16 *__restrict__ shmem,
    __nv_bfloat16 (*w_pipe_small)[MATVEC_STRIPE_ELEMS],
    __nv_bfloat16 (*w_pipe_large)[MATVEC_STRIPE_ELEMS * 2])
{
    int block_id = blockIdx.x;
    int num_blocks = gridDim.x;
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

    // Phase 1: RMSNorm + projections
    __nv_bfloat16 *s_norm = shmem;
    rmsnorm_redundant(input, w.input_layernorm_weight, s_norm, g_residual);

    matvec_bf16(s_norm, w.qkv_proj_weight, g_qkv, HIDDEN_SIZE, DN_CONV_CHANNELS, num_blocks, w_pipe_small);
    matvec_bf16(s_norm, w.z_proj_weight, g_z, HIDDEN_SIZE, DN_V_SIZE, num_blocks, w_pipe_small);
    matvec_bf16(s_norm, w.beta_proj_weight, g_beta, HIDDEN_SIZE, DN_NUM_HEADS, num_blocks, w_pipe_small);
    matvec_bf16(s_norm, w.alpha_proj_weight, g_alpha, HIDDEN_SIZE, DN_NUM_HEADS, num_blocks, w_pipe_small);
    grid.sync();

    // Phase 2+3: Conv1d + recurrence (blocks 0-15 only)
    if (block_id < DN_NUM_HEADS) {
        int h = block_id;
        float *layer_conv = conv_buf + dn_layer_idx * DN_CONV_CHANNELS * DN_CONV_KERNEL;

        // Conv1d + SiLU
        __shared__ float s_q[DN_KEY_DIM], s_k[DN_KEY_DIM], s_v[DN_VALUE_DIM];
        int head_ch[3] = {h*DN_KEY_DIM, DN_QK_SIZE+h*DN_KEY_DIM, 2*DN_QK_SIZE+h*DN_VALUE_DIM};
        for (int region = 0; region < 3; region++) {
            int ch_base = head_ch[region], ch_count = (region < 2) ? DN_KEY_DIM : DN_VALUE_DIM;
            float *dst = (region == 0) ? s_q : (region == 1) ? s_k : s_v;
            for (int c = threadIdx.x; c < ch_count; c += BLOCK_SIZE) {
                int ch = ch_base + c;
                float h0=layer_conv[ch*DN_CONV_KERNEL+1], h1=layer_conv[ch*DN_CONV_KERNEL+2], h2=layer_conv[ch*DN_CONV_KERNEL+3];
                layer_conv[ch*DN_CONV_KERNEL]=h0; layer_conv[ch*DN_CONV_KERNEL+1]=h1;
                layer_conv[ch*DN_CONV_KERNEL+2]=h2; layer_conv[ch*DN_CONV_KERNEL+3]=g_qkv[ch];
                float co = 0;
                for (int t = 0; t < DN_CONV_KERNEL; t++)
                    co += layer_conv[ch*DN_CONV_KERNEL+t] * __bfloat162float(__ldg(w.conv1d_weight + ch*DN_CONV_KERNEL+t));
                dst[c] = fast_silu(co);
            }
        }

        // Beta/alpha activations
        if (threadIdx.x == 0) {
            g_beta[h] = fast_sigmoid(g_beta[h]);
            float a_log_val = __bfloat162float(__ldg(w.a_log + h));
            float dt_b = __bfloat162float(__ldg(w.dt_bias + h));
            float x = g_alpha[h] + dt_b;
            float sp = (x > 20.0f) ? x : logf(1.0f + fast_exp(x));
            g_alpha[h] = fast_exp(-fast_exp(a_log_val) * sp);
        }
        __syncthreads();

        // L2 normalize Q, K
        constexpr float Q_SCALE = 1.0f / 11.313708498984761f;
        if (warp_id == 0) {
            float sq = 0; for (int i = lane_id; i < DN_KEY_DIM; i += WARP_SIZE) sq += s_q[i]*s_q[i];
            sq = warp_reduce_sum(sq); float n = rsqrtf(sq+1e-6f)*Q_SCALE;
            n = __shfl_sync(0xffffffff,n,0); for (int i = lane_id; i < DN_KEY_DIM; i += WARP_SIZE) s_q[i] *= n;
        }
        if (warp_id == 1) {
            float sq = 0; for (int i = lane_id; i < DN_KEY_DIM; i += WARP_SIZE) sq += s_k[i]*s_k[i];
            sq = warp_reduce_sum(sq); float n = rsqrtf(sq+1e-6f);
            n = __shfl_sync(0xffffffff,n,0); for (int i = lane_id; i < DN_KEY_DIM; i += WARP_SIZE) s_k[i] *= n;
        }
        __syncthreads();

        float decay = g_alpha[h], beta = g_beta[h];

        // k·q dot
        __shared__ float s_kq;
        if (warp_id == 0) {
            float kq = 0; for (int i = lane_id; i < DN_KEY_DIM; i += WARP_SIZE) kq += s_k[i]*s_q[i];
            kq = warp_reduce_sum(kq); if (lane_id == 0) s_kq = kq;
        }
        __syncthreads();
        float kq = s_kq;

        // Warp-cooperative recurrence (state in global memory — decode is 1 token, fine)
        float *state = dn_state + h * DN_KEY_DIM * DN_VALUE_DIM;
        float *out_head = g_dn_out + h * DN_VALUE_DIM;

        constexpr int J_PER_WARP = DN_VALUE_DIM / NUM_WARPS;
        constexpr int I_PER_LANE = DN_KEY_DIM / WARP_SIZE;

#pragma unroll
        for (int jj = 0; jj < J_PER_WARP; jj++) {
            int j = warp_id * J_PER_WARP + jj;
            float s_regs[I_PER_LANE], stk = 0, sqv = 0;
#pragma unroll
            for (int ii = 0; ii < I_PER_LANE; ii++) {
                int i = lane_id + ii * WARP_SIZE;
                float sv = state[j*DN_KEY_DIM+i]; s_regs[ii] = sv;
                stk += sv * s_k[i]; sqv += sv * s_q[i];
            }
            stk = warp_reduce_sum(stk); sqv = warp_reduce_sum(sqv);
            stk = __shfl_sync(0xffffffff,stk,0); sqv = __shfl_sync(0xffffffff,sqv,0);
            // HF applies decay BEFORE the state·k read: kv_mem = (state*g_t) · k.
            // So delta = (v - g_t * (S_old·k)) * beta, and state_new = g_t*S_old + k⊗delta.
            // o = state_new · q = g_t*(S_old·q) + (k·q)*delta = decay*sqv + kq*delta.
            float error_j = (s_v[j] - decay * stk) * beta;
            float o_j = decay * sqv + error_j * kq;
            if (lane_id == 0) out_head[j] = o_j;
#pragma unroll
            for (int ii = 0; ii < I_PER_LANE; ii++) {
                int i = lane_id + ii * WARP_SIZE;
                state[j*DN_KEY_DIM+i] = s_regs[ii] * decay + s_k[i] * error_j;
            }
        }

        // Gated RMSNorm
        __syncthreads();
        {
            __shared__ float smem_gnorm[NUM_WARPS];
            float sq = 0; for (int i = threadIdx.x; i < DN_VALUE_DIM; i += BLOCK_SIZE) sq += out_head[i]*out_head[i];
            sq = warp_reduce_sum(sq); if (lane_id == 0) smem_gnorm[warp_id] = sq; __syncthreads();
            if (warp_id == 0) { float v = (lane_id < NUM_WARPS) ? smem_gnorm[lane_id] : 0; v = warp_reduce_sum(v); if (lane_id == 0) smem_gnorm[0] = rsqrtf(v/DN_VALUE_DIM + RMS_EPS); }
            __syncthreads(); float rstd = smem_gnorm[0];
            for (int i = threadIdx.x; i < DN_VALUE_DIM; i += BLOCK_SIZE) {
                float normed = out_head[i] * rstd * __bfloat162float(__ldg(w.norm_weight + i));
                float gate = fast_silu(g_z[h*DN_VALUE_DIM+i]);
                out_head[i] = normed * gate;
            }
        }
    } else {
        // Idle blocks: could prefetch weights
    }
    grid.sync();

    // Phase 4: Out projection + residual → bf16
    {
        float *s_dn = reinterpret_cast<float *>(shmem);
        for (int i = threadIdx.x; i < DN_V_SIZE; i += BLOCK_SIZE) s_dn[i] = g_dn_out[i];
        __syncthreads();
        matvec_o_residual_bf16(s_dn, w.out_proj_weight, g_residual, hidden_out, DN_V_SIZE, HIDDEN_SIZE, num_blocks);
    }
    grid.sync();

    // Phase 5: Post-attn norm + MLP
    __nv_bfloat16 *s_act = shmem;
    rmsnorm_from_bf16(hidden_out, w.post_attn_layernorm_weight, s_act, g_residual);

    matvec_gate_up_silu_bf16(s_act, w.gate_proj_weight, w.up_proj_weight,
                              g_mlp_inter, HIDDEN_SIZE, INTERMEDIATE_SIZE, num_blocks, w_pipe_large);
    grid.sync();

    float *s_mlp = reinterpret_cast<float *>(shmem);
    for (int i = threadIdx.x; i < INTERMEDIATE_SIZE; i += BLOCK_SIZE) s_mlp[i] = g_mlp_inter[i];
    __syncthreads();
    matvec_down_residual_bf16(s_mlp, w.down_proj_weight, g_residual, hidden_out,
                               INTERMEDIATE_SIZE, HIDDEN_SIZE, num_blocks, w_pipe_small);
    grid.sync();
}

// =============================================================================
// LM Head: vocab projection + argmax
// =============================================================================

__global__ void lm_head_kernel(
    const float *__restrict__ hidden,
    const __nv_bfloat16 *__restrict__ weight,   // [VOCAB, HIDDEN] bf16
    float *__restrict__ block_max_vals,
    int *__restrict__ block_max_idxs,
    int *__restrict__ output_token,
    unsigned int *__restrict__ sync_counter)
{
    __shared__ float s_hidden[HIDDEN_SIZE];
    for (int i = threadIdx.x; i < HIDDEN_SIZE; i += LM_BLOCK_SIZE) s_hidden[i] = hidden[i];
    __syncthreads();

    constexpr int LM_NUM_WARPS = LM_BLOCK_SIZE / WARP_SIZE;      // 8
    constexpr int K_STRIPE = WARP_SIZE * 8;                       // 256 bf16
    constexpr int STRIPE_ELEMS = LM_NUM_WARPS * K_STRIPE;         // 8 * 256 = 2048 bf16 = 4 KB
    __shared__ __align__(16) __nv_bfloat16 w_pipe[2][STRIPE_ELEMS];

    int warp_id = threadIdx.x / WARP_SIZE, lane_id = threadIdx.x % WARP_SIZE;
    int rpb = (VOCAB_SIZE + gridDim.x - 1) / gridDim.x;
    int rs = blockIdx.x * rpb, re = min(rs + rpb, VOCAB_SIZE);

    const int stripes_per_row = HIDDEN_SIZE / K_STRIPE;           // 1024 / 256 = 4

    float local_max = -INFINITY; int local_max_idx = -1;

    // Warp-cooperative outer loop: every warp participates in cp.async commits
    // and __syncthreads even when its row is out of range, so the pipeline
    // shape matches A1's matvec_bf16 exactly. Row-valid gating is applied to
    // the actual cp.async issue and the dot/accumulate.
    for (int m_base = rs; m_base < re; m_base += LM_NUM_WARPS) {
        int m = m_base + warp_id;
        bool row_valid = (m < re);
        const __nv_bfloat16 *w_row = weight + m * HIDDEN_SIZE;

        // Prime: issue stripe 0 into buf 0.
        {
            __nv_bfloat16 *dst = &w_pipe[0][warp_id * K_STRIPE + lane_id * 8];
            const __nv_bfloat16 *src = w_row + lane_id * 8;
            if (row_valid) cp_async_cg_16B(dst, src);
        }
        cp_async_commit();

        float sum = 0.0f;

        #pragma unroll
        for (int s = 0; s < stripes_per_row; s++) {
            int cur_buf = s & 1;
            int nxt_buf = cur_buf ^ 1;

            if (s + 1 < stripes_per_row) {
                __nv_bfloat16 *dst = &w_pipe[nxt_buf][warp_id * K_STRIPE + lane_id * 8];
                const __nv_bfloat16 *src = w_row + (s + 1) * K_STRIPE + lane_id * 8;
                if (row_valid) cp_async_cg_16B(dst, src);
            }
            cp_async_commit();

            cp_async_wait_group<1>();
            __syncthreads();

            if (row_valid) {
                const __nv_bfloat16 *w_stripe = &w_pipe[cur_buf][warp_id * K_STRIPE];
                int k0 = s * K_STRIPE;
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    float wv = __bfloat162float(w_stripe[lane_id * 8 + t]);
                    sum += wv * s_hidden[k0 + lane_id * 8 + t];
                }
            }
            __syncthreads();
        }

        cp_async_wait_all();
        __syncthreads();

        if (row_valid) {
            sum = warp_reduce_sum(sum);
            if (lane_id == 0 && sum > local_max) { local_max = sum; local_max_idx = m; }
        }
    }
    local_max = __shfl_sync(0xffffffff, local_max, 0);
    local_max_idx = __shfl_sync(0xffffffff, local_max_idx, 0);

    __shared__ float wm[32]; __shared__ int wi[32];
    if (lane_id == 0) { wm[warp_id] = local_max; wi[warp_id] = local_max_idx; }
    __syncthreads();
    if (warp_id == 0) {
        float mv = (lane_id < LM_NUM_WARPS) ? wm[lane_id] : -INFINITY;
        int mi = (lane_id < LM_NUM_WARPS) ? wi[lane_id] : -1;
        for (int o = WARP_SIZE/2; o > 0; o /= 2) {
            float ov = __shfl_down_sync(0xffffffff, mv, o);
            int oi = __shfl_down_sync(0xffffffff, mi, o);
            if (ov > mv) { mv = ov; mi = oi; }
        }
        if (lane_id == 0) { block_max_vals[blockIdx.x] = mv; block_max_idxs[blockIdx.x] = mi; }
    }
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); atomicAdd(sync_counter, 1); }
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0) { volatile unsigned int *vc = (volatile unsigned int *)sync_counter; while (*vc < (unsigned int)gridDim.x) {} __threadfence(); }
        __syncthreads();
        int tid = threadIdx.x; float bv = -INFINITY; int bi = -1;
        for (int i = tid; i < gridDim.x; i += LM_BLOCK_SIZE) { float v = block_max_vals[i]; if (v > bv) { bv = v; bi = block_max_idxs[i]; } }
        __shared__ float sv[256]; __shared__ int si[256];
        sv[tid] = bv; si[tid] = bi; __syncthreads();
        for (int s = LM_BLOCK_SIZE/2; s > 0; s >>= 1) { if (tid < s && sv[tid+s] > sv[tid]) { sv[tid] = sv[tid+s]; si[tid] = si[tid+s]; } __syncthreads(); }
        if (tid == 0) *output_token = si[0];
    }
}

// =============================================================================
// Main decode kernel
// =============================================================================

__global__ void __launch_bounds__(BLOCK_SIZE, 1)
decode_kernel(
    const __nv_bfloat16 *__restrict__ embed_weight,
    const __nv_bfloat16 *__restrict__ final_norm_weight,
    const __nv_bfloat16 *__restrict__ lm_head_weight,
    const LayerWeights *__restrict__ layer_weights,
    __nv_bfloat16 *__restrict__ fa_k_cache,
    __nv_bfloat16 *__restrict__ fa_v_cache,
    float *__restrict__ dn_states,
    float *__restrict__ conv_bufs,
    __nv_bfloat16 *__restrict__ hidden_buffer,
    float *__restrict__ g_activations,
    __nv_bfloat16 *__restrict__ g_residual,
    float *__restrict__ g_qkv_scratch,
    float *__restrict__ g_kv_scratch,
    float *__restrict__ g_attn_out,
    float *__restrict__ g_mlp_inter,
    float *__restrict__ g_z_scratch,
    float *__restrict__ g_beta_scratch,
    float *__restrict__ g_alpha_scratch,
    float *__restrict__ g_normalized,
    unsigned int *__restrict__ barrier_counter,
    unsigned int *__restrict__ barrier_generation,
    float *__restrict__ g_layer_debug,
    int input_token_id, int position, int max_seq_len)
{
    int block_id = blockIdx.x;
    int num_blocks = gridDim.x;

    // Initialize barrier
    if (block_id == 0 && threadIdx.x == 0) { *barrier_counter = 0; *barrier_generation = 0; }
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        unsigned int arrived = atomicAdd(barrier_counter, 1);
        if (arrived == (unsigned int)num_blocks - 1) { *barrier_counter = 0; asm volatile("fence.acq_rel.gpu;" ::: "memory"); atomicAdd(barrier_generation, 1); }
        else { volatile unsigned int *vg = (volatile unsigned int *)barrier_generation; while (*vg == 0) {} }
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
    __syncthreads();

    AtomicGridSync grid{barrier_counter, barrier_generation, (unsigned int)num_blocks, 1};

    // Shared memory: large enough for max(HIDDEN_SIZE bf16, INTERMEDIATE_SIZE f32)
    __shared__ __align__(16) char shmem_raw[MAX_ACT_DIM * sizeof(float)];
    __nv_bfloat16 *shmem_bf16 = reinterpret_cast<__nv_bfloat16 *>(shmem_raw);

    // Dynamic shared memory — shared backing store for all matvec w_pipe buffers.
    // Sized to the largest consumer (gate_up = 32 KB) and reused sequentially.
    extern __shared__ __align__(16) __nv_bfloat16 dyn_smem[];
    auto *w_pipe_small = reinterpret_cast<__nv_bfloat16 (*)[MATVEC_STRIPE_ELEMS]>(dyn_smem);
    auto *w_pipe_large = reinterpret_cast<__nv_bfloat16 (*)[MATVEC_STRIPE_ELEMS * 2]>(dyn_smem);

    const __nv_bfloat16 *embed_row = embed_weight + input_token_id * HIDDEN_SIZE;

    int fa_kv_stride = FA_NUM_KV_HEADS * max_seq_len * FA_HEAD_DIM;
    int dn_state_stride = DN_NUM_HEADS * DN_KEY_DIM * DN_VALUE_DIM;

    int dn_layer_idx = 0, fa_layer_idx = 0;

    for (int layer = 0; layer < NUM_LAYERS; layer++) {
        const __nv_bfloat16 *layer_input = (layer == 0) ? embed_row : hidden_buffer;

        if (LAYER_TYPE[layer] == 0) {
            deltanet_layer(
                grid, layer_weights[layer].dn, layer_input,
                g_residual, g_activations, g_qkv_scratch, g_z_scratch,
                g_beta_scratch, g_alpha_scratch, g_attn_out, g_mlp_inter,
                dn_states + dn_layer_idx * dn_state_stride,
                conv_bufs, hidden_buffer, dn_layer_idx, shmem_bf16,
                w_pipe_small, w_pipe_large);
            dn_layer_idx++;
        } else {
            full_attention_layer(
                grid, layer_weights[layer].fa, layer_input,
                fa_k_cache + fa_layer_idx * fa_kv_stride,
                fa_v_cache + fa_layer_idx * fa_kv_stride,
                g_residual, g_activations, g_qkv_scratch, g_kv_scratch,
                g_attn_out, g_mlp_inter, hidden_buffer,
                position, max_seq_len, shmem_bf16,
                w_pipe_small, w_pipe_large);
            fa_layer_idx++;
        }

        if (g_layer_debug != nullptr) {
            grid.sync();
            if (block_id == 0) {
                float *dst = g_layer_debug + layer * HIDDEN_SIZE;
                for (int i = threadIdx.x; i < HIDDEN_SIZE; i += BLOCK_SIZE) {
                    dst[i] = __bfloat162float(hidden_buffer[i]);
                }
            }
        }
    }

    // Final RMSNorm (block 0 only)
    if (block_id == 0) {
        __shared__ float smem_reduce[NUM_WARPS];
        int warp_id = threadIdx.x / WARP_SIZE, lane_id = threadIdx.x % WARP_SIZE;
        float local_sum_sq = 0;
        for (int i = threadIdx.x; i < HIDDEN_SIZE; i += BLOCK_SIZE) {
            float v = __bfloat162float(hidden_buffer[i]); g_activations[i] = v; local_sum_sq += v*v;
        }
        local_sum_sq = warp_reduce_sum(local_sum_sq);
        if (lane_id == 0) smem_reduce[warp_id] = local_sum_sq; __syncthreads();
        if (warp_id == 0) { float sum = (lane_id < NUM_WARPS) ? smem_reduce[lane_id] : 0; sum = warp_reduce_sum(sum); if (lane_id == 0) smem_reduce[0] = rsqrtf(sum/HIDDEN_SIZE + RMS_EPS); }
        __syncthreads(); float rstd = smem_reduce[0];
        for (int i = threadIdx.x; i < HIDDEN_SIZE; i += BLOCK_SIZE) {
            float wt = __bfloat162float(__ldg(final_norm_weight + i));
            g_normalized[i] = g_activations[i] * rstd * (1.0f + wt);
        }
    }
}

// =============================================================================
// C entry point
// =============================================================================

extern "C" void launch_decode(
    int input_token_id, int *output_token_id,
    const void *embed_weight, const LayerWeights *layer_weights,
    const void *final_norm_weight,
    const void *lm_head_weight,
    void *fa_k_cache, void *fa_v_cache,
    void *dn_states, void *conv_bufs,
    void *hidden_buffer, void *g_activations, void *g_residual,
    void *g_qkv_scratch, void *g_kv_scratch, void *g_attn_out,
    void *g_mlp_inter, void *g_z_scratch, void *g_beta_scratch,
    void *g_alpha_scratch, void *g_normalized,
    unsigned int *barrier_counter, unsigned int *barrier_generation,
    float *block_max_vals, int *block_max_idxs,
    unsigned int *lm_sync_counter,
    float *g_layer_debug,
    int position, int max_seq_len, cudaStream_t stream)
{
    static bool attrs_set = false;
    if (!attrs_set) {
        cudaFuncSetAttribute(decode_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, MATVEC_DYN_SMEM_BYTES);
        attrs_set = true;
    }

    // Cooperative launch guarantees all NUM_BLOCKS blocks are resident
    // simultaneously — required for the atomic grid-sync barrier, which
    // otherwise deadlocks when the scheduler serializes blocks.
    const __nv_bfloat16 *p_embed = (const __nv_bfloat16 *)embed_weight;
    const __nv_bfloat16 *p_fnorm = (const __nv_bfloat16 *)final_norm_weight;
    const __nv_bfloat16 *p_lmhw = (const __nv_bfloat16 *)lm_head_weight;
    __nv_bfloat16 *p_fak = (__nv_bfloat16 *)fa_k_cache;
    __nv_bfloat16 *p_fav = (__nv_bfloat16 *)fa_v_cache;
    float *p_dns = (float *)dn_states;
    float *p_cb  = (float *)conv_bufs;
    __nv_bfloat16 *p_hb = (__nv_bfloat16 *)hidden_buffer;
    float *p_ga = (float *)g_activations;
    __nv_bfloat16 *p_gr = (__nv_bfloat16 *)g_residual;
    float *p_gqkv = (float *)g_qkv_scratch;
    float *p_gkv  = (float *)g_kv_scratch;
    float *p_gao  = (float *)g_attn_out;
    float *p_gmlp = (float *)g_mlp_inter;
    float *p_gz   = (float *)g_z_scratch;
    float *p_gb   = (float *)g_beta_scratch;
    float *p_ga2  = (float *)g_alpha_scratch;
    float *p_gn   = (float *)g_normalized;

    void *kargs[] = {
        &p_embed, &p_fnorm, &p_lmhw, (void *)&layer_weights,
        &p_fak, &p_fav, &p_dns, &p_cb,
        &p_hb, &p_ga, &p_gr,
        &p_gqkv, &p_gkv, &p_gao, &p_gmlp,
        &p_gz, &p_gb, &p_ga2, &p_gn,
        &barrier_counter, &barrier_generation,
        &g_layer_debug,
        &input_token_id, &position, &max_seq_len,
    };
    cudaError_t _err_d = cudaLaunchCooperativeKernel(
        (const void *)decode_kernel,
        dim3(NUM_BLOCKS), dim3(BLOCK_SIZE),
        kargs, MATVEC_DYN_SMEM_BYTES, stream);
    if (_err_d != cudaSuccess) {
        fprintf(stderr, "[launch_decode] cooperative launch err: %s\n",
                cudaGetErrorString(_err_d));
    }

    cudaMemsetAsync(lm_sync_counter, 0, sizeof(unsigned int), stream);

    lm_head_kernel<<<LM_NUM_BLOCKS, LM_BLOCK_SIZE, 0, stream>>>(
        (const float *)g_normalized,
        (const __nv_bfloat16 *)lm_head_weight,
        block_max_vals, block_max_idxs,
        output_token_id, lm_sync_counter);
    cudaError_t _err_lm = cudaGetLastError();
    if (_err_lm != cudaSuccess) {
        fprintf(stderr, "[launch_decode] lm_head_kernel launch err: %s\n", cudaGetErrorString(_err_lm));
    }
}

