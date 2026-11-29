#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

// ============================================================================
// Warp & Block Reduction Helpers (Turing sm_75 SIMT)
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, mask);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < num_warps) ? smem[lane] : -INFINITY;
    if (wid == 0) val = warp_reduce_max(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

// ============================================================================
// 1. LayerNormalization FP16 (1 block per row [rows, C], __half2 vectorized)
// ============================================================================

extern "C" __global__ void layer_norm_fp16(
    const __half* __restrict__ x,
    const __half* __restrict__ gamma,
    const __half* __restrict__ beta,
    __half* __restrict__ y,
    unsigned int rows,
    unsigned int cols,
    float eps)
{
    unsigned int row = blockIdx.x;
    if (row >= rows) return;

    __shared__ float smem[32];
    const __half* x_row = x + (size_t)row * cols;
    __half* y_row = y + (size_t)row * cols;

    if ((cols & 1u) == 0u) {
        unsigned int h2_cols = cols >> 1;
        const __half2* x2 = reinterpret_cast<const __half2*>(x_row);
        const __half2* g2 = reinterpret_cast<const __half2*>(gamma);
        const __half2* b2 = reinterpret_cast<const __half2*>(beta);
        __half2* y2 = reinterpret_cast<__half2*>(y_row);

        // Cache up to 16 half2 pairs (32 floats) per thread in registers (covers cols <= 8192)
        float2 cache[16];
        unsigned int cached = 0;
        float local_sum = 0.0f;
        for (unsigned int i = threadIdx.x; i < h2_cols; i += blockDim.x) {
            float2 v = __half22float2(x2[i]);
            local_sum += v.x + v.y;
            if (cached < 16) cache[cached++] = v;
        }
        float mean = block_reduce_sum(local_sum, smem) / (float)cols;

        float local_var = 0.0f;
        if (h2_cols <= blockDim.x * 16u) {
            for (unsigned int c = 0; c < cached; ++c) {
                float d0 = cache[c].x - mean;
                float d1 = cache[c].y - mean;
                local_var += d0 * d0 + d1 * d1;
            }
        } else {
            for (unsigned int i = threadIdx.x; i < h2_cols; i += blockDim.x) {
                float2 v = __half22float2(x2[i]);
                float d0 = v.x - mean;
                float d1 = v.y - mean;
                local_var += d0 * d0 + d1 * d1;
            }
        }
        float inv_std = rsqrtf(block_reduce_sum(local_var, smem) / (float)cols + eps);

        if (h2_cols <= blockDim.x * 16u) {
            unsigned int c = 0;
            for (unsigned int i = threadIdx.x; i < h2_cols; i += blockDim.x, ++c) {
                float2 v = cache[c];
                float2 g = g2 ? __half22float2(g2[i]) : make_float2(1.0f, 1.0f);
                float2 b = b2 ? __half22float2(b2[i]) : make_float2(0.0f, 0.0f);
                float2 out_f;
                out_f.x = (v.x - mean) * inv_std * g.x + b.x;
                out_f.y = (v.y - mean) * inv_std * g.y + b.y;
                y2[i] = __float22half2_rn(out_f);
            }
        } else {
            for (unsigned int i = threadIdx.x; i < h2_cols; i += blockDim.x) {
                float2 v = __half22float2(x2[i]);
                float2 g = g2 ? __half22float2(g2[i]) : make_float2(1.0f, 1.0f);
                float2 b = b2 ? __half22float2(b2[i]) : make_float2(0.0f, 0.0f);
                float2 out_f;
                out_f.x = (v.x - mean) * inv_std * g.x + b.x;
                out_f.y = (v.y - mean) * inv_std * g.y + b.y;
                y2[i] = __float22half2_rn(out_f);
            }
        }
    } else {
        float local_sum = 0.0f;
        for (unsigned int i = threadIdx.x; i < cols; i += blockDim.x) {
            local_sum += __half2float(x_row[i]);
        }
        float mean = block_reduce_sum(local_sum, smem) / (float)cols;

        float local_var = 0.0f;
        for (unsigned int i = threadIdx.x; i < cols; i += blockDim.x) {
            float d = __half2float(x_row[i]) - mean;
            local_var += d * d;
        }
        float inv_std = rsqrtf(block_reduce_sum(local_var, smem) / (float)cols + eps);

        for (unsigned int i = threadIdx.x; i < cols; i += blockDim.x) {
            float v = __half2float(x_row[i]);
            float g = gamma ? __half2float(gamma[i]) : 1.0f;
            float b = beta ? __half2float(beta[i]) : 0.0f;
            y_row[i] = __float2half_rn((v - mean) * inv_std * g + b);
        }
    }
}

// ============================================================================
// 2. Softmax FP16 (last axis) + Fused Broadcast-Add + Softmax
// ============================================================================

struct Broadcast1Params {
    unsigned int out_dims[8];
    unsigned long long a_strides[8];
    unsigned long long b_strides[8];
    unsigned int ndim;
    unsigned int cols;
    unsigned long long rows;
};

__device__ __forceinline__ unsigned long long flat_to_offset(
    unsigned long long idx,
    const unsigned int* dims,
    const unsigned long long* strides,
    unsigned int ndim)
{
    unsigned long long off = 0;
#pragma unroll
    for (int d = 7; d >= 0; --d) {
        if (d < (int)ndim) {
            unsigned int dim = dims[d];
            unsigned long long coord = idx % dim;
            idx /= dim;
            off += coord * strides[d];
        }
    }
    return off;
}

// Fast warp-per-row softmax for cols <= 256 (e.g. Swin window attention cols = 144).
// Launch with blockDim.x = 256 (8 warps/block), gridDim.x = ceil(rows / 8).
extern "C" __global__ void softmax_warp_fp16(
    const __half* __restrict__ x,
    __half* __restrict__ y,
    unsigned long long rows,
    unsigned int cols)
{
    unsigned int warp_in_block = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31;
    unsigned long long row = (unsigned long long)blockIdx.x * 8ull + warp_in_block;
    if (row >= rows) return;

    const __half* x_row = x + row * cols;
    __half* y_row = y + row * cols;

    float vals[8];
    unsigned int cnt = 0;
    float local_max = -INFINITY;
    for (unsigned int c = lane; c < cols; c += 32, ++cnt) {
        float v = __half2float(x_row[c]);
        vals[cnt] = v;
        local_max = fmaxf(local_max, v);
    }
    float row_max = warp_reduce_max(local_max);

    float local_sum = 0.0f;
    for (unsigned int k = 0; k < cnt; ++k) {
        float e = expf(vals[k] - row_max);
        vals[k] = e;
        local_sum += e;
    }
    float inv_sum = 1.0f / warp_reduce_sum(local_sum);

    for (unsigned int k = 0, c = lane; k < cnt; ++k, c += 32) {
        y_row[c] = __float2half_rn(vals[k] * inv_sum);
    }
}

// General block-per-row softmax for arbitrary cols.
extern "C" __global__ void softmax_block_fp16(
    const __half* __restrict__ x,
    __half* __restrict__ y,
    unsigned long long rows,
    unsigned int cols)
{
    unsigned long long row = blockIdx.x;
    if (row >= rows) return;

    __shared__ float smem[32];
    const __half* x_row = x + row * cols;
    __half* y_row = y + row * cols;

    float local_max = -INFINITY;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        local_max = fmaxf(local_max, __half2float(x_row[c]));
    }
    float row_max = block_reduce_max(local_max, smem);

    float local_sum = 0.0f;
    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        local_sum += expf(__half2float(x_row[c]) - row_max);
    }
    float inv_sum = 1.0f / block_reduce_sum(local_sum, smem);

    for (unsigned int c = threadIdx.x; c < cols; c += blockDim.x) {
        float e = expf(__half2float(x_row[c]) - row_max);
        y_row[c] = __float2half_rn(e * inv_sum);
    }
}

// Fused BroadcastAdd + Softmax along last axis:
// Computes y = softmax(x + bias, axis=-1), where x is contiguous [rows, cols]
// and bias broadcasts along out_dims via b_strides.
// Supports optional second broadcast mask (mask != nullptr) for Swin shifted-window attention!
extern "C" __global__ void fused_add_softmax_warp_fp16(
    const __half* x,
    const __half* __restrict__ bias,
    const __half* __restrict__ mask,
    __half* y,
    Broadcast1Params p,
    Broadcast1Params mask_p)
{
    unsigned int warp_in_block = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31;
    unsigned long long row = (unsigned long long)blockIdx.x * 8ull + warp_in_block;
    if (row >= p.rows) return;

    unsigned long long row_base = row * p.cols;
    unsigned long long bias_row_base = flat_to_offset(row_base, p.out_dims, p.b_strides, p.ndim);
    unsigned long long bias_col_stride = p.b_strides[p.ndim - 1];
    unsigned long long mask_row_base = mask
        ? flat_to_offset(row_base, mask_p.out_dims, mask_p.b_strides, mask_p.ndim)
        : 0ull;
    unsigned long long mask_col_stride = mask ? mask_p.b_strides[mask_p.ndim - 1] : 0ull;

    const __half* x_row = x + row_base;
    __half* y_row = y + row_base;

    float vals[8];
    unsigned int cnt = 0;
    float local_max = -INFINITY;
    for (unsigned int c = lane; c < p.cols; c += 32, ++cnt) {
        float v = __half2float(x_row[c]) + __half2float(bias[bias_row_base + c * bias_col_stride]);
        if (mask) {
            v += __half2float(mask[mask_row_base + c * mask_col_stride]);
        }
        vals[cnt] = v;
        local_max = fmaxf(local_max, v);
    }
    float row_max = warp_reduce_max(local_max);

    float local_sum = 0.0f;
    for (unsigned int k = 0; k < cnt; ++k) {
        float e = expf(vals[k] - row_max);
        vals[k] = e;
        local_sum += e;
    }
    float inv_sum = 1.0f / warp_reduce_sum(local_sum);

    for (unsigned int k = 0, c = lane; k < cnt; ++k, c += 32) {
        y_row[c] = __float2half_rn(vals[k] * inv_sum);
    }
}

// ============================================================================
// 3. Elementwise FP16 (__half2 SIMT) & Fused Bias+GELU
// ============================================================================

// Unary ops: 0 = Erf, 1 = Relu, 2 = Sigmoid
extern "C" __global__ void elementwise_unary_fp16(
    const __half* __restrict__ x,
    __half* __restrict__ y,
    unsigned long long n,
    unsigned int op)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long h2_n = n >> 1;
    if (idx < h2_n) {
        const __half2* x2 = reinterpret_cast<const __half2*>(x);
        __half2* y2 = reinterpret_cast<__half2*>(y);
        float2 v = __half22float2(x2[idx]);
        if (op == 0u) {
            v.x = erff(v.x);
            v.y = erff(v.y);
        } else if (op == 1u) {
            v.x = fmaxf(v.x, 0.0f);
            v.y = fmaxf(v.y, 0.0f);
        } else {
            v.x = 1.0f / (1.0f + expf(-v.x));
            v.y = 1.0f / (1.0f + expf(-v.y));
        }
        y2[idx] = __float22half2_rn(v);
    }
    if (idx == 0 && (n & 1ull) != 0ull) {
        float v = __half2float(x[n - 1]);
        if (op == 0u) v = erff(v);
        else if (op == 1u) v = fmaxf(v, 0.0f);
        else v = 1.0f / (1.0f + expf(-v));
        y[n - 1] = __float2half_rn(v);
    }
}

__device__ __forceinline__ float apply_bin_op(float a, float b, unsigned int op) {
    if (op == 0u) return a + b;
    if (op == 1u) return a * b;
    if (op == 2u) return a - b;
    return a / b;
}

// Same-shape contiguous binary op with __half2 SIMT.
extern "C" __global__ void elementwise_binary_same_fp16(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    __half* __restrict__ y,
    unsigned long long n,
    unsigned int op)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long h2_n = n >> 1;
    if (idx < h2_n) {
        const __half2* a2 = reinterpret_cast<const __half2*>(a);
        const __half2* b2 = reinterpret_cast<const __half2*>(b);
        __half2* y2 = reinterpret_cast<__half2*>(y);
        float2 fa = __half22float2(a2[idx]);
        float2 fb = __half22float2(b2[idx]);
        float2 fo;
        fo.x = apply_bin_op(fa.x, fb.x, op);
        fo.y = apply_bin_op(fa.y, fb.y, op);
        y2[idx] = __float22half2_rn(fo);
    }
    if (idx == 0 && (n & 1ull) != 0ull) {
        y[n - 1] = __float2half_rn(apply_bin_op(__half2float(a[n - 1]), __half2float(b[n - 1]), op));
    }
}

// Contiguous tensor `a` op scalar `s` (if `scalar_lhs == 0`: a op s; if `scalar_lhs == 1`: s op a).
extern "C" __global__ void elementwise_binary_scalar_fp16(
    const __half* __restrict__ a,
    __half* __restrict__ y,
    unsigned long long n,
    float scalar,
    unsigned int op,
    unsigned int scalar_lhs)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long h2_n = n >> 1;
    if (idx < h2_n) {
        const __half2* a2 = reinterpret_cast<const __half2*>(a);
        __half2* y2 = reinterpret_cast<__half2*>(y);
        float2 fa = __half22float2(a2[idx]);
        float2 fo;
        if (scalar_lhs) {
            fo.x = apply_bin_op(scalar, fa.x, op);
            fo.y = apply_bin_op(scalar, fa.y, op);
        } else {
            fo.x = apply_bin_op(fa.x, scalar, op);
            fo.y = apply_bin_op(fa.y, scalar, op);
        }
        y2[idx] = __float22half2_rn(fo);
    }
    if (idx == 0 && (n & 1ull) != 0ull) {
        float va = __half2float(a[n - 1]);
        float vo = scalar_lhs ? apply_bin_op(scalar, va, op) : apply_bin_op(va, scalar, op);
        y[n - 1] = __float2half_rn(vo);
    }
}

// In-place 1D bias add along last dim: y[r, c] += bias[c], __half2 for even C (no restrict aliasing).
extern "C" __global__ void add_bias_1d_inplace_fp16(
    __half* __restrict__ y,
    const __half* __restrict__ bias,
    unsigned long long rows,
    unsigned int cols)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if ((cols & 1u) == 0u) {
        unsigned int h2_cols = cols >> 1;
        unsigned long long h2_total = rows * h2_cols;
        if (idx >= h2_total) return;
        unsigned int c = (unsigned int)(idx % h2_cols);
        __half2* y2 = reinterpret_cast<__half2*>(y);
        const __half2* b2 = reinterpret_cast<const __half2*>(bias);
        float2 fy = __half22float2(y2[idx]);
        float2 fb = __half22float2(b2[c]);
        y2[idx] = __float22half2_rn(make_float2(fy.x + fb.x, fy.y + fb.y));
    } else {
        unsigned long long total = rows * cols;
        if (idx >= total) return;
        unsigned int c = (unsigned int)(idx % cols);
        y[idx] = __float2half_rn(__half2float(y[idx]) + __half2float(bias[c]));
    }
}

// 1D bias broadcast along last dim: y[r, c] = a[r, c] + bias[c], __half2 for even C.
extern "C" __global__ void add_bias_1d_fp16(
    const __half* __restrict__ a,
    const __half* __restrict__ bias,
    __half* __restrict__ y,
    unsigned long long rows,
    unsigned int cols)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if ((cols & 1u) == 0u) {
        unsigned int h2_cols = cols >> 1;
        unsigned long long h2_total = rows * h2_cols;
        if (idx >= h2_total) return;
        unsigned int c = (unsigned int)(idx % h2_cols);
        const __half2* a2 = reinterpret_cast<const __half2*>(a);
        const __half2* b2 = reinterpret_cast<const __half2*>(bias);
        __half2* y2 = reinterpret_cast<__half2*>(y);
        float2 fa = __half22float2(a2[idx]);
        float2 fb = __half22float2(b2[c]);
        y2[idx] = __float22half2_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
    } else {
        unsigned long long total = rows * cols;
        if (idx >= total) return;
        unsigned int c = (unsigned int)(idx % cols);
        y[idx] = __float2half_rn(__half2float(a[idx]) + __half2float(bias[c]));
    }
}

// Fused Bias + GELU for Swin MLP: y[r, c] = gelu(x[r, c] + bias[c])
// where bias may be nullptr, and gelu(z) = 0.5 * z * (1 + erf(z / sqrt(2))).
extern "C" __global__ void add_bias_gelu_fp16(
    const __half* x,
    const __half* __restrict__ bias,
    __half* y,
    unsigned long long rows,
    unsigned int cols)
{
    const float INV_SQRT2 = 0.7071067811865475f;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if ((cols & 1u) == 0u) {
        unsigned int h2_cols = cols >> 1;
        unsigned long long h2_total = rows * h2_cols;
        if (idx >= h2_total) return;
        unsigned int c = (unsigned int)(idx % h2_cols);
        const __half2* x2 = reinterpret_cast<const __half2*>(x);
        const __half2* b2 = reinterpret_cast<const __half2*>(bias);
        __half2* y2 = reinterpret_cast<__half2*>(y);
        float2 fx = __half22float2(x2[idx]);
        if (b2) {
            float2 fb = __half22float2(b2[c]);
            fx.x += fb.x;
            fx.y += fb.y;
        }
        float2 fy;
        fy.x = 0.5f * fx.x * (1.0f + erff(fx.x * INV_SQRT2));
        fy.y = 0.5f * fx.y * (1.0f + erff(fx.y * INV_SQRT2));
        y2[idx] = __float22half2_rn(fy);
    } else {
        unsigned long long total = rows * cols;
        if (idx >= total) return;
        unsigned int c = (unsigned int)(idx % cols);
        float z = __half2float(x[idx]) + (bias ? __half2float(bias[c]) : 0.0f);
        y[idx] = __float2half_rn(0.5f * z * (1.0f + erff(z * INV_SQRT2)));
    }
}

struct BroadcastBinaryParams {
    unsigned int out_dims[8];
    unsigned long long a_strides[8];
    unsigned long long b_strides[8];
    unsigned int ndim;
    unsigned int op;
    unsigned long long total;
};

// General 8D NumPy-style broadcasting binary kernel (32-bit index math when total <= 4B).
extern "C" __global__ void elementwise_binary_broadcast_fp16(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    __half* __restrict__ y,
    BroadcastBinaryParams p)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.total) return;

    unsigned long long off_a = 0;
    unsigned long long off_b = 0;
    if (p.total <= 0xffffffffULL) {
        unsigned int rem = (unsigned int)idx;
        for (int d = (int)p.ndim - 1; d >= 0; --d) {
            unsigned int dim = p.out_dims[d];
            unsigned int q = rem / dim;
            unsigned int coord = rem - q * dim;
            rem = q;
            off_a += (unsigned long long)coord * p.a_strides[d];
            off_b += (unsigned long long)coord * p.b_strides[d];
        }
    } else {
        unsigned long long rem = idx;
        for (int d = (int)p.ndim - 1; d >= 0; --d) {
            unsigned int dim = p.out_dims[d];
            unsigned long long coord = rem % dim;
            rem /= dim;
            off_a += coord * p.a_strides[d];
            off_b += coord * p.b_strides[d];
        }
    }
    float va = __half2float(a[off_a]);
    float vb = __half2float(b[off_b]);
    y[idx] = __float2half_rn(apply_bin_op(va, vb, p.op));
}

// Vectorized __half2 8D broadcasting binary kernel:
// Requires out_dims[ndim-1] even (passed as out_dims[ndim-1]/2, total/2),
// and a_strides[ndim-1], b_strides[ndim-1] in {0, 1} (where 1 guarantees even outer strides).
extern "C" __global__ void elementwise_binary_broadcast_h2_fp16(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    __half2* __restrict__ y2,
    BroadcastBinaryParams p)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((unsigned long long)idx >= p.total) return;

    int last = (int)p.ndim - 1;
    unsigned int dim_last = p.out_dims[last]; // already halved
    unsigned int q0 = idx / dim_last;
    unsigned int c_last = idx - q0 * dim_last;
    unsigned int rem = q0;

    unsigned long long off_a = (unsigned long long)(c_last << 1) * p.a_strides[last];
    unsigned long long off_b = (unsigned long long)(c_last << 1) * p.b_strides[last];
    for (int d = last - 1; d >= 0; --d) {
        unsigned int dim = p.out_dims[d];
        unsigned int q = rem / dim;
        unsigned int coord = rem - q * dim;
        rem = q;
        off_a += (unsigned long long)coord * p.a_strides[d];
        off_b += (unsigned long long)coord * p.b_strides[d];
    }

    float2 fa;
    if (p.a_strides[last] == 1ULL) {
        fa = __half22float2(*reinterpret_cast<const __half2*>(a + off_a));
    } else {
        float sa = __half2float(a[off_a]);
        fa = make_float2(sa, sa);
    }
    float2 fb;
    if (p.b_strides[last] == 1ULL) {
        fb = __half22float2(*reinterpret_cast<const __half2*>(b + off_b));
    } else {
        float sb = __half2float(b[off_b]);
        fb = make_float2(sb, sb);
    }
    float2 fy;
    fy.x = apply_bin_op(fa.x, fb.x, p.op);
    fy.y = apply_bin_op(fa.y, fb.y, p.op);
    y2[idx] = __float22half2_rn(fy);
}

// ============================================================================
// 4. Universal 8D Strided Copy (Transpose, Slice, Concat, Pad, Gather)
// ============================================================================

struct StridedCopyParams {
    unsigned int dims[8];
    long long src_strides[8];
    long long dst_strides[8];
    unsigned long long src_offset;
    unsigned long long dst_offset;
    unsigned long long total;
    unsigned int ndim;
    unsigned int _pad;
};

extern "C" __global__ void strided_copy_fp16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    StridedCopyParams p)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.total) return;

    long long src_idx = (long long)p.src_offset;
    long long dst_idx = (long long)p.dst_offset;
    if (p.total <= 0xffffffffULL) {
        unsigned int rem = (unsigned int)idx;
        for (int d = (int)p.ndim - 1; d >= 0; --d) {
            unsigned int dim = p.dims[d];
            unsigned int q = rem / dim;
            long long coord = (long long)(rem - q * dim);
            rem = q;
            src_idx += coord * p.src_strides[d];
            dst_idx += coord * p.dst_strides[d];
        }
    } else {
        unsigned long long rem = idx;
        for (int d = (int)p.ndim - 1; d >= 0; --d) {
            unsigned int dim = p.dims[d];
            long long coord = (long long)(rem % dim);
            rem /= dim;
            src_idx += coord * p.src_strides[d];
            dst_idx += coord * p.dst_strides[d];
        }
    }
    dst[dst_idx] = src[src_idx];
}

// __half2-vectorized strided copy when innermost dim is contiguous & even on both src and dst.
extern "C" __global__ void strided_copy_h2_fp16(
    const __half2* __restrict__ src,
    __half2* __restrict__ dst,
    StridedCopyParams p)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.total) return;

    long long src_idx = (long long)p.src_offset;
    long long dst_idx = (long long)p.dst_offset;
    if (p.total <= 0xffffffffULL) {
        unsigned int rem = (unsigned int)idx;
        for (int d = (int)p.ndim - 1; d >= 0; --d) {
            unsigned int dim = p.dims[d];
            unsigned int q = rem / dim;
            long long coord = (long long)(rem - q * dim);
            rem = q;
            src_idx += coord * p.src_strides[d];
            dst_idx += coord * p.dst_strides[d];
        }
    } else {
        unsigned long long rem = idx;
        for (int d = (int)p.ndim - 1; d >= 0; --d) {
            unsigned int dim = p.dims[d];
            long long coord = (long long)(rem % dim);
            rem /= dim;
            src_idx += coord * p.src_strides[d];
            dst_idx += coord * p.dst_strides[d];
        }
    }
    dst[dst_idx] = src[src_idx];
}

// ============================================================================
// 5. Conv2d FP16 (handles PatchEmbed 4x4/stride=4 and general group=1 Conv)
// ============================================================================

struct Conv2dParams {
    unsigned int n;
    unsigned int c_in;
    unsigned int h_in;
    unsigned int w_in;
    unsigned int c_out;
    unsigned int h_out;
    unsigned int w_out;
    unsigned int kh;
    unsigned int kw;
    unsigned int stride_h;
    unsigned int stride_w;
    unsigned int pad_h;
    unsigned int pad_w;
    unsigned int dil_h;
    unsigned int dil_w;
    unsigned int has_bias;
};

extern "C" __global__ void conv2d_fp16(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    const __half* __restrict__ bias,
    __half* __restrict__ y,
    Conv2dParams p)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)p.n * p.c_out * p.h_out * p.w_out;
    if (idx >= total) return;

    unsigned int ow = (unsigned int)(idx % p.w_out);
    unsigned long long tmp = idx / p.w_out;
    unsigned int oh = (unsigned int)(tmp % p.h_out);
    tmp /= p.h_out;
    unsigned int oc = (unsigned int)(tmp % p.c_out);
    unsigned int batch = (unsigned int)(tmp / p.c_out);

    float acc = p.has_bias ? __half2float(bias[oc]) : 0.0f;
    int ih_base = (int)(oh * p.stride_h) - (int)p.pad_h;
    int iw_base = (int)(ow * p.stride_w) - (int)p.pad_w;

    const __half* w_oc = w + (size_t)oc * p.c_in * p.kh * p.kw;
    const __half* x_n = x + (size_t)batch * p.c_in * p.h_in * p.w_in;

    for (unsigned int ic = 0; ic < p.c_in; ++ic) {
        const __half* x_nc = x_n + (size_t)ic * p.h_in * p.w_in;
        const __half* w_oc_ic = w_oc + (size_t)ic * p.kh * p.kw;
        for (unsigned int ky = 0; ky < p.kh; ++ky) {
            int ih = ih_base + (int)(ky * p.dil_h);
            if ((unsigned int)ih >= p.h_in) continue;
            const __half* x_row = x_nc + (size_t)ih * p.w_in;
            const __half* w_row = w_oc_ic + (size_t)ky * p.kw;
            for (unsigned int kx = 0; kx < p.kw; ++kx) {
                int iw = iw_base + (int)(kx * p.dil_w);
                if ((unsigned int)iw < p.w_in) {
                    acc += __half2float(x_row[iw]) * __half2float(w_row[kx]);
                }
            }
        }
    }

    y[idx] = __float2half_rn(acc);
}
