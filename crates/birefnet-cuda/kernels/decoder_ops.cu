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

// ============================================================================
// 1. Conv2d Helpers (General Grouped/Depthwise + Im2Col + Channel Bias)
// ============================================================================

struct Conv2dGeneralParams {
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
    unsigned int pad_top;
    unsigned int pad_left;
    unsigned int dil_h;
    unsigned int dil_w;
    unsigned int group;
    unsigned int has_bias;
    unsigned int _pad;
};

// General Conv2d supporting group == 1, depthwise (group == c_in == c_out), and grouped convs.
extern "C" __global__ void conv2d_general_fp16(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    const __half* __restrict__ bias,
    __half* __restrict__ y,
    Conv2dGeneralParams p)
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

    unsigned int c_in_g = p.c_in / p.group;
    unsigned int c_out_g = p.c_out / p.group;
    unsigned int grp = oc / c_out_g;
    unsigned int ic_base = grp * c_in_g;

    float acc = p.has_bias ? __half2float(bias[oc]) : 0.0f;
    int ih_base = (int)(oh * p.stride_h) - (int)p.pad_top;
    int iw_base = (int)(ow * p.stride_w) - (int)p.pad_left;

    const __half* w_oc = w + (size_t)oc * c_in_g * p.kh * p.kw;
    const __half* x_n = x + (size_t)batch * p.c_in * p.h_in * p.w_in;

    for (unsigned int ic = 0; ic < c_in_g; ++ic) {
        const __half* x_nc = x_n + (size_t)(ic_base + ic) * p.h_in * p.w_in;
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

struct Im2ColParams {
    unsigned int c_in;
    unsigned int h_in;
    unsigned int w_in;
    unsigned int h_out;
    unsigned int w_out;
    unsigned int kh;
    unsigned int kw;
    unsigned int stride_h;
    unsigned int stride_w;
    unsigned int pad_top;
    unsigned int pad_left;
    unsigned int dil_h;
    unsigned int dil_w;
    unsigned int p_start;
    unsigned int p_count;
    unsigned int k_col;
};

// Writes col[k_idx, p_local] of shape [c_in * kh * kw, p_count] for cuBLAS GemmEx.
// Launched as 2D grid: blockIdx.x covers p_local [0..p_count), blockIdx.y covers k_idx [0..k_col).
extern "C" __global__ void im2col_chunk_fp16(
    const __half* __restrict__ x_batch,
    __half* __restrict__ col,
    Im2ColParams p)
{
    unsigned int p_local = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int k_idx = blockIdx.y;
    if (p_local >= p.p_count || k_idx >= p.k_col) return;

    unsigned int p_global = p.p_start + p_local;
    unsigned int oh = p_global / p.w_out;
    unsigned int ow = p_global - oh * p.w_out;

    unsigned int k_hw = p.kh * p.kw;
    unsigned int ic = k_idx / k_hw;
    unsigned int rem = k_idx - ic * k_hw;
    unsigned int ky = rem / p.kw;
    unsigned int kx = rem - ky * p.kw;

    int ih = (int)(oh * p.stride_h + ky * p.dil_h) - (int)p.pad_top;
    int iw = (int)(ow * p.stride_w + kx * p.dil_w) - (int)p.pad_left;

    __half val = __float2half_rn(0.0f);
    if ((unsigned int)ih < p.h_in && (unsigned int)iw < p.w_in) {
        val = x_batch[((size_t)ic * p.h_in + (unsigned int)ih) * p.w_in + (unsigned int)iw];
    }
    col[(size_t)k_idx * p.p_count + p_local] = val;
}

// In-place NCHW channel bias add: y[n, c, h, w] += bias[c], vectorized with __half2 when hw is even.
extern "C" __global__ void add_bias_chw_fp16(
    __half* __restrict__ y,
    const __half* __restrict__ bias,
    unsigned int n,
    unsigned int c,
    unsigned long long hw)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if ((hw & 1ull) == 0ull) {
        unsigned long long h2_hw = hw >> 1;
        unsigned long long total_h2 = (unsigned long long)n * c * h2_hw;
        if (idx >= total_h2) return;
        unsigned int ch = (unsigned int)((idx / h2_hw) % c);
        float b = __half2float(bias[ch]);
        __half2* y2 = reinterpret_cast<__half2*>(y);
        float2 fv = __half22float2(y2[idx]);
        fv.x += b;
        fv.y += b;
        y2[idx] = __float22half2_rn(fv);
    } else {
        unsigned long long total = (unsigned long long)n * c * hw;
        if (idx >= total) return;
        unsigned int ch = (unsigned int)((idx / hw) % c);
        y[idx] = __float2half_rn(__half2float(y[idx]) + __half2float(bias[ch]));
    }
}

// ============================================================================
// 2. GlobalAveragePool FP16 ([N, C, H, W] -> [N, C, 1, 1])
// ============================================================================

extern "C" __global__ void global_avg_pool_fp16(
    const __half* __restrict__ x,
    __half* __restrict__ y,
    unsigned int nc,
    unsigned long long spatial)
{
    unsigned int row = blockIdx.x;
    if (row >= nc) return;

    __shared__ float smem[32];
    const __half* x_row = x + (size_t)row * spatial;
    float local_sum = 0.0f;

    if ((spatial & 1ull) == 0ull) {
        unsigned long long h2_spatial = spatial >> 1;
        const __half2* x2 = reinterpret_cast<const __half2*>(x_row);
        for (unsigned long long i = threadIdx.x; i < h2_spatial; i += blockDim.x) {
            float2 v = __half22float2(x2[i]);
            local_sum += v.x + v.y;
        }
    } else {
        for (unsigned long long i = threadIdx.x; i < spatial; i += blockDim.x) {
            local_sum += __half2float(x_row[i]);
        }
    }

    float total_sum = block_reduce_sum(local_sum, smem);
    if (threadIdx.x == 0) {
        y[row] = __float2half_rn(total_sum / (float)spatial);
    }
}

// ============================================================================
// 3. Resize FP16 (bilinear & nearest; half_pixel / align_corners / asymmetric)
// ============================================================================

struct ResizeParams {
    unsigned int n;
    unsigned int c;
    unsigned int h_in;
    unsigned int w_in;
    unsigned int h_out;
    unsigned int w_out;
    unsigned int mode;         // 0 = bilinear, 1 = nearest
    unsigned int coord_mode;   // 0 = half_pixel, 1 = align_corners, 2 = asymmetric
    unsigned int nearest_mode; // 0 = floor, 1 = round_prefer_floor, 2 = ceil
    unsigned int _pad;
};

__device__ __forceinline__ float resize_map_coord(
    unsigned int out_idx,
    unsigned int out_len,
    unsigned int in_len,
    unsigned int coord_mode)
{
    if (out_len <= 1 || in_len <= 1) {
        if (coord_mode == 1u) return 0.0f; // align_corners
    }
    if (coord_mode == 1u) {
        return (out_len > 1)
            ? (float)out_idx * (float)(in_len - 1) / (float)(out_len - 1)
            : 0.0f;
    } else if (coord_mode == 0u) {
        return ((float)out_idx + 0.5f) * ((float)in_len / (float)out_len) - 0.5f;
    } else {
        return (float)out_idx * ((float)in_len / (float)out_len);
    }
}

// 2D+batch grid:
// blockDim = (32, 8, 1), gridDim = (ceil(h_out*w_out / 32), c_tiles, n)
// Each thread computes spatial coordinates once and loops over assigned channels.
extern "C" __global__ void resize_fp16(
    const __half* __restrict__ x,
    __half* __restrict__ y,
    ResizeParams p)
{
    unsigned long long hw_out = (unsigned long long)p.h_out * p.w_out;
    unsigned long long pix = (unsigned long long)blockIdx.x * 32ull + threadIdx.x;
    if (pix >= hw_out) return;

    unsigned int batch = blockIdx.z;
    if (batch >= p.n) return;

    unsigned int oh = (unsigned int)(pix / p.w_out);
    unsigned int ow = (unsigned int)(pix % p.w_out);
    unsigned long long hw_in = (unsigned long long)p.h_in * p.w_in;

    const __half* x_n = x + (size_t)batch * p.c * hw_in;
    __half* y_n = y + (size_t)batch * p.c * hw_out;

    float fy = resize_map_coord(oh, p.h_out, p.h_in, p.coord_mode);
    float fx = resize_map_coord(ow, p.w_out, p.w_in, p.coord_mode);

    if (p.mode == 1u) {
        int iy, ix;
        if (p.nearest_mode == 0u) {
            iy = (int)floorf(fy);
            ix = (int)floorf(fx);
        } else if (p.nearest_mode == 1u) {
            iy = (int)ceilf(fy - 0.5f);
            ix = (int)ceilf(fx - 0.5f);
        } else {
            iy = (int)ceilf(fy);
            ix = (int)ceilf(fx);
        }
        iy = max(0, min(iy, (int)p.h_in - 1));
        ix = max(0, min(ix, (int)p.w_in - 1));
        unsigned long long in_off = (unsigned long long)iy * p.w_in + (unsigned long long)ix;

        unsigned int c_start = blockIdx.y * blockDim.y + threadIdx.y;
        unsigned int c_step = gridDim.y * blockDim.y;
        for (unsigned int ch = c_start; ch < p.c; ch += c_step) {
            y_n[(size_t)ch * hw_out + pix] = x_n[(size_t)ch * hw_in + in_off];
        }
        return;
    }

    // Bilinear mode
    fy = fminf(fmaxf(fy, 0.0f), (float)(p.h_in - 1));
    fx = fminf(fmaxf(fx, 0.0f), (float)(p.w_in - 1));
    int iy0 = (int)floorf(fy);
    int ix0 = (int)floorf(fx);
    int iy1 = min(iy0 + 1, (int)p.h_in - 1);
    int ix1 = min(ix0 + 1, (int)p.w_in - 1);
    float wy1 = fy - (float)iy0;
    float wx1 = fx - (float)ix0;
    float wy0 = 1.0f - wy1;
    float wx0 = 1.0f - wx1;

    float w00 = wy0 * wx0;
    float w01 = wy0 * wx1;
    float w10 = wy1 * wx0;
    float w11 = wy1 * wx1;

    unsigned long long o00 = (unsigned long long)iy0 * p.w_in + (unsigned long long)ix0;
    unsigned long long o01 = (unsigned long long)iy0 * p.w_in + (unsigned long long)ix1;
    unsigned long long o10 = (unsigned long long)iy1 * p.w_in + (unsigned long long)ix0;
    unsigned long long o11 = (unsigned long long)iy1 * p.w_in + (unsigned long long)ix1;

    unsigned int c_start = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int c_step = gridDim.y * blockDim.y;
    for (unsigned int ch = c_start; ch < p.c; ch += c_step) {
        const __half* xc = x_n + (size_t)ch * hw_in;
        float val = w00 * __half2float(xc[o00])
                  + w01 * __half2float(xc[o01])
                  + w10 * __half2float(xc[o10])
                  + w11 * __half2float(xc[o11]);
        y_n[(size_t)ch * hw_out + pix] = __float2half_rn(val);
    }
}

// ============================================================================
// 4. GridSample FP16 (bilinear, padding_mode="zeros", align_corners=0/1)
// ============================================================================

struct GridSampleParams {
    unsigned int n;
    unsigned int c;
    unsigned int h_in;
    unsigned int w_in;
    unsigned int h_out;
    unsigned int w_out;
    unsigned int align_corners; // 0 or 1
    unsigned int _pad;
};

// GridSample: grid is [N, H_out, W_out, 2] with (gx, gy) in [-1, 1].
// blockDim = (128, 1, 1), gridDim = (ceil(h_out*w_out / 128), c_tiles, n)
// Precomputes the 4 corner offsets and interpolation weights once per pixel across its channels.
extern "C" __global__ void grid_sample_fp16(
    const __half* __restrict__ x,
    const __half* __restrict__ grid,
    __half* __restrict__ y,
    GridSampleParams p)
{
    unsigned long long hw_out = (unsigned long long)p.h_out * p.w_out;
    unsigned long long pix = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= hw_out) return;

    unsigned int batch = blockIdx.z;
    if (batch >= p.n) return;

    unsigned long long grid_idx = ((size_t)batch * hw_out + pix) * 2ull;
    float gx = __half2float(grid[grid_idx]);
    float gy = __half2float(grid[grid_idx + 1]);

    float ix, iy;
    if (p.align_corners) {
        ix = ((gx + 1.0f) * 0.5f) * (float)(p.w_in - 1);
        iy = ((gy + 1.0f) * 0.5f) * (float)(p.h_in - 1);
    } else {
        ix = ((gx + 1.0f) * (float)p.w_in - 1.0f) * 0.5f;
        iy = ((gy + 1.0f) * (float)p.h_in - 1.0f) * 0.5f;
    }

    int ix0 = (int)floorf(ix);
    int iy0 = (int)floorf(iy);
    int ix1 = ix0 + 1;
    int iy1 = iy0 + 1;

    float wx1 = ix - (float)ix0;
    float wy1 = iy - (float)iy0;
    float wx0 = 1.0f - wx1;
    float wy0 = 1.0f - wy1;

    float w00 = wy0 * wx0;
    float w01 = wy0 * wx1;
    float w10 = wy1 * wx0;
    float w11 = wy1 * wx1;

    bool in00 = ((unsigned int)iy0 < p.h_in) && ((unsigned int)ix0 < p.w_in);
    bool in01 = ((unsigned int)iy0 < p.h_in) && ((unsigned int)ix1 < p.w_in);
    bool in10 = ((unsigned int)iy1 < p.h_in) && ((unsigned int)ix0 < p.w_in);
    bool in11 = ((unsigned int)iy1 < p.h_in) && ((unsigned int)ix1 < p.w_in);

    unsigned long long hw_in = (unsigned long long)p.h_in * p.w_in;
    long long o00 = in00 ? ((long long)iy0 * p.w_in + ix0) : 0ll;
    long long o01 = in01 ? ((long long)iy0 * p.w_in + ix1) : 0ll;
    long long o10 = in10 ? ((long long)iy1 * p.w_in + ix0) : 0ll;
    long long o11 = in11 ? ((long long)iy1 * p.w_in + ix1) : 0ll;

    const __half* x_n = x + (size_t)batch * p.c * hw_in;
    __half* y_n = y + (size_t)batch * p.c * hw_out;

    for (unsigned int ch = blockIdx.y; ch < p.c; ch += gridDim.y) {
        const __half* xc = x_n + (size_t)ch * hw_in;
        float acc = 0.0f;
        if (in00) acc += w00 * __half2float(xc[o00]);
        if (in01) acc += w01 * __half2float(xc[o01]);
        if (in10) acc += w10 * __half2float(xc[o10]);
        if (in11) acc += w11 * __half2float(xc[o11]);
        y_n[(size_t)ch * hw_out + pix] = __float2half_rn(acc);
    }
}
