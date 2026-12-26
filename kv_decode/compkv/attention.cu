#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <chrono>

using Key = unsigned long long;

template<int Half>
__device__ __forceinline__ void transpose_step(float (&dot)[32], int lane) {
  const bool upper = lane & Half;
  #pragma unroll
  for (int i = 0; i < Half; ++i) {
    const float send = upper ? dot[i] : dot[i + Half];
    const float keep = upper ? dot[i + Half] : dot[i];
    dot[i] = keep + __shfl_xor_sync(0xffffffff, send, Half);
  }
}

template<int Warps, bool Pdl=false>
__global__ void __launch_bounds__(Warps * 32) stats_tile(
    const nv_bfloat16* query, const float* kbar, const float* grouped, const float* count,
    float* mean, float* mass, float* diag, float* partial,
    int n, int capacity, int work_stride, int partial_stride) {
  if constexpr (Pdl) asm volatile("griddepcontrol.launch_dependents;");
  const int h = blockIdx.y, lane = threadIdx.x % 32;
  const int tile = blockIdx.x * Warps + threadIdx.x / 32;
  if (tile * 8 >= n) return;
  const int first = tile * 8;
  constexpr float scale = 0.08838834764831845f;
  float key[8][4];
  #pragma unroll
  for (int p = 0; p < 8; ++p) {
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      key[p][i] = first + p < n ? kbar[(h * capacity + first + p) * 128 + lane + 32 * i] : 0.f;
  }
  const float grouped_value = first + lane / 4 < n ? grouped[(h * capacity + first) * 4 + lane] : 0.f;
  const float count_value = lane < 8 && first + lane < n ? count[first + lane] : 1.f;
  float q[4][4];
  #pragma unroll
  for (int g = 0; g < 4; ++g)
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      q[g][i] = __bfloat162float(query[(h * 4 + g) * 128 + lane + 32 * i]);
  float energy[4] = {};
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    float x = __fmul_rn(q[g][0], q[g][0]) + __fmul_rn(q[g][2], q[g][2]);
    float y = __fmul_rn(q[g][1], q[g][1]) + __fmul_rn(q[g][3], q[g][3]);
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
      x += __shfl_down_sync(0xffffffff, x, offset, 16);
      y += __shfl_down_sync(0xffffffff, y, offset, 16);
    }
    const float e0 = __shfl_sync(0xffffffff, x, 0), e1 = __shfl_sync(0xffffffff, x, 16);
    const float e2 = __shfl_sync(0xffffffff, y, 0), e3 = __shfl_sync(0xffffffff, y, 16);
    if (lane % 4 == g) {
      energy[0] = e0;
      energy[1] = e1;
      energy[2] = e2;
      energy[3] = e3;
    }
  }
  const float log_count_value = __logf(count_value);
  float dot[32];
  #pragma unroll
  for (int p = 0; p < 8; ++p)
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      float value = 0.f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) value = fmaf(q[g][i], key[p][i], value);
      dot[p * 4 + g] = value;
    }
  transpose_step<16>(dot, lane);
  transpose_step<8>(dot, lane);
  transpose_step<4>(dot, lane);
  transpose_step<2>(dot, lane);
  transpose_step<1>(dot, lane);
  const int g = lane % 4, page = lane / 4, b = first + page;
  const float mu = dot[0] * scale;
  const float log_count = __shfl_sync(0xffffffff, log_count_value, page);
  float quadratic = 0.f;
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float value = __shfl_sync(0xffffffff, grouped_value, page * 4 + r);
    quadratic = __fadd_rn(quadratic, __fmul_rn(energy[r], value));
  }
  const float variance = fmaxf(quadratic, 0.f);
  const float ell = mu + 0.5f * variance * scale * scale;
  const float logit = b < n ? log_count + ell : -CUDART_INF_F;
  if (b < n) {
    const int offset = (h * 4 + g) * work_stride + b;
    mean[offset] = mu;
    mass[offset] = ell;
    diag[offset] = variance;
  }
  float maximum = logit;
  #pragma unroll
  for (int offset = 16; offset > 2; offset >>= 1)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
  float sum = maximum != -CUDART_INF_F ? __expf(logit - maximum) : 0.f;
  #pragma unroll
  for (int offset = 16; offset > 2; offset >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  if (page == 0) {
    const int offset = ((h * 4 + g) * partial_stride + tile) * 2;
    partial[offset] = maximum;
    partial[offset + 1] = sum;
  }
}

template<int Threads, bool Pdl=false>
__global__ void __launch_bounds__(Threads) normalize_select(
    const float* partial, const float* mass, const float* diag, const float* count,
    float* score, Key* keys, bool* mask, int* ids,
    int n, int k, int stride, int pieces, int partial_stride, int mask_stride) {
  extern __shared__ Key resident[];
  __shared__ float warp_values[8], norms[4][2];
  __shared__ int histogram[256];
  __shared__ int chosen_digit, chosen_greater, chosen_equal, emitted;
  const int t = threadIdx.x, h = blockIdx.x, lane = t % 32, warp = t / 32;
  if constexpr (Pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  constexpr int Items = 3;
  float counts[Items], masses[Items][4], diags[Items][4];
  auto load = [&](int base) {
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
      const int b = base + j * Threads + t;
      counts[j] = b < n ? count[b] : 1.f;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        masses[j][q] = b < n ? mass[(h * 4 + q) * stride + b] : 0.f;
        diags[j][q] = b < n ? diag[(h * 4 + q) * stride + b] : 0.f;
      }
    }
  };
  const int g = t / 64, head_thread = t % 64;
  const float2* row = reinterpret_cast<const float2*>(partial) + (h * 4 + g) * partial_stride;
  float maximum = -CUDART_INF_F, sum = 0.f;
  float2 first[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j)
    first[j] = t < 256 && head_thread + 64 * j < pieces ? row[head_thread + 64 * j]
                                                        : make_float2(-CUDART_INF_F, 0.f);
  load(0);
  if (t < 256) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) maximum = fmaxf(maximum, first[j].x);
    for (int base = head_thread + 64 * 8; base < pieces; base += 64 * 8) {
      float values[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) values[j] = base + 64 * j < pieces ? row[base + 64 * j].x : -CUDART_INF_F;
      #pragma unroll
      for (int j = 0; j < 8; ++j) maximum = fmaxf(maximum, values[j]);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
    if (lane == 0) warp_values[warp] = maximum;
  }
  if (t == 0) emitted = 0;
  if (t < 256) histogram[t] = 0;
  __syncthreads();
  if (t < 256) {
    maximum = warp_values[g * 2];
    maximum = fmaxf(maximum, warp_values[g * 2 + 1]);
    #pragma unroll
    for (int j = 0; j < 8; ++j)
      if (head_thread + 64 * j < pieces) sum += __expf(first[j].x - maximum) * first[j].y;
    for (int base = head_thread + 64 * 8; base < pieces; base += 64 * 8) {
      float2 values[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) values[j] = base + 64 * j < pieces ? row[base + 64 * j] : make_float2(0.f, 0.f);
      #pragma unroll
      for (int j = 0; j < 8; ++j)
        if (base + 64 * j < pieces) sum += __expf(values[j].x - maximum) * values[j].y;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
  }
  __syncthreads();
  if (t < 256 && lane == 0) warp_values[warp] = sum;
  __syncthreads();
  if (t < 256 && head_thread == 0) {
    sum = warp_values[g * 2];
    sum += warp_values[g * 2 + 1];
    norms[g][0] = maximum;
    norms[g][1] = __logf(sum);
  }
  __syncthreads();
  for (int base = 0; base < n; base += Threads * Items) {
    if (base) load(base);
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
      const int b = base + j * Threads + t;
      int digit = -1;
      if (b < n) {
        const float log_count = __logf(counts[j]);
        float value = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float logits = log_count + masses[j][q];
          value += __expf(logits - norms[q][0] - norms[q][1]) * diags[j][q];
        }
        score[h * stride + b] = value;
        if (value == 0.f) value = 0.f;
        if (b == 0 || b >= n - 2) value = CUDART_INF_F;
        unsigned bits = __float_as_uint(value);
        unsigned ordered = (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
        const Key packed = (static_cast<Key>(ordered) << 32) | (0xffffffffu - unsigned(b));
        keys[h * n + b] = packed;
        resident[b] = packed;
        digit = int(packed >> 56);
      }
      const unsigned peers = __match_any_sync(0xffffffff, digit);
      if (digit >= 0 && lane == __ffs(peers) - 1) atomicAdd(&histogram[digit], __popc(peers));
    }
  }
  Key prefix = 0;
  int remaining = k, shift = 0;
  for (int pass = 0; pass < 8; ++pass) {
    if (pass == 4 && n <= 65536) {
      prefix = (prefix << 16) | Key(0xffff);
      pass = 6;
    }
    shift = 56 - 8 * pass;
    if (pass == 0) {
      __syncthreads();
    } else {
      for (int i = t; i < 256; i += Threads) histogram[i] = 0;
      __syncthreads();
      for (int base = 0; base < n; base += Threads) {
        const int b = base + t;
        int digit = -1;
        if (b < n) {
          const Key value = resident[b];
          if (pass == 0 || (value >> (shift + 8)) == prefix) digit = int((value >> shift) & 255);
        }
        const unsigned peers = __match_any_sync(0xffffffff, digit);
        if (digit >= 0 && lane == __ffs(peers) - 1) atomicAdd(&histogram[digit], __popc(peers));
      }
      __syncthreads();
    }
    if (warp == 0) {
      int counts[8], local = 0;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        counts[j] = histogram[255 - 8 * lane - j];
        local += counts[j];
      }
      int inclusive = local;
      #pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_up_sync(0xffffffff, inclusive, offset);
        if (lane >= offset) inclusive += other;
      }
      int greater = inclusive - local;
      if (greater < remaining && remaining <= inclusive) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (greater < remaining && remaining <= greater + counts[j]) {
            chosen_digit = 255 - 8 * lane - j;
            chosen_greater = greater;
            chosen_equal = counts[j];
          }
          greater += counts[j];
        }
      }
    }
    __syncthreads();
    prefix = (prefix << 8) | Key(chosen_digit);
    remaining -= chosen_greater;
    if (chosen_equal == remaining) break;
  }
  for (int b = t; b < n; b += Threads) {
    const Key value = resident[b];
    const bool selected = (value >> shift) >= prefix;
    mask[h * mask_stride + b] = selected;
    if (selected) {
      const int slot = b == n - 2 ? k - 2 : b == n - 1 ? k - 1 : atomicAdd(&emitted, 1);
      ids[h * k + slot] = b;
    }
  }
}

template<int Pages>
__global__ void __launch_bounds__(128) mean_all(
    const float* count, const float* vbar, const float* mean, float* maximum, float* denominator,
    float* numerator, int n, int capacity, int work_stride, int partial_stride) {
  constexpr int Per = Pages / 32;
  const int h = blockIdx.y, split = blockIdx.x, t = threadIdx.x;
  const int g = t / 32, lane = t % 32;
  __shared__ float weights[4][Pages];
  __shared__ float warp_out[4][4][128];
  float logits[Per], m = -CUDART_INF_F;
  #pragma unroll
  for (int j = 0; j < Per; ++j) {
    const int b = split * Pages + 32 * j + lane;
    logits[j] = b > 0 && b < n - 2 ? __logf(count[b]) + mean[(h * 4 + g) * work_stride + b] : -CUDART_INF_F;
    m = fmaxf(m, logits[j]);
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, offset));
  float sum = 0.f;
  #pragma unroll
  for (int j = 0; j < Per; ++j) {
    const float weight = logits[j] != -CUDART_INF_F ? __expf(logits[j] - m) : 0.f;
    weights[g][32 * j + lane] = weight;
    sum += weight;
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  if (lane == 0) {
    maximum[(h * 4 + g) * partial_stride + split] = m;
    denominator[(h * 4 + g) * partial_stride + split] = sum;
  }
  __syncthreads();
  float out[4][4] = {};
  const bool aligned = (reinterpret_cast<uintptr_t>(vbar) & 15) == 0;
  #pragma unroll
  for (int batch = 0; batch < Per; ++batch) {
    float4 values[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int p = batch * 32 + g + 4 * i, page = split * Pages + p;
      values[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (page > 0 && page < n - 2) {
        const float* ptr = vbar + (h * capacity + page) * 128 + lane * 4;
        values[i] = aligned ? *reinterpret_cast<const float4*>(ptr) : make_float4(ptr[0], ptr[1], ptr[2], ptr[3]);
      }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int p = batch * 32 + g + 4 * i, page = split * Pages + p;
      if (page > 0 && page < n - 2) {
        const float v[4] = {values[i].x, values[i].y, values[i].z, values[i].w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float w = weights[q][p];
          #pragma unroll
          for (int d = 0; d < 4; ++d) out[q][d] = fmaf(w, v[d], out[q][d]);
        }
      }
    }
  }
  #pragma unroll
  for (int q = 0; q < 4; ++q)
    #pragma unroll
    for (int d = 0; d < 4; ++d) warp_out[g][q][lane * 4 + d] = out[q][d];
  __syncthreads();
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float value = (warp_out[0][q][t] + warp_out[1][q][t]) + (warp_out[2][q][t] + warp_out[3][q][t]);
    numerator[((h * 4 + q) * partial_stride + split) * 128 + t] = value;
  }
}

template<int Groups>
__global__ void __launch_bounds__(128 * Groups) mean_finish(
    const int* ids, const float* count, const float* vbar, const float* mean,
    const float* pm, const float* ps, const float* po, int parts, int partial_stride,
    float* cm, float* cs, float* co, int k, int capacity, int work_stride) {
  const int row = blockIdx.x, h = row / 4, d = threadIdx.x % 128, group = threadIdx.x / 128;
  const int lane = d % 32, warp = threadIdx.x / 32;
  __shared__ float part_weight[512], slot_weight[128], scalars[4];
  __shared__ int pages[128];
  __shared__ float group_sums[Groups][2][128];
  if (warp == 0) {
    float m = -CUDART_INF_F, logits[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = lane + 32 * i;
      const int b = j < k - 2 ? ids[h * k + j] : 0;
      pages[j] = b > 0 ? b : -1;
      logits[i] = b > 0 ? __logf(count[b]) + mean[row * work_stride + b] : -CUDART_INF_F;
      m = fmaxf(m, logits[i]);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, offset));
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float w = logits[i] != -CUDART_INF_F ? __expf(logits[i] - m) : 0.f;
      slot_weight[lane + 32 * i] = w;
      sum += w;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, offset);
    if (lane == 0) { scalars[0] = m; scalars[1] = sum; }
  } else if (warp == 1) {
    float m = -CUDART_INF_F, logits[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int p = lane + 32 * i;
      logits[i] = p < parts ? pm[row * partial_stride + p] : -CUDART_INF_F;
      m = fmaxf(m, logits[i]);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, offset));
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int p = lane + 32 * i;
      const float w = p < parts && logits[i] != -CUDART_INF_F ? __expf(logits[i] - m) : 0.f;
      part_weight[p] = w;
      if (p < parts) sum += w * ps[row * partial_stride + p];
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, offset);
    if (lane == 0) { scalars[2] = m; scalars[3] = sum; }
  }
  __syncthreads();
  float all = 0.f, selected = 0.f;
  for (int base = 16 * group; base < parts; base += 16 * Groups) {
    float values[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i)
      values[i] = base + i < parts ? po[(row * partial_stride + base + i) * 128 + d] : 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) all = fmaf(part_weight[base + i], values[i], all);
  }
  for (int base = 16 * group; base < k - 2; base += 16 * Groups) {
    float values[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int j = base + i;
      values[i] = j < k - 2 && pages[j] >= 0 ? vbar[(h * capacity + pages[j]) * 128 + d] : 0.f;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int j = base + i;
      if (j < k - 2) selected = fmaf(slot_weight[j], values[i], selected);
    }
  }
  group_sums[group][0][d] = all;
  group_sums[group][1][d] = selected;
  __syncthreads();
  if (group) return;
  all = group_sums[0][0][d];
  selected = group_sums[0][1][d];
  #pragma unroll
  for (int i = 1; i < Groups; ++i) {
    all += group_sums[i][0][d];
    selected += group_sums[i][1][d];
  }
  const float c = scalars[0] != -CUDART_INF_F ? __expf(scalars[0] - scalars[2]) : 0.f;
  co[row * 128 + d] = fmaf(-c, selected, all);
  if (d == 0) {
    cm[row] = scalars[2];
    cs[row] = fmaf(-c, scalars[1], scalars[3]);
  }
}

template<int ExactParts>
__global__ void __launch_bounds__(128) merge_final(
    const float* exact, const float* lse, const float* cm, const float* cs, const float* co, nv_bfloat16* output) {
  const int row = blockIdx.x, d = threadIdx.x;
  float logits[ExactParts], values[ExactParts];
  #pragma unroll
  for (int i = 0; i < ExactParts; ++i) {
    logits[i] = lse[i * 32 + row] * 0.6931471805599453f;
    values[i] = exact[(i * 32 + row) * 128 + d];
  }
  const float mean_logit = cm[row], mean_mass = cs[row], mean_value = co[row * 128 + d];
  float maximum = mean_logit;
  #pragma unroll
  for (int i = 0; i < ExactParts; ++i) maximum = fmaxf(maximum, logits[i]);
  float numerator = 0.f, denominator = 0.f;
  #pragma unroll
  for (int i = 0; i < ExactParts; ++i) {
    const float w = __expf(logits[i] - maximum);
    numerator = fmaf(w, values[i], numerator);
    denominator += w;
  }
  const float w = __expf(mean_logit - maximum);
  numerator = fmaf(w, mean_value, numerator);
  denominator = fmaf(w, mean_mass, denominator);
  output[row * 128 + d] = __float2bfloat16(numerator / denominator);
}

template<int MaxParts>
__global__ void __launch_bounds__(128) merge_final_upto(
    const float* exact, const float* lse, const float* cm, const float* cs, const float* co, nv_bfloat16* output,
    int parts) {
  const int row = blockIdx.x, d = threadIdx.x;
  float logits[MaxParts], values[MaxParts];
  #pragma unroll
  for (int i = 0; i < MaxParts; ++i) {
    logits[i] = i < parts ? lse[i * 32 + row] * 0.6931471805599453f : -CUDART_INF_F;
    values[i] = i < parts ? exact[(i * 32 + row) * 128 + d] : 0.f;
  }
  const float mean_logit = cm[row], mean_mass = cs[row], mean_value = co[row * 128 + d];
  float maximum = mean_logit;
  #pragma unroll
  for (int i = 0; i < MaxParts; ++i) maximum = fmaxf(maximum, logits[i]);
  float numerator = 0.f, denominator = 0.f;
  #pragma unroll
  for (int i = 0; i < MaxParts; ++i) {
    if (i < parts) {
      const float w = __expf(logits[i] - maximum);
      numerator = fmaf(w, values[i], numerator);
      denominator += w;
    }
  }
  const float w = __expf(mean_logit - maximum);
  numerator = fmaf(w, mean_value, numerator);
  denominator = fmaf(w, mean_mass, denominator);
  output[row * 128 + d] = __float2bfloat16(numerator / denominator);
}

void launch_stats(torch::Tensor query, torch::Tensor kbar, torch::Tensor grouped, torch::Tensor count,
           torch::Tensor mean, torch::Tensor mass, torch::Tensor diag, torch::Tensor partial, int n) {
  c10::cuda::CUDAGuard guard(query.device());
  auto stream = c10::cuda::getCurrentCUDAStream(query.get_device());
  constexpr int warps = 4;
  const int tiles = (n + 7) / 8;
  stats_tile<warps, true><<<dim3((tiles + warps - 1) / warps, kbar.size(0)), warps * 32, 0, stream>>>(
      reinterpret_cast<nv_bfloat16*>(query.data_ptr()), kbar.data_ptr<float>(), grouped.data_ptr<float>(),
      count.data_ptr<float>(), mean.data_ptr<float>(), mass.data_ptr<float>(), diag.data_ptr<float>(),
      partial.data_ptr<float>(), n, kbar.size(1), mean.stride(1), partial.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_select(torch::Tensor partial, torch::Tensor mass, torch::Tensor diag, torch::Tensor count,
            torch::Tensor score, torch::Tensor keys, torch::Tensor mask, torch::Tensor ids, int n) {
  c10::cuda::CUDAGuard guard(mass.device());
  auto stream = c10::cuda::getCurrentCUDAStream(mass.get_device());
  TORCH_CHECK(ids.size(1) >= 3 && ids.size(1) < n && ids.size(1) <= 128, "selection needs 3 <= k < blocks, k <= 128");
  auto kernel = normalize_select<1024, true>;
  const int bytes = n * int(sizeof(Key));
  if (bytes > 48 * 1024)
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(ids.size(0));
  config.blockDim = dim3(1024);
  config.dynamicSmemBytes = bytes;
  config.stream = stream;
  cudaLaunchAttribute attribute[1];
  attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attribute;
  config.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel,
      static_cast<const float*>(partial.data_ptr<float>()), static_cast<const float*>(mass.data_ptr<float>()),
      static_cast<const float*>(diag.data_ptr<float>()), static_cast<const float*>(count.data_ptr<float>()),
      score.data_ptr<float>(), reinterpret_cast<Key*>(keys.data_ptr()), mask.data_ptr<bool>(),
      ids.data_ptr<int>(), n, int(ids.size(1)), int(mass.stride(1)), (n + 7) / 8, int(partial.size(1)),
      int(mask.stride(0))));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_all_mean(torch::Tensor count, torch::Tensor vbar, torch::Tensor mean, torch::Tensor maximum,
              torch::Tensor denominator, torch::Tensor numerator, int n, int pages) {
  c10::cuda::CUDAGuard guard(vbar.device());
  TORCH_CHECK(pages == 32 || pages == 64 || pages == 128, "Mean tile is 32, 64 or 128 pages");
  auto kernel = pages == 32 ? mean_all<32> : pages == 64 ? mean_all<64> : mean_all<128>;
  kernel<<<dim3((n + pages - 1) / pages, vbar.size(0)), 128, 0, c10::cuda::getCurrentCUDAStream(vbar.get_device())>>>(
      count.data_ptr<float>(), vbar.data_ptr<float>(), mean.data_ptr<float>(), maximum.data_ptr<float>(),
      denominator.data_ptr<float>(), numerator.data_ptr<float>(), n, vbar.size(1), mean.stride(1), maximum.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_mean_finish(torch::Tensor ids, torch::Tensor count, torch::Tensor vbar, torch::Tensor mean,
                        torch::Tensor pm, torch::Tensor ps, torch::Tensor po, int parts,
                        torch::Tensor cm, torch::Tensor cs, torch::Tensor co) {
  c10::cuda::CUDAGuard guard(vbar.device());
  TORCH_CHECK(ids.size(1) <= 128 && parts <= 512, "Mean finish supports k <= 128 and <= 512 partials");
  mean_finish<4><<<ids.size(0) * 4, 128 * 4, 0, c10::cuda::getCurrentCUDAStream(vbar.get_device())>>>(
      ids.data_ptr<int>(), count.data_ptr<float>(), vbar.data_ptr<float>(), mean.data_ptr<float>(),
      pm.data_ptr<float>(), ps.data_ptr<float>(), po.data_ptr<float>(), parts, pm.size(1),
      cm.data_ptr<float>(), cs.data_ptr<float>(), co.data_ptr<float>(), ids.size(1), vbar.size(1), mean.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_merge(torch::Tensor exact, torch::Tensor lse, torch::Tensor cm, torch::Tensor cs, torch::Tensor co,
           torch::Tensor output) {
  c10::cuda::CUDAGuard guard(output.device());
  auto stream = c10::cuda::getCurrentCUDAStream(output.get_device());
  const int parts = lse.size(0);
  auto kernel = parts == 1 ? merge_final<1> : parts == 2 ? merge_final<2> : parts == 3 ? merge_final<3>
              : parts == 4 ? merge_final<4> : parts == 5 ? merge_final<5> : parts == 6 ? merge_final<6>
              : parts == 7 ? merge_final<7> : parts == 8 ? merge_final<8> : nullptr;
  if (!kernel) {
    TORCH_CHECK(parts <= 32, "final merge supports 1-32 Exact partitions");
    (parts <= 16 ? merge_final_upto<16> : merge_final_upto<32>)<<<lse.size(1), 128, 0, stream>>>(
        exact.data_ptr<float>(), lse.data_ptr<float>(), cm.data_ptr<float>(), cs.data_ptr<float>(),
        co.data_ptr<float>(), reinterpret_cast<nv_bfloat16*>(output.data_ptr()), parts);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  kernel<<<lse.size(1), 128, 0, stream>>>(exact.data_ptr<float>(), lse.data_ptr<float>(), cm.data_ptr<float>(),
      cs.data_ptr<float>(), co.data_ptr<float>(), reinterpret_cast<nv_bfloat16*>(output.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

class Schedule {
 public:
  explicit Schedule(int device) : device_(device) {
    c10::cuda::CUDAGuard guard(device_);
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&selected_, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&finished_, cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&scored_, cudaEventDisableTiming));
  }
  ~Schedule() { cudaEventDestroy(selected_); cudaEventDestroy(finished_); cudaEventDestroy(scored_); }
  // The Mean over all non-forced pages runs on the auxiliary stream beside selection and Exact;
  // the selected pages are subtracted after selection, and both branches join at the final merge.
  void run(pybind11::function select, pybind11::function all_mean, pybind11::function selected_mean,
           pybind11::function exact, pybind11::function merge, uint64_t auxiliary) {
    c10::cuda::CUDAGuard guard(device_);
    auto main = c10::cuda::getCurrentCUDAStream(device_);
    auto aux = c10::cuda::getStreamFromExternal(reinterpret_cast<cudaStream_t>(auxiliary), device_);
    C10_CUDA_CHECK(cudaEventRecord(scored_, main));
    C10_CUDA_CHECK(cudaStreamWaitEvent(aux, scored_, 0));
    select();
    C10_CUDA_CHECK(cudaEventRecord(selected_, main));
    {
      c10::cuda::CUDAStreamGuard stream_guard(aux);
      all_mean();
      C10_CUDA_CHECK(cudaStreamWaitEvent(aux, selected_, 0));
    }
    exact();
    {
      c10::cuda::CUDAStreamGuard stream_guard(aux);
      selected_mean();
      C10_CUDA_CHECK(cudaEventRecord(finished_, aux));
    }
    C10_CUDA_CHECK(cudaStreamWaitEvent(main, finished_, 0));
    merge();
  }
 private:
  int device_;
  cudaEvent_t selected_, finished_, scored_;
};

int64_t wall_graph(uint64_t graph, uint64_t ready, uint64_t done, int device) {
  c10::cuda::CUDAGuard guard(device);
  auto stream = c10::cuda::getCurrentCUDAStream(device);
  C10_CUDA_CHECK(cudaEventRecord(reinterpret_cast<cudaEvent_t>(ready), stream));
  C10_CUDA_CHECK(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(ready)));
  const auto start = std::chrono::steady_clock::now();
  C10_CUDA_CHECK(cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(graph), stream));
  C10_CUDA_CHECK(cudaEventRecord(reinterpret_cast<cudaEvent_t>(done), stream));
  C10_CUDA_CHECK(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(done)));
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("stats", &launch_stats);
  m.def("select", &launch_select);
  m.def("all_mean", &launch_all_mean);
  m.def("mean_finish", &launch_mean_finish);
  m.def("merge", &launch_merge);
  m.def("wall_graph", &wall_graph);
  pybind11::class_<Schedule>(m, "Schedule").def(pybind11::init<int>()).def("run", &Schedule::run);
}
