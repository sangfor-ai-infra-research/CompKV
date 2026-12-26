#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <flashinfer/decode.cuh>

template <int G, typename Out>
void launch(at::Tensor query, at::Tensor kv, at::Tensor output, at::Tensor workspace,
            uint32_t length, float* lse = nullptr) {
  using namespace flashinfer;
  using T = nv_bfloat16;
  constexpr int D = 128, V = 8, X = D / V, Y = G;
  constexpr int NT = std::max<uint32_t>(get_heuristic_num_threads(G, sizeof(T)), X * Y);
  constexpr int Z = NT / (X * Y), TILE = G == 1 ? 8 : 1;
  constexpr uint32_t SMEM = 4 * Y * TILE * Z * D * sizeof(T) + 2 * Y * Z * sizeof(float);
  auto kernel = SingleDecodeWithKVCacheKernel<QKVLayout::kHND, true, RotaryMode::kNone,
                                               2, TILE, V, X, Y, Z, T, Out>;
  auto* q = reinterpret_cast<T*>(query.data_ptr());
  auto* k = reinterpret_cast<T*>(kv.data_ptr());
  const uint32_t heads = kv.size(1), qo = heads * G;
  auto* v = k + heads * length * D;
  auto* o = reinterpret_cast<Out*>(output.data_ptr());
  auto* tmp = reinterpret_cast<Out*>(workspace.data_ptr());
  tensor_info_t<QKVLayout::kHND, G, D> info(1, length, heads);
  int blocks_per_sm = 0, sms = 0, device = query.get_device();
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, NT, SMEM));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  uint32_t chunk = std::max<uint32_t>(ceil_div(length, uint32_t(blocks_per_sm * sms) / heads), 256);
  uint32_t chunks = ceil_div(length, chunk);
  float scale = 1.f / std::sqrt(float(D)), rope_scale = 1.f, rope_theta = 1e-4f;
  void* args[] = {&q, &k, &v, &o, &tmp, &info, &scale, &rope_scale, &rope_theta, &chunk};
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device);
  C10_CUDA_CHECK(cudaLaunchKernel((void*)kernel, dim3(chunks, heads), dim3(X,Y,Z), args, SMEM, stream));
  C10_CUDA_CHECK(MergeStates(tmp, reinterpret_cast<float*>(tmp + chunks * qo * D), o,
                            lse, chunks, 1, qo, D, stream));
}

// FP32 output and log2 partition for exact/Mean combination.
void exact_decode(at::Tensor q, at::Tensor kv, at::Tensor out, at::Tensor lse,
                  at::Tensor tmp, int64_t length) {
  c10::cuda::CUDAGuard guard(q.device());
  const auto group = q.numel() / 128 / kv.size(1);
  if (group == 4) launch<4, float>(q, kv, out, tmp, length, lse.data_ptr<float>());
  else if (group == 1) launch<1, float>(q, kv, out, tmp, length, lse.data_ptr<float>());
  else if (group == 2) launch<2, float>(q, kv, out, tmp, length, lse.data_ptr<float>());
  else if (group == 8) launch<8, float>(q, kv, out, tmp, length, lse.data_ptr<float>());
  else if (group == 16) launch<16, float>(q, kv, out, tmp, length, lse.data_ptr<float>());
  else TORCH_CHECK(false, "Exact FlashInfer decode supports GQA groups 1/2/4/8/16");
}
