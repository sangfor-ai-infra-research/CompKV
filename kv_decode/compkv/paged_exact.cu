#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <decode/decode_attn.cuh>
#include <memory>

using namespace flashinfer;

class PagedPlan {
 public:
  PagedPlan(int64_t heads, int64_t pages, bool fp32, int64_t device)
      : heads_(heads), pages_(pages), fp32_(fp32), device_(device) {
    c10::cuda::CUDAGuard guard(device_);
    TORCH_CHECK(heads > 0 && pages > 0, "requires nonempty KV");
    int32_t indptr[] = {0, int32_t(pages - 1)};
    if (fp32_) prepare<float>(indptr); else prepare<nv_bfloat16>(indptr);
  }

  void run(torch::Tensor q, torch::Tensor data, torch::Tensor ids,
           torch::Tensor indptr, torch::Tensor output, torch::Tensor lse, int64_t length) {
    run_impl(q, data, ids, indptr, output, lse, length, false);
  }
  void run_partial(torch::Tensor q, torch::Tensor data, torch::Tensor ids,
                   torch::Tensor indptr, torch::Tensor output, torch::Tensor lse, int64_t length) {
    TORCH_CHECK(fp32_ && tmp_bytes_, "partial Exact requires partitioned FP32 output");
    run_impl(q, data, ids, indptr, output, lse, length, true);
  }
  torch::Tensor partial_buffer() { return tmp_; }
  int partitions() { return tmp_bytes_ ? partitions_ : 0; }

 private:
  using Cache = paged_kv_t<PageStorage::kIndices, QKVLayout::kNHD, nv_bfloat16, int32_t>;

  void run_impl(torch::Tensor q, torch::Tensor data, torch::Tensor ids,
                torch::Tensor indptr, torch::Tensor output, torch::Tensor lse, int64_t length, bool partial_only) {
    c10::cuda::CUDAGuard guard(device_);
    // The current page occupies the final ID slot, as in the upstream sparse decode.
    Cache cache(heads_, 16, 128, 1, ids.stride(0), (length - 1) % 16 + 1, (length - 1) / 16,
                reinterpret_cast<nv_bfloat16*>(data.data_ptr()), ids.data_ptr<int32_t>(),
                indptr.data_ptr<int32_t>());
    auto stream = c10::cuda::getCurrentCUDAStream(device_);
    kv_partition_info_t<int32_t> partition;
    if (tmp_bytes_) {
      cache.batch_size = partitions_;
      cache.indptr = aux_.data_ptr<int32_t>();
      partition.batch_size_before_partition = 1;
      partition.chunk_indptr = aux_.data_ptr<int32_t>() + partitions_ + 1;
      partition.batch_idx_map = aux_.data_ptr<int32_t>() + partitions_ + 3;
    }
    if (partial_only) execute_partial(q, cache, partition, output, stream);
    else if (fp32_) execute<float>(q, cache, partition, output, lse.data_ptr<float>(), stream);
    else execute<nv_bfloat16>(q, cache, partition, output, nullptr, stream);
  }

  int64_t heads_, pages_;
  bool fp32_;
  int64_t device_;
  uint32_t tmp_bytes_{0}, partitions_{1};
  torch::Tensor tmp_, aux_;

  void execute_partial(torch::Tensor q, Cache cache, kv_partition_info_t<int32_t> partition,
                       torch::Tensor output, cudaStream_t stream) {
    // Partition kernel and launch geometry of BatchDecodeWithPagedKVCacheDispatched in
    // vendor/include/decode/decode_attn.cuh; the partition merge is left to the CompKV merge.
    constexpr uint32_t stages = 2, tile = 1, vec = 8, bdx = 16, bdy = 4, bdz = 128 / (bdx * bdy);
    constexpr uint32_t smem = 2 * stages * tile * bdy * bdz * 128 * sizeof(nv_bfloat16)
                              + std::max(tile * 128 * sizeof(nv_bfloat16*), 2 * bdy * bdz * sizeof(float));
    auto kernel = BatchDecodeWithPagedKVCacheKernel<true, RotaryMode::kNone, stages, tile, vec,
        bdx, bdy, bdz, PageStorage::kIndices, QKVLayout::kNHD, nv_bfloat16, float, int32_t>;
    float scale = 1.f / std::sqrt(128.f), rope_rcp = 1.f, theta_rcp = 1e-4f;
    auto* query = reinterpret_cast<nv_bfloat16*>(q.data_ptr());
    auto* target = output.data_ptr<float>();
    auto* temp = reinterpret_cast<float*>(tmp_.data_ptr());
    float* lse = nullptr;
    void* args[] = {&query, &cache, &partition, &target, &temp, &lse, &scale, &rope_rcp, &theta_rcp};
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaLaunchKernel(reinterpret_cast<void*>(kernel), dim3(cache.batch_size, heads_),
                                    dim3(bdx, bdy, bdz), args, smem, stream));
  }

  template<typename Out> void prepare(int32_t* indptr) {
    uint32_t grid, pages_per_partition;
    auto stream = c10::cuda::getCurrentCUDAStream(device_);
    C10_CUDA_CHECK((BatchDecodeWithPagedKVCacheWorkEstimation<PageStorage::kIndices,
        QKVLayout::kNHD, nv_bfloat16, Out, int32_t>(tmp_bytes_, grid, pages_per_partition,
        partitions_, 1, indptr, heads_ * 4, heads_, 128, 16, RotaryMode::kNone, stream)));
    if (tmp_bytes_) {
      auto options = torch::TensorOptions().device(torch::Device(torch::kCUDA, device_));
      tmp_ = torch::empty({tmp_bytes_}, options.dtype(torch::kUInt8));
      aux_ = torch::empty({2 * partitions_ + 3}, options.dtype(torch::kInt32));
      auto* p = aux_.data_ptr<int32_t>();
      C10_CUDA_CHECK(PartitionPagedKVCacheComputeAuxiliaryInfo(pages_per_partition, 1, 16,
          indptr, p, p + partitions_ + 1, p + partitions_ + 3, stream));
      if (pages_ == 1) {
        int32_t chunks[] = {0, int32_t(partitions_)};
        C10_CUDA_CHECK(cudaMemcpy(p + partitions_ + 1, chunks, sizeof(chunks), cudaMemcpyHostToDevice));
      }
    }
  }

  template<typename Out> void execute(torch::Tensor q, Cache cache, kv_partition_info_t<int32_t> partition,
                                      torch::Tensor output, float* lse, cudaStream_t stream) {
    C10_CUDA_CHECK((BatchDecodeWithPagedKVCacheDispatched<4, 128, PageStorage::kIndices,
        QKVLayout::kNHD, RotaryMode::kNone, nv_bfloat16, Out, int32_t>(
        reinterpret_cast<nv_bfloat16*>(q.data_ptr()), cache, partition,
        reinterpret_cast<Out*>(output.data_ptr()),
        tmp_bytes_ ? reinterpret_cast<Out*>(tmp_.data_ptr()) : nullptr, lse, 1.f, 1e4f, stream)));
  }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  pybind11::class_<PagedPlan, std::shared_ptr<PagedPlan>>(m, "PagedPlan")
      .def(pybind11::init<int64_t, int64_t, bool, int64_t>())
      .def("run", &PagedPlan::run).def("run_partial", &PagedPlan::run_partial)
      .def_property_readonly("partial_buffer", &PagedPlan::partial_buffer)
      .def_property_readonly("partitions", &PagedPlan::partitions);
}
