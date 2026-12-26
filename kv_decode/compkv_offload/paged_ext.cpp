#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <cstring>

using bf16 = at::BFloat16;
constexpr int64_t W = 128, P = 16;

void write_token(torch::Tensor pages, torch::Tensor current, int64_t position) {
  const auto heads = pages.size(3), page = position / P, t = position % P;
  auto* dst = pages.data_ptr<bf16>();
  const auto* src = current.data_ptr<bf16>();
  for (int64_t side = 0; side < 2; ++side)
    std::memcpy(dst + (((page * 2 + side) * P + t) * heads) * W, src + side * heads * W, heads * W * sizeof(bf16));
}

// The compact update [count | kbar(h,128) | grouped(h,r) | vbar(h,128)] goes into the block-major summary regions.
void write_summary(torch::Tensor summary, torch::Tensor update, int64_t block, int64_t heads, int64_t blocks,
                   int64_t rank) {
  const auto* src = update.data_ptr<float>();
  auto* dst = summary.data_ptr<float>();
  dst[block] = src[0];
  for (int64_t h = 0; h < heads; ++h) {
    std::memcpy(dst + blocks + (h * blocks + block) * W, src + 1 + h * W, W * sizeof(float));
    std::memcpy(dst + blocks + heads * blocks * W + (h * blocks + block) * rank, src + 1 + heads * W + h * rank,
                rank * sizeof(float));
    std::memcpy(dst + blocks + heads * blocks * (W + rank) + (h * blocks + block) * W,
                src + 1 + heads * (W + rank) + h * W, W * sizeof(float));
  }
}

void gather(torch::Tensor pages, torch::Tensor ids, torch::Tensor out) {
  const auto slots = ids.size(1), heads = pages.size(3);
  const auto* source = pages.data_ptr<bf16>();
  const auto* index = ids.data_ptr<int32_t>();
  auto* target = out.data_ptr<bf16>();
  at::parallel_for(0, slots * heads, 1, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t j = task / heads, h = task % heads, page = index[h * slots + j];
      for (int64_t side = 0; side < 2; ++side)
        for (int64_t t = 0; t < P; ++t)
          std::memcpy(target + (((j * 2 + side) * P + t) * heads + h) * W,
                      source + (((page * 2 + side) * P + t) * heads + h) * W, W * sizeof(bf16));
    }
  });
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("write_token", &write_token);
  m.def("write_summary", &write_summary);
  m.def("gather", &gather);
}
