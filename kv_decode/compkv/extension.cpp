#include <torch/extension.h>

void exact_decode(torch::Tensor q, torch::Tensor kv, torch::Tensor out,
                  torch::Tensor lse, torch::Tensor tmp, int64_t length);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("exact_decode", &exact_decode);
}
