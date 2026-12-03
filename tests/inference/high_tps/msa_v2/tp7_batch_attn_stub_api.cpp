// Host binding of the rank0 stand-in of the single-layer attention checks (tp7_batch_attn_stub.cu):
// one launch on the current stream (capturable), the argument checks, the layout constants the
// Python side reads.
#include "tp7_batch_attn_stub.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <vector>

namespace py = pybind11;

namespace {

constexpr int64_t kNCap = 512;
constexpr int64_t kHidden = 7168;
constexpr int64_t kSelRecPerTok = 23;

void check(const torch::Tensor &t, const char *name, torch::ScalarType dtype, int64_t device) {
  TORCH_CHECK(t.is_cuda() && t.device().index() == device, name, " must live on cuda:", device);
  TORCH_CHECK(t.scalar_type() == dtype && t.is_contiguous(), name,
              " has the wrong dtype or is not contiguous");
}

// requests / moe_arena / control and ia_main[8]: device addresses (rank0's mapping of the layer's
// slot); sel_words int32 [512, 23, 3]; x / residual / residual_out / attn_out BF16 [rows, 7168];
// status int32 [4].
void stub_launch(int64_t requests, const std::vector<int64_t> &ia_main, int64_t moe_arena,
                 int64_t control, const torch::Tensor &sel_words, const torch::Tensor &x,
                 const torch::Tensor &residual, const torch::Tensor &residual_out,
                 const torch::Tensor &attn_out, const torch::Tensor &status, int64_t work,
                 int64_t device) {
  TORCH_CHECK(ia_main.size() == size_t(tp7b_attn_stub::kWorld),
              "ia_main: one main IA arena per rank");
  TORCH_CHECK(requests != 0 && moe_arena != 0 && control != 0, "slot addresses must be non-zero");
  check(sel_words, "sel_words", torch::kInt32, device);
  TORCH_CHECK(sel_words.dim() == 3 && sel_words.size(0) == kNCap &&
                  sel_words.size(1) == kSelRecPerTok && sel_words.size(2) == 3,
              "sel_words must be int32 [512, 23, 3]");
  for (const auto &[t, name] :
       {std::pair{&x, "x"}, std::pair{&residual, "residual"},
        std::pair{&residual_out, "residual_out"}, std::pair{&attn_out, "attn_out"}}) {
    check(*t, name, torch::kBFloat16, device);
    TORCH_CHECK(t->dim() == 2 && t->size(1) == kHidden && t->size(0) == x.size(0), name,
                " must be [rows, 7168] like x");
  }
  check(status, "status", torch::kInt32, device);
  TORCH_CHECK(status.numel() >= tp7b_attn_stub::kStatusWords,
              "status holds the stand-in's status words");
  tp7b_attn_stub::StubArgs a{};
  a.requests = reinterpret_cast<const void *>(requests);
  for (int p = 0; p < tp7b_attn_stub::kWorld; ++p)
    a.ia_main[p] = reinterpret_cast<uint8_t *>(ia_main[size_t(p)]);
  a.moe_arena = reinterpret_cast<uint8_t *>(moe_arena);
  a.control = reinterpret_cast<uint8_t *>(control);
  a.sel_words = reinterpret_cast<const uint32_t *>(sel_words.data_ptr());
  a.x = reinterpret_cast<const uint16_t *>(x.data_ptr());
  a.residual = reinterpret_cast<const uint16_t *>(residual.data_ptr());
  a.residual_out = reinterpret_cast<uint16_t *>(residual_out.data_ptr());
  a.attn_out = reinterpret_cast<uint16_t *>(attn_out.data_ptr());
  a.status = reinterpret_cast<uint32_t *>(status.data_ptr());
  a.work = int32_t(work);
  const c10::cuda::CUDAGuard guard{c10::DeviceIndex(device)};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(int(device)).stream();
  const int rc = tp7b_attn_stub_launch(&a, stream);
  TORCH_CHECK(rc == 0, "rank0 stand-in launch failed: ", cudaGetErrorString(cudaError_t(rc)));
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("stub_launch", &stub_launch, py::arg("requests"), py::arg("ia_main"), py::arg("moe_arena"),
        py::arg("control"), py::arg("sel_words"), py::arg("x"), py::arg("residual"),
        py::arg("residual_out"), py::arg("attn_out"), py::arg("status"), py::arg("work"),
        py::arg("device"));
  m.attr("WORK_PUBLISH") = py::int_(tp7b_attn_stub::kPublish);
  m.attr("WORK_OWNER") = py::int_(tp7b_attn_stub::kOwner);
  m.attr("WORK_RESIDUAL") = py::int_(tp7b_attn_stub::kResidual);
  m.attr("WORK_ALL") = py::int_(tp7b_attn_stub::kAllWork);
  m.attr("STATUS_PUB_MISMATCH") = py::int_(tp7b_attn_stub::kStatusPubMismatch);
  m.attr("STATUS_EPOCH") = py::int_(tp7b_attn_stub::kStatusEpoch);
  m.attr("STATUS_PUB") = py::int_(tp7b_attn_stub::kStatusPub);
  m.attr("STATUS_CALLS") = py::int_(tp7b_attn_stub::kStatusCalls);
  m.attr("STATUS_WORDS") = py::int_(tp7b_attn_stub::kStatusWords);
}
