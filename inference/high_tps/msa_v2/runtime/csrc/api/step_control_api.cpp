// Host binding of the step control and embedding gather kernel: two entry points, one kernel (step_control.cu).
// Every call is one kernel launch on the current CUDA stream (one graph node when captured); no host sync, every
// control word is read on the device. Shape and dtype checks run on the host.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

#include "step_control.h"

namespace {
using namespace step_control;

void check_words(const torch::Tensor& t, const char* name, int64_t numel, torch::ScalarType dtype = torch::kInt32) {
  TORCH_CHECK(t.is_cuda(), name, " must live on a CUDA device");
  TORCH_CHECK(t.scalar_type() == dtype, name, " has the wrong dtype");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(numel < 0 || t.numel() == numel, name, " must have ", numel, " elements, got ", t.numel());
}

void launch_or_throw(const StepCtlArgs& args, const torch::Tensor& on) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(on.get_device()).stream();
  const cudaError_t err = launch_step_ctl(args, stream);
  TORCH_CHECK(err == cudaSuccess, "step control launch failed: ", cudaGetErrorString(err));
}

// x[i] = table[tokens[i]] for i < tokens.numel(); ids outside [0, vocab_bound) zero the row and set error_flag |= kErrToken.
void embed_gather(torch::Tensor tokens, torch::Tensor table, torch::Tensor x, int64_t vocab_bound, torch::Tensor error_flag) {
  check_words(tokens, "tokens", -1);
  TORCH_CHECK(tokens.dim() == 1 && tokens.numel() >= 1, "tokens must be a non-empty 1-D int32 tensor");
  TORCH_CHECK(table.is_cuda() && table.dim() == 2 && table.is_contiguous(), "table must be a contiguous 2-D CUDA tensor");
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.scalar_type() == table.scalar_type(),
              "x must be a contiguous 2-D CUDA tensor with the table's dtype");
  TORCH_CHECK(x.size(0) == tokens.numel() && x.size(1) == table.size(1), "x must be [tokens, table columns]");
  const int64_t row_bytes = table.size(1) * table.element_size();
  TORCH_CHECK(row_bytes % 16 == 0, "embedding rows must be a multiple of 16 bytes");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(table.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "table and x must be 16-B aligned");
  TORCH_CHECK(vocab_bound >= 1 && vocab_bound <= table.size(0), "vocab_bound must lie in [1, table rows]");
  check_words(error_flag, "error_flag", 1);
  TORCH_CHECK(tokens.get_device() == table.get_device() && x.get_device() == table.get_device()
                  && error_flag.get_device() == table.get_device(), "all tensors must share one device");
  StepCtlArgs a{};
  a.gather.tokens = tokens.data_ptr<int32_t>();
  a.gather.table = static_cast<const uint8_t*>(table.data_ptr());
  a.gather.x = static_cast<uint8_t*>(x.data_ptr());
  a.gather.rows = static_cast<int>(tokens.numel());
  a.gather.row_chunks = static_cast<int>(row_bytes / 16);
  a.gather.vocab = static_cast<int>(vocab_bound);
  a.ctl.enabled = 0;
  a.error_flag = error_flag.data_ptr<int32_t>();
  launch_or_throw(a, x);
}

// The control words of one step (inputs first, then outputs, then the sticky error word).
void step_ctl(torch::Tensor target_predict, torch::Tensor accept_len, torch::Tensor past_in, torch::Tensor chunk_next_tokens,
              torch::Tensor eos_ids, torch::Tensor emit_mode, torch::Tensor teacher_rows, torch::Tensor past_out,
              torch::Tensor past_draft, torch::Tensor pos_verify_out, torch::Tensor pos_draft, torch::Tensor bonus,
              torch::Tensor glue_tokens, torch::Tensor out_tokens, torch::Tensor out_counts, torch::Tensor stop_flag,
              torch::Tensor error_flag) {
  check_words(target_predict, "target_predict", kQ);
  check_words(accept_len, "accept_len", 1);
  check_words(past_in, "past_in", 1);
  check_words(chunk_next_tokens, "chunk_next_tokens", kQ);
  check_words(eos_ids, "eos_ids", kMaxEos);
  check_words(emit_mode, "emit_mode", 1);
  check_words(teacher_rows, "teacher_rows", 1);
  check_words(past_out, "past_out", 1);
  check_words(past_draft, "past_draft", -1);
  const int64_t chain = past_draft.numel();
  TORCH_CHECK(chain >= 1 && chain <= kMaxChain, "past_draft must have 1..", kMaxChain, " elements");
  check_words(pos_verify_out, "pos_verify_out", kQ, torch::kInt64);
  check_words(pos_draft, "pos_draft", chain, torch::kInt64);
  check_words(bonus, "bonus", 1);
  check_words(glue_tokens, "glue_tokens", kQ);
  check_words(out_tokens, "out_tokens", -1);
  check_words(out_counts, "out_counts", -1);
  TORCH_CHECK(out_tokens.numel() >= 2 && out_counts.numel() >= 2, "out_tokens / out_counts need a count slot and a trash slot");
  check_words(stop_flag, "stop_flag", 1);
  check_words(error_flag, "error_flag", 1);
  const auto dev = target_predict.get_device();
  for (const torch::Tensor* t : {&accept_len, &past_in, &chunk_next_tokens, &eos_ids, &emit_mode, &teacher_rows, &past_out,
                                 &past_draft, &pos_verify_out, &pos_draft, &bonus, &glue_tokens, &out_tokens, &out_counts,
                                 &stop_flag, &error_flag}) {
    TORCH_CHECK(t->get_device() == dev, "all step control tensors must share one device");
  }
  StepCtlArgs a{};
  a.gather.rows = 0;
  a.ctl.target_predict = target_predict.data_ptr<int32_t>();
  a.ctl.accept_len = accept_len.data_ptr<int32_t>();
  a.ctl.past_in = past_in.data_ptr<int32_t>();
  a.ctl.chunk_next_tokens = chunk_next_tokens.data_ptr<int32_t>();
  a.ctl.eos_ids = eos_ids.data_ptr<int32_t>();
  a.ctl.emit_mode = emit_mode.data_ptr<int32_t>();
  a.ctl.teacher_rows = teacher_rows.data_ptr<int32_t>();
  a.ctl.past_out = past_out.data_ptr<int32_t>();
  a.ctl.past_draft = past_draft.data_ptr<int32_t>();
  a.ctl.pos_verify_out = pos_verify_out.data_ptr<int64_t>();
  a.ctl.pos_draft = pos_draft.data_ptr<int64_t>();
  a.ctl.bonus = bonus.data_ptr<int32_t>();
  a.ctl.glue_tokens = glue_tokens.data_ptr<int32_t>();
  a.ctl.out_tokens = out_tokens.data_ptr<int32_t>();
  a.ctl.out_counts = out_counts.data_ptr<int32_t>();
  a.ctl.stop_flag = stop_flag.data_ptr<int32_t>();
  a.ctl.chain = static_cast<int>(chain);
  a.ctl.ring_len = static_cast<int>(out_tokens.numel());
  a.ctl.counts_len = static_cast<int>(out_counts.numel());
  a.ctl.enabled = 1;
  a.error_flag = error_flag.data_ptr<int32_t>();
  launch_or_throw(a, target_predict);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("embed_gather", &embed_gather, "x[i] = table[tokens[i]] (one kernel launch)");
  m.def("step_ctl", &step_ctl, "control words of one step (one kernel launch)");
}
