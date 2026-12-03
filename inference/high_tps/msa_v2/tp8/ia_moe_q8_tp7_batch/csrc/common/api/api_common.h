#pragma once
// Host helpers shared by the binding units of the multi-request TP7 stack: the register functions
// of the host API parts (the plan extension's slab, attention, index and MoE parts, api_moe.h
// declaring the MoE one; the kernel extensions' kernel part), the layout constants every extension
// exports, tensor checks, and the addresses of one layer's slot as the slab API hands them to the
// layer plans.
//
// The layer plans take plain addresses (Python ints) rather than the slab object, so each part of
// the API depends only on the slot layout (slot_layout.h).
#include "slot_layout.h"
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <torch/extension.h>
#include <vector>

void tp7b_register_slab(pybind11::module_ &m);
void tp7b_register_attn(pybind11::module_ &m);
void tp7b_register_indexer(pybind11::module_ &m);
// A kernel extension's instances: their segment, initialization and launches (api_kernels.cpp).
void tp7b_register_kernels(pybind11::module_ &m);

namespace tp7b {

// The layout constants of every extension of the module; the Python side checks its own copies
// against them.
inline void register_layout_constants(pybind11::module_ &m) {
  m.attr("WORLD_SIZE") = pybind11::int_(m3batch::kWorld);
  m.attr("TOKENS_PER_REQUEST") = pybind11::int_(m3batch::kTokensPerRequest);
  m.attr("MAX_REQUESTS") = pybind11::int_(m3batch::kMaxB);
  m.attr("TOKEN_CAPACITY") = pybind11::int_(m3batch::kNCap);
  m.attr("PAGE_TOKENS") = pybind11::int_(m3batch::kPageTokens);
  m.attr("PAGE_BLOCKS") = pybind11::int_(m3batch::kPageBlocks);
  m.attr("REQUEST_TABLE_WORDS") = pybind11::int_(m3batch::kRequestTableWords);
  m.attr("WORD_PAST") = pybind11::int_(m3batch::kWordPast);
  m.attr("WORD_REQ_ID") = pybind11::int_(m3batch::kWordReqId);
}

inline void check_cuda(cudaError_t e, const char *what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

inline torch::Tensor u8(int64_t bytes, int device) {
  return torch::empty({bytes},
                      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device));
}

// A required tensor of a plan-argument dict.
inline torch::Tensor tensor_of(const pybind11::dict &d, const char *name) {
  TORCH_CHECK(d.contains(name), "plan tensor ", name, " is required");
  return d[name].cast<torch::Tensor>();
}

// The plan's own copy of a caller tensor.
inline torch::Tensor keep(const torch::Tensor &t) { return t.detach().clone(); }

// The host state behind a plan-state dict (what: the part, for the error), checked open.
template <typename State> State *state_of(const pybind11::dict &state, const char *what) {
  TORCH_CHECK(!state["closed"].cast<bool>(), what, " already closed");
  auto *s = static_cast<State *>(state["handle"].cast<pybind11::capsule>().get_pointer());
  TORCH_CHECK(s != nullptr, what, " already closed");
  return s;
}

inline void check_tensor(const torch::Tensor &t, const char *name, torch::ScalarType dtype,
                         torch::IntArrayRef shape, int device, bool row_aligned = false) {
  TORCH_CHECK(t.is_cuda() && t.device().index() == device, name, " must live on cuda:", device);
  TORCH_CHECK(t.scalar_type() == dtype, name, " has dtype ", t.scalar_type(), "; expected ", dtype);
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.sizes() == shape, name, " has shape ", t.sizes(), "; expected ", shape);
  if (row_aligned)
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name,
                " must be 16-byte aligned (the kernels access its rows with 16-byte vectors)");
}

// Row tensors [rows, cols] of a call: rows a multiple of 8 up to kNCap (the kernels touch the first
// N = 8 B rows, N from the request table; the host keeps N <= rows).
inline int64_t check_rows(const torch::Tensor &t, const char *name, int64_t cols,
                          torch::ScalarType dtype, int device, bool row_aligned) {
  TORCH_CHECK(t.dim() == 2, name, " must be [rows, ", cols, "]");
  const int64_t rows = t.size(0);
  TORCH_CHECK(rows >= m3batch::kTokensPerRequest && rows <= m3batch::kNCap &&
                  rows % m3batch::kTokensPerRequest == 0,
              name, " holds a multiple of 8 rows up to ", m3batch::kNCap, ", got ", rows);
  check_tensor(t, name, dtype, {rows, cols}, device, row_aligned);
  return rows;
}

// One parity of the request table: int32 [kRequestTableWords], 16-byte aligned.
inline void check_requests(const torch::Tensor &words, int device) {
  check_tensor(words, "requests", torch::kInt32, {m3batch::kRequestTableWords}, device, true);
}

// The addresses of one layer's slot (slab_slot): the main IA, tail IA, MoE arena and control page
// of every rank as this process maps them, and this rank's panel region.
struct SlotAddresses {
  int slot = 0;
  uint8_t *ia_main[m3batch::kWorld] = {};
  uint8_t *ia_tail[m3batch::kWorld] = {};
  uint8_t *moe[m3batch::kWorld] = {};
  uint8_t *control[m3batch::kWorld] = {};
  float *panel = nullptr;
};

inline SlotAddresses slot_addresses_of(const pybind11::dict &slot) {
  SlotAddresses a;
  a.slot = slot["slot"].cast<int>();
  const auto read = [&](const char *key, uint8_t **out) {
    const auto v = slot[key].cast<std::vector<int64_t>>();
    TORCH_CHECK(v.size() == size_t(m3batch::kWorld), "slot ", key, ": one address per rank");
    for (int r = 0; r < m3batch::kWorld; ++r) {
      TORCH_CHECK(v[size_t(r)] != 0 && v[size_t(r)] % int64_t(m3batch::slot::kAlign) == 0, "slot ",
                  key, "[", r, "] must be a page-aligned address");
      out[r] = reinterpret_cast<uint8_t *>(v[size_t(r)]);
    }
  };
  read("ia_main", a.ia_main);
  read("ia_tail", a.ia_tail);
  read("moe", a.moe);
  read("control", a.control);
  const int64_t panel = slot["panel"].cast<int64_t>();
  TORCH_CHECK(panel != 0 && panel % int64_t(m3batch::slot::kAlign) == 0,
              "slot panel must be a page-aligned address");
  a.panel = reinterpret_cast<float *>(panel);
  return a;
}

template <typename T> T blob_of(const pybind11::bytes &b, const char *what) {
  const std::string s = b;
  TORCH_CHECK(s.size() == sizeof(T), what, ": argument blob of ", s.size(), " bytes, expected ",
              sizeof(T));
  T v;
  std::memcpy(&v, s.data(), sizeof(T));
  return v;
}

template <typename T> pybind11::bytes bytes_of(const T &v) {
  return pybind11::bytes(reinterpret_cast<const char *>(&v), sizeof(T));
}

} // namespace tp7b
