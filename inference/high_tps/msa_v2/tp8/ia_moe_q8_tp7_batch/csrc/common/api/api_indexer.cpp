// Index part of the multi-request TP7 stack's host API (rank0): the per-layer plan of the index
// kernel (its weights, its private arena sized by the plan constants, the addresses of the peers'
// selection records, the ACK words and the publication ticket of the layer's slot), the
// request-table and paged-pool words of a call and the launch blob (the kernel extensions launch
// it, api_kernels.cpp). Registered by tp7b_register_indexer.
#include "api_common.h"
#include "ia_m3_abi.h"
#include "indexer_batch_abi.h"
#include "indexer_batch_launch.h"
#include "kernel_entry.h"
#include "moe_m3_abi.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <limits>
#include <memory>
#include <string>
#include <torch/extension.h>

namespace py = pybind11;

namespace tp7b_indexer {
namespace {

namespace sl = m3batch::slot;
constexpr const char *kStateCapsule = "tp7_batch_index_layer_state";
// Work flags of one index launch (indexer_batch_launch.h; the codes of the single-request stack's
// index schedule, which interface.py uses):
// kIndexWork computes the index of the launch's index layer, kOwnerWork the OWNER work of the
// current layer; kIndexChainIn marks the layer's first launch as the programmatic dependent of the
// preceding MoE.
using m3idxb::kIndexChainIn;
using m3idxb::kIndexWork;
using m3idxb::kOwnerWork;
// Bounds of the plan arguments the kernels hold in 32-bit fields (interface.py checks them before
// it loads the extensions).
constexpr int64_t kMaxRequestIds = std::numeric_limits<int32_t>::max();
constexpr int64_t kMaxContext = std::numeric_limits<int32_t>::max() - 1024;

struct RankState {
  int64_t max_requests = 0, max_context = 0, index_key_capacity = 0;
  uint8_t *selection_peers[m3ia::kWorld] = {}; // attention rank p: its main IA arena + kSelRec
  uint32_t *acks = nullptr;                    // rank0 control page + kAck
  uint32_t *pub_ticket = nullptr;              // rank0 control page + kPubTicket
  float *proj_partial_scratch = nullptr;       // the plan's PROJ partial sums (every layer)
  uint64_t proj_partial_bytes = 0;
  uint8_t *arena = nullptr;            // the layer's private arena
  const uint8_t *proj_pages = nullptr; // the layer's PROJ unit pages
};

RankState *state_of(const py::dict &state) {
  return tp7b::state_of<RankState>(state, "index layer state");
}
using tp7b::keep;
using tp7b::tensor_of;

// The layer's index plan on rank0. slot: slab_slot of the layer; max_requests: rows of the block
// tables and of the raw index-key rings; max_context: the largest past of a request;
// index_key_capacity: u32 entries of the private arena's key region (m3batch::index_key_words
// summed over the request slots of a call may not exceed it); lookahead: the layer's
// idx_lookahead, checked only (the index kernel reads it from the attention plan's MegaArgs, which
// the launch blob carries); weights: input_gamma, wq [2048, 7168]
// (the 16 index Q heads), wq_scales, wk [128, 7168], wk_scales, q_gamma, k_gamma, compress_query.
py::dict plan_indexer(const py::dict &slot, int64_t device_index, int64_t max_requests,
                      int64_t max_context, int64_t index_key_capacity, const py::dict &weights,
                      int64_t lookahead, const torch::Tensor &proj_partial_scratch) {
  const tp7b::SlotAddresses a = tp7b::slot_addresses_of(slot);
  TORCH_CHECK(slot["rank"].cast<int64_t>() == 0, "the index kernel runs on rank0");
  TORCH_CHECK(max_requests >= 1 && max_requests <= kMaxRequestIds, "max_requests must lie in 1 .. ",
              kMaxRequestIds);
  TORCH_CHECK(max_context >= 0 && max_context <= kMaxContext, "max_context must lie in 0 .. ",
              kMaxContext);
  TORCH_CHECK(index_key_capacity >= 0, "index_key_capacity must be non-negative");
  TORCH_CHECK(lookahead == 0 || lookahead == 1, "lookahead must be 0 or 1");
  const int device = int(device_index);
  tp7b::check_cuda(cudaSetDevice(device), "cudaSetDevice");
  using tp7b::check_tensor;
  constexpr int64_t kQRows = int64_t(m3ia::kIdxHeads) * m3ia::kIdxDim;
  check_tensor(tensor_of(weights, "input_gamma"), "input_gamma", torch::kBFloat16, {m3ia::kH},
               device);
  check_tensor(tensor_of(weights, "wq"), "index wq", torch::kUInt8, {kQRows, m3ia::kH}, device);
  check_tensor(tensor_of(weights, "wq_scales"), "index wq_scales", torch::kUInt8,
               {kQRows, m3ia::kG}, device);
  check_tensor(tensor_of(weights, "wk"), "index wk", torch::kUInt8, {m3ia::kIdxDim, m3ia::kH},
               device);
  check_tensor(tensor_of(weights, "wk_scales"), "index wk_scales", torch::kUInt8,
               {m3ia::kIdxDim, m3ia::kG}, device);
  for (const char *name : {"q_gamma", "k_gamma", "compress_query"})
    check_tensor(tensor_of(weights, name), name, torch::kBFloat16, {m3ia::kIdxDim}, device);
  // The PROJ partial-sum scratch of the plan (one allocation shared by every layer, ia_m3_abi.h).
  TORCH_CHECK(proj_partial_scratch.is_cuda() && proj_partial_scratch.device().index() == device &&
                  proj_partial_scratch.is_contiguous() &&
                  uint64_t(proj_partial_scratch.nbytes()) >= m3ia::kProjPartialScratchBytes &&
                  reinterpret_cast<uintptr_t>(proj_partial_scratch.data_ptr()) % 256 == 0,
              "proj_partial_scratch must be a contiguous allocation of at least ",
              m3ia::kProjPartialScratchBytes, " bytes on cuda:", device);

  auto rs = std::make_unique<RankState>();
  rs->max_requests = max_requests;
  rs->max_context = max_context;
  rs->index_key_capacity = index_key_capacity;
  for (int p = 1; p < m3ia::kWorld; ++p)
    rs->selection_peers[p] = a.ia_main[p] + m3ia::arena::kSelRec;
  rs->acks = reinterpret_cast<uint32_t *>(a.control[0] + sl::kAck);
  rs->pub_ticket = reinterpret_cast<uint32_t *>(a.control[0] + sl::kPubTicket);
  rs->proj_partial_scratch = static_cast<float *>(proj_partial_scratch.data_ptr());
  rs->proj_partial_bytes = uint64_t(proj_partial_scratch.nbytes());

  // The private arena of the layer: plan constants size it; zeroed once here (its tickets and
  // claim words start from zero; the kernel's last arrival of a call resets them).
  const m3idxb::PrivLayout layout = m3idxb::priv_layout(int32_t(max_context), index_key_capacity);
  py::dict t;
  const auto u8 = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device);
  torch::Tensor arena = torch::zeros({int64_t(layout.bytes)}, u8);
  rs->arena = static_cast<uint8_t *>(arena.data_ptr());
  t["arena"] = arena;
  for (const char *name : {"input_gamma", "wq", "wq_scales", "wk", "wk_scales", "q_gamma",
                           "k_gamma", "compress_query"})
    t[name] = keep(tensor_of(weights, name));
  // The PROJ unit pages of the layer (the index kernel's packer).
  torch::Tensor pages = torch::empty({int64_t(tp7b_idx_pages_bytes())}, u8);
  const int rc = tp7b_idx_pack(
      t["wq"].cast<torch::Tensor>().data_ptr(), t["wq_scales"].cast<torch::Tensor>().data_ptr(),
      t["wk"].cast<torch::Tensor>().data_ptr(), t["wk_scales"].cast<torch::Tensor>().data_ptr(),
      pages.data_ptr(), at::cuda::getCurrentCUDAStream(device).stream());
  TORCH_CHECK(rc == 0, "index PROJ page packing failed: ", cudaGetErrorString(cudaError_t(rc)));
  rs->proj_pages = static_cast<const uint8_t *>(pages.data_ptr());
  t["proj_pages"] = pages;
  t["proj_partial_scratch"] = proj_partial_scratch; // shared: a reference, not a copy
  tp7b::check_cuda(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream(device).stream()),
                   "index plan");
  py::dict state;
  state["handle"] = py::capsule(rs.release(), kStateCapsule);
  state["tensors"] = t;
  state["closed"] = false;
  state["slot"] = slot["slot"];
  state["device"] = device_index;
  state["arena_bytes"] = int64_t(layout.bytes);
  return state;
}

// The request-table and paged-pool words of an index launch (m3ia::IndexerBatchArgs) from the
// index layer's arguments and the plan constants.
m3ia::IndexerBatchArgs batch_args(const RankState &rs, const m3ia::MegaArgs &input) {
  m3ia::IndexerBatchArgs b{};
  b.requests = input.requests;
  b.block_tables = input.block_tables;
  b.pool_ki = input.pool_ki;
  b.pool_ki_scales = input.pool_ki_scales;
  b.index_key_capacity = rs.index_key_capacity;
  b.table_pitch = input.table_pitch;
  b.max_requests = int32_t(rs.max_requests);
  b.max_context = int32_t(rs.max_context);
  b.sum_stride = m3batch::group_stride(int(rs.max_context));
  b.proj_partial_scratch = rs.proj_partial_scratch;
  b.proj_partial_bytes = rs.proj_partial_bytes;
  return b;
}

void check_launch(const py::bytes &index_blob, const py::bytes &owner_blob, int64_t work,
                  const py::object &prev_moe, bool chain_in, m3ia::MegaArgs &input,
                  m3ia::MegaArgs &owner) {
  TORCH_CHECK(work > 0 && (work & ~int64_t(kIndexWork | kOwnerWork)) == 0,
              "invalid index work flags");
  owner = tp7b::blob_of<m3ia::MegaArgs>(owner_blob, "index owner arguments");
  input = tp7b::blob_of<m3ia::MegaArgs>(index_blob, "index input arguments");
  TORCH_CHECK(owner.rank == 0 && owner.panel == 0 && input.rank == 0,
              "the index kernel takes rank0's main-panel arguments");
  const uint8_t *packets = nullptr;
  if (!prev_moe.is_none()) {
    const auto previous =
        tp7b::blob_of<m3moe::MoeArgsMx>(prev_moe.cast<py::bytes>(), "index predecessor MoE");
    TORCH_CHECK(previous.rank == 0, "rank0's index kernel follows rank0's MoE kernel");
    packets = previous.peers[0];
  }
  TORCH_CHECK(!chain_in || packets != nullptr, "a chained index launch needs the predecessor MoE");
  owner.moe_ag = packets;
  input.moe_ag = packets;
}

// The launch blob (m3idxb::IndexerBatchLaunch; its prefix is the IndexerBatchArgs words).
py::bytes indexer_args(const py::dict &state, const py::bytes &index_blob,
                       const py::bytes &owner_blob, int64_t work, const py::object &prev_moe,
                       bool chain_in) {
  RankState *rs = state_of(state);
  m3ia::MegaArgs input{}, owner{};
  check_launch(index_blob, owner_blob, work, prev_moe, chain_in, input, owner);
  m3idxb::IndexerBatchLaunch l{};
  l.batch = batch_args(*rs, input);
  l.index = input;
  l.owner = owner;
  l.priv = rs->arena;
  l.proj_pages = rs->proj_pages;
  l.pub_ticket = rs->pub_ticket;
  l.acks = rs->acks;
  for (int p = 0; p < m3ia::kWorld; ++p)
    l.sel[p] = rs->selection_peers[p];
  l.work = int(work) | (chain_in ? kIndexChainIn : 0);
  return tp7b::bytes_of(l);
}

void close_indexer(const py::dict &state) {
  if (state["closed"].cast<bool>())
    return;
  state["closed"] = true;
  delete static_cast<RankState *>(state["handle"].cast<py::capsule>().get_pointer());
  state["tensors"] = py::dict();
}

} // namespace
} // namespace tp7b_indexer

void tp7b_register_indexer(py::module_ &m) {
  using namespace tp7b_indexer;
  m.def("plan_indexer", &plan_indexer, py::arg("slot"), py::arg("device_index"),
        py::arg("max_requests"), py::arg("max_context"), py::arg("index_key_capacity"),
        py::arg("weights"), py::arg("lookahead"), py::arg("proj_partial_scratch"));
  m.def("indexer_args", &indexer_args, py::arg("state"), py::arg("index_blob"),
        py::arg("owner_blob"), py::arg("work"), py::arg("prev_moe") = py::none(),
        py::arg("chain_in") = false);
  m.def("close_indexer", &close_indexer);
  m.attr("PROJ_PARTIAL_SCRATCH_BYTES") = py::int_(int64_t(m3ia::kProjPartialScratchBytes));
  m.attr("INDEX_WORK") = py::int_(kIndexWork);
  m.attr("OWNER_WORK") = py::int_(kOwnerWork);
  m.attr("MAX_REQUEST_IDS") = py::int_(kMaxRequestIds);
  m.attr("MAX_CONTEXT") = py::int_(kMaxContext);
}
