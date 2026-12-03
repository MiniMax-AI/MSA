// Read-only access to the per-rank arenas of the eight-rank layer stack (ia_moe_q8_dcp8) for the
// tests, without extending the production Python ABI. The arena of a layer is taken from the
// argument blob the module launches the layer with (m3ia::MegaArgs / m3moe::MoeArgsMx: peers[rank]
// is this rank's arena of the layer's pool slot); the layout constants and record offsets are those
// of the production headers. Host code only.
#include "ia_m3_abi.h"
#include "moe_m3_abi.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <torch/extension.h>

namespace py = pybind11;

namespace {

template <typename T> T blob_as(const py::bytes &blob, const char *what) {
  const std::string s = blob;
  TORCH_CHECK(s.size() == sizeof(T), what, ": argument blob of ", s.size(), " bytes, expected ",
              sizeof(T));
  T value;
  std::memcpy(&value, s.data(), sizeof(T));
  return value;
}

// A copy of bytes [offset, offset + nbytes) of an arena of arena_bytes bytes (device memory of this
// process).
torch::Tensor copy_out(const uint8_t *arena, size_t arena_bytes, int64_t offset, int64_t nbytes) {
  TORCH_CHECK(arena != nullptr, "the argument blob names no arena");
  TORCH_CHECK(offset >= 0 && nbytes > 0 && size_t(offset) + size_t(nbytes) <= arena_bytes,
              "read of ", nbytes, " bytes at ", offset, " leaves the arena of ", arena_bytes,
              " bytes");
  cudaPointerAttributes attributes{};
  TORCH_CHECK(cudaPointerGetAttributes(&attributes, arena) == cudaSuccess &&
                  attributes.type == cudaMemoryTypeDevice,
              "the arena is not device memory of this process");
  const auto options =
      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, attributes.device);
  return torch::from_blob(const_cast<uint8_t *>(arena) + offset, {nbytes}, options).clone();
}

torch::Tensor read_ia(const py::bytes &blob, int64_t offset, int64_t nbytes) {
  const auto args = blob_as<m3ia::MegaArgs>(blob, "read_ia");
  TORCH_CHECK(args.rank >= 0 && args.rank < m3ia::kWorld, "rank ", args.rank, " out of range");
  return copy_out(args.peers[args.rank], m3ia::arena::kArenaBytes, offset, nbytes);
}

torch::Tensor read_moe(const py::bytes &blob, int64_t offset, int64_t nbytes) {
  const auto args = blob_as<m3moe::MoeArgsMx>(blob, "read_moe");
  TORCH_CHECK(args.rank >= 0 && args.rank < m3moe::kWorld, "rank ", args.rank, " out of range");
  return copy_out(args.peers[args.rank], m3moe::arena::kArenaBytes, offset, nbytes);
}

py::dict ia_layout() {
  namespace a = m3ia::arena;
  py::dict d;
  d["arena_bytes"] = int64_t(a::kArenaBytes);
  d["grid"] = int64_t(m3ia::kGrid);
  d["epoch"] = int64_t(a::kEpochAttn);
  d["tokens"] = int64_t(m3ia::kQ);
  d["world"] = int64_t(m3ia::kWorld);
  d["record_bytes"] = int64_t(m3ia::kRecBytes);
  d["sel_rec_per_tok"] = int64_t(a::kSelRecPerTok);
  d["sel_rec_slots"] = int64_t(a::kSelRecSlots);
  d["qk_proj"] = int64_t(a::kQkProj);
  d["qk_proj_tok"] = int64_t(a::kQkProjTok);
  d["idx_rows_local"] = int64_t(m3ia::kIdxRowsLocal);
  d["xq_idx"] = int64_t(a::kXqIdx);
  d["xq_idx_scales"] = int64_t(a::kXqIdxScales);
  d["hidden"] = int64_t(m3ia::kH);
  d["hidden_groups"] = int64_t(m3ia::kG);
  // the index Q record inbox of one request: [bank 2][row 16 t + head][records]
  constexpr int64_t q_rows = int64_t(m3ia::kIdxHeads) * m3ia::kTokensPerRequest;
  d["q_rows"] = q_rows;
  d["q_rec_per_row"] = int64_t(a::kQ8ReqBytes) / (2 * q_rows * m3ia::kRecBytes);
  d["owner_rows"] = int64_t(m3ia::kOwnerRows);
  d["ag_rec_per_tok"] = int64_t(m3ia::kAgRecPerTok);
  d["ag_rec_per_group"] = int64_t(m3ia::kAgRecPerGroup);
  // the attention items, COMBINE and OPROJ records
  d["q_heads"] = int64_t(m3ia::kQHeads);
  d["heads"] = int64_t(m3ia::kMaxHeads);
  d["head_dim"] = int64_t(m3ia::kD);
  d["value_dim"] = int64_t(m3ia::kV);
  d["max_global_splits"] = int64_t(a::kMaxGlobalSplits);
  d["attn_rec_per_head"] = int64_t(a::kAttnRecPerHead);
  d["oproj_groups"] = int64_t(m3ia::oproj_groups(m3ia::kMaxHeads));
  d["owner_chunks"] = int64_t(m3ia::kOwnerChunks);
  d["rs_rec_per_tok"] = int64_t(m3ia::kAttnRsRecPerTok);
  d["rs_rec_elems"] = int64_t(m3ia::kAttnRsRecElems);
  return d;
}

py::dict moe_layout() {
  namespace a = m3moe::arena;
  py::dict d;
  d["arena_bytes"] = int64_t(a::kArenaBytes);
  d["grid"] = int64_t(m3moe::kGrid);
  d["epoch"] = int64_t(a::kEpochMoe);
  d["record_bytes"] = int64_t(m3moe::kRecBytes);
  d["owner_rows"] = int64_t(m3moe::kOwnerRows);
  d["ag_rec_per_tok"] = int64_t(m3moe::kMoeAgRecPerTok);
  d["ag_rec_per_page"] = int64_t(m3moe::kMoeAgRecPerPage);
  d["ag_packet_rec_per_page"] = int64_t(m3moe::kMoeAgPacketRecPerPage);
  d["ag_pages"] = int64_t(m3moe::kDownPagesPerSlice);
  d["ag_rows_per_page"] = int64_t(m3moe::kDownRowsPerPage);
  d["top_experts"] = int64_t(m3moe::kTopExperts);
  d["routed_f"] = int64_t(m3moe::kRoutedF);
  d["act_routed_records"] = int64_t(a::kActRoutedRecords);
  d["act"] = int64_t(a::kAct);
  d["shared_f"] = int64_t(m3moe::kSharedF);
  return d;
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("read_ia", &read_ia,
        "bytes [offset, offset + nbytes) of the IA arena named by an IA argument blob");
  m.def("read_moe", &read_moe,
        "bytes [offset, offset + nbytes) of the MoE arena named by a MoE argument blob");
  m.def("ia_layout", &ia_layout);
  m.def("moe_layout", &moe_layout);
  m.def("selrec_off", [](int tok, int rec) { return int64_t(m3ia::arena::selrec_off(tok, rec)); });
  m.def("qrec_off", [](int req, uint32_t epoch, int row, int rec) {
    return int64_t(m3ia::arena::qrec_off(req, epoch, row, rec));
  });
  m.def("qag_off",
        [](int tok, int head, int lane) { return int64_t(m3ia::arena::qag_off(tok, head, lane)); });
  m.def("pvin_off",
        [](int tok, int slot, int h) { return int64_t(m3ia::arena::pvin_off(tok, slot, h)); });
  m.def("orec_off", [](int group, int tok, int rec) {
    return int64_t(m3ia::arena::orec_off(group, tok, rec));
  });
  m.def("inbox1_off", [](uint32_t epoch, int src, int cprime, int tok, int rec) {
    return int64_t(m3ia::arena::inbox1_off(epoch, src, cprime, tok, rec));
  });
  m.def("inbox2_off", [](uint32_t epoch, int owner, int tok, int rec) {
    return int64_t(m3ia::arena::inbox2_off(epoch, owner, tok, rec));
  });
  m.def("moe_inbox2_off", [](uint32_t epoch, int owner, int tok, int rec) {
    return int64_t(m3moe::arena::moe_inbox2_off(epoch, owner, tok, rec));
  });
  m.def("norm_rs_off",
        [](int tok, int rep) { return int64_t(m3moe::arena::norm_rs_off(tok, rep)); });
  m.def("act_routed_off",
        [](int sel, int tok) { return int64_t(m3moe::arena::act_routed_off(sel, tok)); });
}
