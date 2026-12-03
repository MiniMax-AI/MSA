/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Host bindings of the tensor-core mega kernel (three to eight requests per call):
// tensor-map encoding, launch-parameter assembly at prepare time, and a graph-capturable run().
#include <torch/extension.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstring>
#include <string>
#include <vector>

#include "common/kernel/include/tp4_mailbox_layout.hpp"
#include "common/kernel/include/tp4_multi_request_layout.hpp"
#include "include/sm100/common/params.cuh"

// One kernel instance per supported request count (src/mega_attention_b<N>.cu).
namespace mega_attention_b3_8::batch3 {
const KernelInstance &instance();
} // namespace mega_attention_b3_8::batch3
namespace mega_attention_b3_8::batch4 {
const KernelInstance &instance();
} // namespace mega_attention_b3_8::batch4
namespace mega_attention_b3_8::batch5 {
const KernelInstance &instance();
} // namespace mega_attention_b3_8::batch5
namespace mega_attention_b3_8::batch6 {
const KernelInstance &instance();
} // namespace mega_attention_b3_8::batch6
namespace mega_attention_b3_8::batch7 {
const KernelInstance &instance();
} // namespace mega_attention_b3_8::batch7
namespace mega_attention_b3_8::batch8 {
const KernelInstance &instance();
} // namespace mega_attention_b3_8::batch8

namespace {

using mega_attention_b3_8::KernelInstance;
using mega_attention_b3_8::Params;

const KernelInstance *const kInstances[] = {
    &mega_attention_b3_8::batch3::instance(), &mega_attention_b3_8::batch4::instance(),
    &mega_attention_b3_8::batch5::instance(), &mega_attention_b3_8::batch6::instance(),
    &mega_attention_b3_8::batch7::instance(), &mega_attention_b3_8::batch8::instance()};

// The multi-request regions of the TP4 workspace (tp4_multi_request_layout.hpp): this extension's
// 64-token mailbox and its peer-exchange region.
namespace layout = mega_atten::m3_decode::tp4_multi_request;
constexpr layout::Mailbox kMailbox = layout::kMailbox64;
constexpr layout::PeerExchange kPeerExchange = layout::kPeerExchangeB3_8;
static_assert(kMailbox.tokens == mega_attention_b3_8::mailbox::kMtTokens &&
                  kMailbox.payload_bytes == mega_attention_b3_8::mailbox::kMtPayloadBytes &&
                  layout::kMailboxEpochBytes == mega_attention_b3_8::mailbox::kMtEpochBytes,
              "the kernel's mailbox constants match the shared layout");
static_assert(kPeerExchange.control_bytes == mega_attention_b3_8::mailbox::kPxCtrlBytes &&
                  kPeerExchange.payload_bytes == mega_attention_b3_8::mailbox::kPxPayloadBytes,
              "the kernel's peer-exchange constants match the shared layout");
static_assert(mega_attention_b3_8::kGrid * 4 <= layout::kMailboxEpochBytes,
              "one generation word per CTA");
static_assert(sizeof(mega_attention_b3_8::Params) <= 4096,
              "the kernel parameters fit the classic 4 KB parameter space");

const KernelInstance &instance_for(int64_t batch) {
  const KernelInstance *found = nullptr;
  for (const KernelInstance *k : kInstances)
    if (k->batch == batch)
      found = k;
  TORCH_CHECK(found != nullptr, "mega attention: no kernel instance serves ", batch,
              " requests per call");
  return *found;
}

void check(bool ok, const std::string &message) { TORCH_CHECK(ok, "mega attention: ", message); }

void check_cuda_tensor(const at::Tensor &t, const char *name) {
  check(t.is_cuda(), std::string(name) + " must be a CUDA tensor");
  check(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
        std::string(name) + " must be 16-byte aligned");
}

CUtensorMap encode(const char *name, void *base, int rank, const uint64_t *dims,
                   const uint64_t *strides, const uint32_t *box, CUtensorMapSwizzle swizzle) {
  CUtensorMap map{};
  const uint32_t element_strides[3] = {1, 1, 1};
  const CUresult result =
      cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, base, dims, strides, box,
                             element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  check(result == CUDA_SUCCESS, std::string("cuTensorMapEncodeTiled failed for ") + name);
  return map;
}

// Row-major [rows][k] bytes viewed as [k / 128 blocks][rows][128 B]: one box of 2 K128 blocks x 128
// rows (32 KB, one ring slot) lands as [block][128 rows][128 B] with 128B swizzle: two K-major
// tcgen05 A operands.
CUtensorMap weight_map(const char *name, const at::Tensor &w, int64_t rows, int64_t k) {
  check(w.dim() == 2 && w.size(0) == rows && w.size(1) == k && w.is_contiguous(),
        std::string(name) + " must be a contiguous [rows, K] tensor");
  const uint64_t dims[3] = {128u, uint64_t(rows), uint64_t(k / 128)};
  const uint64_t strides[2] = {uint64_t(k), 128u};
  const uint32_t box[3] = {128u, uint32_t(mega_attention_b3_8::kTileM),
                           uint32_t(mega_attention_b3_8::kBlocksPerSlot)};
  return encode(name, w.data_ptr(), 3, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
}

// One packed E2M1 page [128 rows][64 B] viewed as [64][128 B], pages stride(0) bytes apart.
CUtensorMap page_map(const char *name, const at::Tensor &cache) {
  const int64_t pages = cache.size(0), stride = cache.stride(0);
  check(stride % 16 == 0 && stride >= mega_attention_b3_8::kPageDataBytes,
        std::string(name) + " page stride must cover a page and be a multiple of 16 bytes");
  const uint64_t dims[3] = {128u, 64u, uint64_t(pages)};
  const uint64_t strides[2] = {128u, uint64_t(stride)};
  const uint32_t box[3] = {128u, 64u, 1u};
  return encode(name, cache.data_ptr(), 3, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
}

uint8_t *bytes(const at::Tensor &t) { return static_cast<uint8_t *>(t.data_ptr()); }

class Plan {
public:
  Plan(py::dict tensors, py::dict scalars) {
    auto get = [&](const char *key) {
      at::Tensor t = tensors[key].cast<at::Tensor>();
      check_cuda_tensor(t, key);
      keep_.push_back(t);
      return t;
    };
    auto f = [&](const char *key) { return scalars[key].cast<double>(); };
    auto i = [&](const char *key) { return scalars[key].cast<int64_t>(); };
    kernel_ = &instance_for(i("batch"));
    std::memset(&p_, 0, sizeof(p_));
    const at::Tensor proj = get("projection"), wo = get("output_projection");
    p_.tm_proj = weight_map("projection", proj, mega_attention_b3_8::kProjRows,
                            mega_attention_b3_8::kHidden);
    p_.tm_wo = weight_map("output_projection", wo, mega_attention_b3_8::kHidden,
                          mega_attention_b3_8::kAttnK);
    const at::Tensor k = get("k"), v = get("v"), ki = get("ki");
    p_.tm_ki = page_map("ki", ki);
    p_.tm_k = page_map("k", k);
    p_.proj_sf = bytes(get("projection_sf"));
    p_.wo_sf = bytes(get("output_projection_sf"));
    p_.layer_input = reinterpret_cast<const __nv_bfloat16 *>(get("layer_input").data_ptr());
    p_.input_norm = reinterpret_cast<const __nv_bfloat16 *>(get("input_norm").data_ptr());
    const char *gammas[4] = {"q_norm", "k_norm", "qi_norm", "ki_norm"};
    for (int g = 0; g < 4; ++g)
      p_.head_norm[g] = reinterpret_cast<const __nv_bfloat16 *>(get(gammas[g]).data_ptr());
    p_.post_norm =
        reinterpret_cast<const __nv_bfloat16 *>(get("post_attention_norm_weight").data_ptr());
    p_.cos_sin = reinterpret_cast<const __nv_bfloat16 *>(get("cos_sin_cache").data_ptr());
    p_.positions = static_cast<const int64_t *>(get("positions").data_ptr());
    p_.slot_mapping = static_cast<const int64_t *>(get("slot_mapping").data_ptr());
    p_.kv_len = static_cast<const int *>(get("kv_segment_lens").data_ptr());
    p_.k_data = bytes(k);
    p_.v_data = bytes(v);
    p_.ki_data = bytes(ki);
    const at::Tensor ks = get("k_scale"), vs = get("v_scale"), kis = get("ki_scale");
    p_.k_scale = bytes(ks);
    p_.v_scale = bytes(vs);
    p_.ki_scale = bytes(kis);
    p_.k_data_stride = k.stride(0);
    p_.v_data_stride = v.stride(0);
    p_.ki_data_stride = ki.stride(0);
    p_.k_scale_stride = ks.stride(0);
    p_.v_scale_stride = vs.stride(0);
    p_.ki_scale_stride = kis.stride(0);
    const at::Tensor kv_indices = get("kv_indices"), indexer_table = get("indexer_page_table");
    p_.kv_indices = static_cast<const int *>(kv_indices.data_ptr());
    p_.indexer_table = static_cast<const int *>(indexer_table.data_ptr());
    {
      check(kv_indices.dim() == 2 && kv_indices.size(0) == kernel_->batch &&
                indexer_table.dim() == 2 && indexer_table.size(0) == kernel_->batch,
            "page tables must hold one row per request");
      check(kv_indices.size(1) <= mega_attention_b3_8::kMaxPages && kv_indices.stride(1) == 1 &&
                indexer_table.stride(1) == 1,
            "page-table rows must be contiguous and at most kMaxPages wide");
      p_.kv_table_stride = kv_indices.stride(0);
      p_.indexer_table_stride = indexer_table.stride(0);
    }
    p_.q_out = bytes(get("q"));
    p_.qi_out = bytes(get("qi"));
    p_.kv_block_indexes = static_cast<int *>(get("kv_block_indexes").data_ptr());
    p_.o_out = bytes(get("output"));
    {
      // The merged attention output read back by OPROJ: [tokens][2048] B as K-major SW128 boxes.
      const uint32_t tokens = uint32_t(8 * kernel_->batch);
      const uint64_t dims[3] = {128u, tokens, uint64_t(mega_attention_b3_8::kAttnBlocks)};
      const uint64_t strides[2] = {uint64_t(mega_attention_b3_8::kAttnK), 128u};
      const uint32_t box[3] = {128u, tokens, uint32_t(mega_attention_b3_8::kXqBoxBlocks)};
      p_.tm_o = encode("output", p_.o_out, 3, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
      // One request's 8 rows of one K128 block: the second pass of a two-pass OPROJ reloads only
      // its requests' rows.
      const uint32_t box8[3] = {128u, 8u, 1u};
      p_.tm_o8 =
          encode("output rows", p_.o_out, 3, dims, strides, box8, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p_.o_sf_out = bytes(get("output_scale"));
    p_.attention_residual = reinterpret_cast<__nv_bfloat16 *>(get("attention_residual").data_ptr());
    p_.post_attention_norm =
        reinterpret_cast<__nv_bfloat16 *>(get("post_attention_norm").data_ptr());
    p_.arena = bytes(get("arena"));
    p_.tp_unicast = reinterpret_cast<uint8_t *>(i("tp_unicast_ptr"));
    p_.tp_multicast = reinterpret_cast<uint8_t *>(i("tp_multicast_ptr"));
    // The TP4 workspace: the one-request mailbox shared with MegaAttention
    // (tp4_mailbox_layout.hpp), this extension's multi-token mailbox and, on a context with peer
    // mappings, its peer-exchange region.
    namespace mailbox = mega_atten::m3_decode::tp4_mailbox;
    static_assert(mailbox::kGenerationCount == mega_attention_b3_8::mailbox::kGenerations);
    const uint64_t workspace_bytes = uint64_t(i("tp_workspace_bytes"));
    check(workspace_bytes >= mailbox::kWorkspaceBytes,
          "the TP4 workspace is smaller than the mailbox layout");
    check(workspace_bytes >= kMailbox.end(),
          "the TP4 workspace lacks the multi-token mailbox (create the context with max_tokens >= "
          "8 per request)");
    p_.tp_mt_epoch_offset = kMailbox.epoch_offset;
    p_.tp_mt_payload_offset = kMailbox.payload_offset;
    p_.tp_rank = int(i("tp_rank"));
    check(p_.tp_rank >= 0 && p_.tp_rank < 4, "tp_rank must be in [0, 4)");
    // Peer mappings (tp_peer_ptr0..3: every rank's workspace in this process; all 0 without them)
    // select the context-parallel indexer mode, whose exchanges go through this extension's
    // peer-exchange region.
    uint8_t *peer[4];
    for (int r = 0; r < 4; ++r)
      peer[r] = reinterpret_cast<uint8_t *>(i(("tp_peer_ptr" + std::to_string(r)).c_str()));
    if (peer[0] || peer[1] || peer[2] || peer[3]) {
      check(peer[0] && peer[1] && peer[2] && peer[3] && peer[p_.tp_rank] == p_.tp_unicast,
            "malformed TP4 peer mappings (all four ranks, own rank = tp_unicast_ptr)");
      check(workspace_bytes >= kPeerExchange.end(),
            "the TP4 workspace lacks the peer-exchange region (create the context for the mega "
            "backend)");
      p_.tp_px_offset = kPeerExchange.offset;
      p_.tp_px_ctrl_bytes = kPeerExchange.control_bytes;
      p_.tp_px_payload_bytes = kPeerExchange.payload_bytes;
      for (int r = 0; r < 4; ++r)
        p_.tp_peer[r] = peer[r];
    }
    {
      if (p_.tp_px_payload_bytes != 0) {
        p_.xq_image = p_.tp_unicast + p_.tp_px_offset + p_.tp_px_ctrl_bytes +
                      p_.tp_px_payload_bytes - mega_attention_b3_8::mailbox::kPxXqBytes;
        p_.xq_atoms = p_.xq_image + mega_attention_b3_8::mailbox::kPxXqImageBytes;
      } else {
        p_.xq_image = p_.arena + kernel_->offsets.xq;
        p_.xq_atoms = p_.arena + kernel_->offsets.xq_atoms;
      }
      const uint32_t tokens = uint32_t(8 * kernel_->batch);
      check(uint64_t(tokens) * mega_attention_b3_8::kHidden <=
                mega_attention_b3_8::mailbox::kPxXqImageBytes,
            "the activation image fits the peer-exchange region's tail");
      const uint64_t dims[3] = {128u, tokens, uint64_t(mega_attention_b3_8::kHiddenBlocks)};
      const uint64_t strides[2] = {uint64_t(mega_attention_b3_8::kHidden), 128u};
      const uint32_t box[3] = {128u, tokens, uint32_t(mega_attention_b3_8::kXqBoxBlocks)};
      p_.tm_xq =
          encode("activation", p_.xq_image, 3, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    {
      const size_t tokens = size_t(8 * kernel_->batch);
      const size_t part_bytes = size_t(mega_attention_b3_8::kHeadQi) * 6u * tokens * 128u *
                                4u; // [head][6 splits][token][row]
      check(6u * tokens * 128u * 4u <= mega_attention_b3_8::mailbox::kPxQiPartBytes,
            "the QI partials fit their peer-exchange region slice");
      p_.qi_part = reinterpret_cast<float *>(
          p_.tp_px_payload_bytes != 0 ? p_.tp_unicast + p_.tp_px_offset + p_.tp_px_ctrl_bytes +
                                            mega_attention_b3_8::mailbox::kPxQiPartOffset
                                      : p_.arena + kernel_->offsets.part_rec + part_bytes);
    }
    p_.input_eps = float(f("input_eps"));
    p_.head_eps = float(f("head_eps"));
    p_.post_eps = float(f("post_eps"));
    p_.k_global = float(f("k_global"));
    p_.v_global = float(f("v_global"));
    p_.ki_global = float(f("ki_global"));
    // Same FP32 product as MegaAttention: scale_q * scale_k * sm_scale * log2(e), scale_q = 1.
    const float scale_q = 1.0f;
    p_.softmax_log2_scale = scale_q * p_.k_global * float(f("sm_scale")) * 1.4426950408889634f;
    p_.v_out_scale = p_.v_global;
    p_.wait_timeout_ns = uint64_t(i("wait_timeout_ns"));
    diag_ = p_.wait_timeout_ns != 0;
  }

  void run(int64_t stream) const {
    const cudaError_t status = kernel_->launch(p_, diag_, reinterpret_cast<cudaStream_t>(stream));
    check(status == cudaSuccess, std::string("launch failed: ") + cudaGetErrorString(status));
  }

private:
  Params p_;
  const KernelInstance *kernel_ = nullptr;
  bool diag_ = false;
  std::vector<at::Tensor> keep_;
};

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", [](int device) {
    for (const KernelInstance *k : kInstances) {
      const int status = k->init(device);
      check(status == 0, "kernel setup failed (" + std::to_string(status) + ", " +
                             std::to_string(k->batch) + " requests): all " +
                             std::to_string(mega_attention_b3_8::kGrid) +
                             " CTAs must be co-resident on the device");
    }
  });
  m.def("batch_sizes", []() {
    std::vector<int> sizes;
    for (const KernelInstance *k : kInstances)
      sizes.push_back(k->batch);
    return sizes;
  });
  m.def(
      "arena_bytes", [](int64_t batch) { return int64_t(instance_for(batch).arena_bytes); },
      py::arg("batch"));
  m.def("grid", []() { return mega_attention_b3_8::kGrid; });
  // The instance's context-parallel rule: (the history pages from which a request is scored
  // context-parallel on a context with peer mappings, true: the rule applies per request).
  m.def(
      "cp4_rule",
      [](int64_t batch) {
        return py::make_tuple(int64_t(instance_for(batch).cp4_min_pages), true);
      },
      py::arg("batch"));
  // The TP4 workspace size a context serving this extension needs (every multi-request region) and
  // the one-time initialization of those regions on this rank's unicast mapping, before the
  // context's first call.
  m.def("mt_workspace_bytes", []() { return int64_t(layout::kWorkspaceBytes); });
  m.def("mt_mailbox_reset", [](int64_t unicast_ptr, int64_t stream) {
    check(layout::reset(CUdeviceptr(unicast_ptr), reinterpret_cast<CUstream>(stream)),
          "multi-request workspace reset failed");
  });
  py::class_<Plan>(m, "Plan").def(py::init<py::dict, py::dict>()).def("run", &Plan::run);
}
