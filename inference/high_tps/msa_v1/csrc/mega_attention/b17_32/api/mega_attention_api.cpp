/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Host bindings of the tensor-core mega kernel (17 to 32 requests per call):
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

// One kernel instance per request count kMinBatch .. kMaxBatch (src/mega_attention_b<N>.cu).
namespace mega_attention_b17_32::batch17 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch17
namespace mega_attention_b17_32::batch18 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch18
namespace mega_attention_b17_32::batch19 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch19
namespace mega_attention_b17_32::batch20 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch20
namespace mega_attention_b17_32::batch21 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch21
namespace mega_attention_b17_32::batch22 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch22
namespace mega_attention_b17_32::batch23 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch23
namespace mega_attention_b17_32::batch24 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch24
namespace mega_attention_b17_32::batch25 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch25
namespace mega_attention_b17_32::batch26 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch26
namespace mega_attention_b17_32::batch27 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch27
namespace mega_attention_b17_32::batch28 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch28
namespace mega_attention_b17_32::batch29 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch29
namespace mega_attention_b17_32::batch30 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch30
namespace mega_attention_b17_32::batch31 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch31
namespace mega_attention_b17_32::batch32 {
const KernelInstance &instance();
} // namespace mega_attention_b17_32::batch32

namespace {

using mega_attention_b17_32::KernelInstance;
using mega_attention_b17_32::Params;

const KernelInstance *const kInstances[] = {
    &mega_attention_b17_32::batch17::instance(), &mega_attention_b17_32::batch18::instance(),
    &mega_attention_b17_32::batch19::instance(), &mega_attention_b17_32::batch20::instance(),
    &mega_attention_b17_32::batch21::instance(), &mega_attention_b17_32::batch22::instance(),
    &mega_attention_b17_32::batch23::instance(), &mega_attention_b17_32::batch24::instance(),
    &mega_attention_b17_32::batch25::instance(), &mega_attention_b17_32::batch26::instance(),
    &mega_attention_b17_32::batch27::instance(), &mega_attention_b17_32::batch28::instance(),
    &mega_attention_b17_32::batch29::instance(), &mega_attention_b17_32::batch30::instance(),
    &mega_attention_b17_32::batch31::instance(), &mega_attention_b17_32::batch32::instance(),
};
static_assert(sizeof(kInstances) / sizeof(kInstances[0]) ==
                  mega_attention_b17_32::kMaxBatch - mega_attention_b17_32::kMinBatch + 1,
              "one kernel instance per request count");

// The multi-request regions of the TP4 workspace (tp4_multi_request_layout.hpp): this extension's
// 256-token mailbox.
namespace layout = mega_atten::m3_decode::tp4_multi_request;
constexpr layout::Mailbox kMailbox = layout::kMailbox256;
static_assert(kMailbox.tokens == mega_attention_b17_32::mailbox::kMtTokens &&
                  kMailbox.payload_bytes == mega_attention_b17_32::mailbox::kMtPayloadBytes &&
                  layout::kMailboxEpochBytes == mega_attention_b17_32::mailbox::kMtEpochBytes,
              "the kernel's mailbox constants match the shared layout");
static_assert(mega_attention_b17_32::kGrid * 4 <= layout::kMailboxEpochBytes,
              "one generation word per CTA");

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

// Row-major [rows][k] bytes viewed as [k / 128 blocks][rows][128 B]: one box of `blocks` K128
// blocks x 128 rows lands as [block][128 rows][128 B] with 128B swizzle: K-major tcgen05 A operands
// (Wo: two blocks per ring slot; the projection: one block per scratch buffer).
CUtensorMap weight_map(const char *name, const at::Tensor &w, int64_t rows, int64_t k,
                       uint32_t blocks) {
  check(w.dim() == 2 && w.size(0) == rows && w.size(1) == k && w.is_contiguous(),
        std::string(name) + " must be a contiguous [rows, K] tensor");
  const uint64_t dims[3] = {128u, uint64_t(rows), uint64_t(k / 128)};
  const uint64_t strides[2] = {uint64_t(k), 128u};
  const uint32_t box[3] = {128u, uint32_t(mega_attention_b17_32::kTileM), blocks};
  return encode(name, w.data_ptr(), 3, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
}

// One packed E2M1 page [128 rows][64 B] viewed as [64][128 B], pages stride(0) bytes apart.
CUtensorMap page_map(const char *name, const at::Tensor &cache) {
  const int64_t pages = cache.size(0), stride = cache.stride(0);
  check(stride % 16 == 0 && stride >= mega_attention_b17_32::kPageDataBytes,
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
    p_.tm_proj = weight_map("projection", proj, mega_attention_b17_32::kProjRows,
                            mega_attention_b17_32::kHidden, 1u);
    p_.tm_wo =
        weight_map("output_projection", wo, mega_attention_b17_32::kHidden,
                   mega_attention_b17_32::kAttnK, uint32_t(mega_attention_b17_32::kBlocksPerSlot));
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
      check(kv_indices.size(1) <= mega_attention_b17_32::kMaxPages && kv_indices.stride(1) == 1 &&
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
      // The COMBINE output read back by OPROJ: [tokens][2048] B as K-major SW128 boxes of one token
      // half (64 rows, rows past the tokens zero-filled) x 8 K128 blocks.
      const uint32_t tokens = uint32_t(mega_attention_b17_32::kRows * kernel_->batch);
      const uint64_t dims[3] = {128u, tokens, uint64_t(mega_attention_b17_32::kAttnBlocks)};
      const uint64_t strides[2] = {uint64_t(mega_attention_b17_32::kAttnK), 128u};
      const uint32_t box[3] = {128u, uint32_t(mega_attention_b17_32::kOHalfTokens),
                               uint32_t(mega_attention_b17_32::kOBoxBlocks)};
      p_.tm_o = encode("output", p_.o_out, 3, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p_.o_sf_out = bytes(get("output_scale"));
    p_.attention_residual = reinterpret_cast<__nv_bfloat16 *>(get("attention_residual").data_ptr());
    p_.post_attention_norm =
        reinterpret_cast<__nv_bfloat16 *>(get("post_attention_norm").data_ptr());
    p_.arena = bytes(get("arena"));
    {
      // The NORM CTAs' MXFP8 activation [tokens][6144] B in the arena, read by PROJ as K-major
      // SW128 boxes of every token x one K128 block (at most 256 rows: the TMA box limit).
      static_assert(mega_attention_b17_32::kMaxBatch * mega_attention_b17_32::kRows <=
                        mega_attention_b17_32::mailbox::kMtTokens,
                    "the activation box (at most 256 rows) holds every token of a call");
      const uint32_t tokens = uint32_t(mega_attention_b17_32::kRows * kernel_->batch);
      const uint64_t dims[3] = {128u, tokens, uint64_t(mega_attention_b17_32::kHiddenBlocks)};
      const uint64_t strides[2] = {uint64_t(mega_attention_b17_32::kHidden), 128u};
      const uint32_t box[3] = {128u, tokens, 1u};
      p_.tm_xq = encode("activation", p_.arena + kernel_->xq_offset, 3, dims, strides, box,
                        CU_TENSOR_MAP_SWIZZLE_128B);
    }
    p_.tp_unicast = reinterpret_cast<uint8_t *>(i("tp_unicast_ptr"));
    p_.tp_multicast = reinterpret_cast<uint8_t *>(i("tp_multicast_ptr"));
    // The multi-token mailbox, through which this kernel publishes and consumes, follows the
    // one-request mailbox of tp4_mailbox_layout.hpp in the workspace (tp4_multi_request_layout.hpp)
    // and keeps its generation count.
    namespace mailbox = mega_atten::m3_decode::tp4_mailbox;
    static_assert(mailbox::kGenerationCount == mega_attention_b17_32::mailbox::kGenerations);
    {
      check(uint64_t(i("tp_workspace_bytes")) >= kMailbox.end(),
            "the TP4 workspace lacks the multi-token mailbox (create the context with max_tokens "
            ">= 8 per request)");
      p_.tp_mt_epoch_offset = kMailbox.epoch_offset;
      p_.tp_mt_payload_offset = kMailbox.payload_offset;
    }
    p_.tp_rank = int(i("tp_rank"));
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
                             std::to_string(mega_attention_b17_32::kGrid) +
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
  m.def("grid", []() { return mega_attention_b17_32::kGrid; });
  // The instances' context-parallel rule: none (0 history pages; the long build of this tree,
  // csrc/mega_attention/ b17_32_long, compiles the mode into every instance). true: a per-request
  // rule.
  m.def(
      "cp4_rule",
      [](int64_t batch) {
        instance_for(batch);
        return py::make_tuple(int64_t(0), true);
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
