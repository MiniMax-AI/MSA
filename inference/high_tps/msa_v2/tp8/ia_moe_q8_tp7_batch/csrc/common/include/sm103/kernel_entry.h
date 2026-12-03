#pragma once
// The C entry points between the host API (common/api) and the translation units that define
// them: the layer kernels' instances (one definition per kernel root or segment copy, in the
// extension that holds the instances), the plan-time packers and the CUDA IPC helpers. The binding
// units include this header, and so does every defining unit except two: common/src/moe_ipc.cu
// (the IPC helpers), byte-identical with the copies of tp8/ia_moe_q8_{tp7,dcp8,tp8}, and
// common/src/moe_pack.cu (the MoE packers), token-identical with tp8/ia_moe_q8_tp7's outside its
// router packer. A signature that differs from its declaration does not compile, except in those
// two units. Every extension of the module defines the kernel entries with the same unmangled
// names; Python loads each extension with RTLD_LOCAL, so the names of one extension never resolve
// to another's.
//
// Return codes: the init functions 0 = ready, -2 = the device, a kernel attribute or the occupancy
// query failed, -4 = the persistent grid cannot be co-resident on the device; the launch and pack
// functions a cudaError_t value (0 = success) or a negative code for an invalid geometry.
#include <cstddef>
#include <cuda_runtime.h>

#include "ia_m3_abi.h"
#include "indexer_batch_launch.h"
#include "moe_m3_abi.h"

extern "C" {

// ---- kernel instances (csrc/<kernel>/src or a segment's copy; common/src/segment_info.cu) ----
// The request-count range of the extension's instances: (segment, b_min, b_max), segment -1 for
// the whole-range instances.
void tp7b_segment_range(int *segment, int *b_min, int *b_max);
int tp7b_attn_init(int device);
int tp7b_attn_launch(const m3ia::MegaArgs *ix, const m3ia::MegaArgs *ir, int flags,
                     cudaStream_t stream);
int tp7b_idx_init(int device);
int tp7b_idx_launch(const m3idxb::IndexerBatchLaunch *launch, cudaStream_t stream);
int tp7b_moe_init(int device);
// chain_out != 0: the layer has a successor on the stream.
int tp7b_moe_launch(const m3moe::MoeArgsMx *moe, int chain_out, cudaStream_t stream);
// The same launch with the programmatic dependence on the predecessor optional (pdl = 0: none);
// the MoE-only test harness launches without a predecessor.
int tp7b_moe_launch_ex(const m3moe::MoeArgsMx *moe, int chain_out, int pdl, cudaStream_t stream);

// ---- plan-time packers (host-launched on the given stream, outside graph capture) ----
// The index kernel's PROJ unit pages (csrc/idx/src/indexer_batch_pack.cu).
size_t tp7b_idx_pages_bytes();
int tp7b_idx_pack(const void *wq, const void *wq_scales, const void *wk, const void *wk_scales,
                  void *pages, cudaStream_t stream);
// The attention unit tables (common/src/ia_pack.cu).
int m3ia_tp7m_pack_unit_pages(const void *payload, size_t ld, const void *scales, size_t ld_sf,
                              int rows, int K, void *table, int tile_pages, int page0,
                              cudaStream_t stream);
size_t m3ia_tp7m_unit_table_bytes(int tiles, int tile_pages);
// The MoE weight pages (common/src/moe_pack.cu).
size_t m3moe_router_pages_bytes();
size_t m3moe_gu_pages4_bytes();
size_t m3moe_down_pages4_bytes();
size_t m3moe_shared_gu_bytes();
size_t m3moe_shared_down_bytes();
int m3moe_pack_router(const void *router_bf16, void *router_pages, cudaStream_t stream);
int m3moe_pack_gu4(const void *payload, const void *scales, void *gu_pages, cudaStream_t stream);
int m3moe_pack_down4(const void *payload, const void *scales, int rank, void *down_pages,
                     cudaStream_t stream);
int m3moe_pack_shared(const void *gu, const void *gu_scales, const void *down,
                      const void *down_scales, void *sh_gu, void *sh_down, cudaStream_t stream);
int m3moe_pack_gu(const void *payload, const void *scales, int n, int slot0, int shared,
                  void *gu_pages, cudaStream_t stream);
int m3moe_pack_down(const void *payload, const void *scales, int n, int slot0, int shared,
                    void *down_pages, cudaStream_t stream);

// ---- CUDA IPC of the slab (common/src/moe_ipc.cu); 0 = success, m3moe_ipc_error() the reason ----
const char *m3moe_ipc_error();
int m3moe_ipc_handle_size();
int m3moe_ipc_create(int device, size_t bytes, void **base, void *handle_out);
int m3moe_ipc_open(int device, const void *handle, void **base);
int m3moe_ipc_close(int device, void *base, int owned);

} // extern "C"
