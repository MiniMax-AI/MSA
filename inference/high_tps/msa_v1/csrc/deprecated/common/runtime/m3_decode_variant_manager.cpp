#include "deprecated/common/runtime/m3_decode_variant_manager.hpp"

#include <torch/torch.h>

namespace mega_atten::m3_decode {

namespace {

int indexer_variant_index(int indexer_topk_items_per_thread, bool wave_balanced_indexer_pages) {
  int tier_index = 0;
  switch (indexer_topk_items_per_thread) {
  case 0:
    break;
  case 8:
    tier_index = 1;
    break;
  case 16:
    tier_index = 2;
    break;
  case 32:
    tier_index = 3;
    break;
  default:
    TORCH_CHECK(false,
                "unsupported Indexer TopK items-per-thread tier: ", indexer_topk_items_per_thread);
  }
  TORCH_CHECK(!wave_balanced_indexer_pages || indexer_topk_items_per_thread >= 16,
              "wave-balanced Indexer pages require an exact16 or exact32 Indexer "
              "specialization");
  return (wave_balanced_indexer_pages ? 4 : 0) + tier_index;
}

} // namespace

M3DecodeVariantManager &M3DecodeVariantManager::instance() {
  static auto *manager = new M3DecodeVariantManager();
  return *manager;
}

tvm::ffi::Function M3DecodeVariantManager::get_m3_decode_variant(bool gamma_prepacked,
                                                                 int indexer_topk_items_per_thread,
                                                                 bool wave_balanced_indexer_pages,
                                                                 bool mask_padded_moe_routes,
                                                                 bool wait_deadline) {
  int const index =
      (wait_deadline ? 32 : 0) + (mask_padded_moe_routes ? 16 : 0) + (gamma_prepacked ? 8 : 0) +
      indexer_variant_index(indexer_topk_items_per_thread, wave_balanced_indexer_pages);

  std::lock_guard<std::mutex> lock(mutex_);
  if (!variants_[index].has_value()) {
    auto jit_fn =
        tvm::ffi::Function::GetGlobalRequired("msa_v1_m3_decode.jit_get_m3_decode_variant");
    variants_[index] = jit_fn(gamma_prepacked, indexer_topk_items_per_thread,
                              wave_balanced_indexer_pages, mask_padded_moe_routes, wait_deadline)
                           .cast<tvm::ffi::Function>();
  }
  return variants_[index].value();
}

tvm::ffi::Function M3DecodeVariantManager::get_m3_decode_mega_atten_variant(bool wait_deadline,
                                                                            bool enable_placement) {
  int const index = (wait_deadline ? 1 : 0) + (enable_placement ? 2 : 0);
  std::lock_guard<std::mutex> lock(mutex_);
  if (!mega_atten_variants_[index].has_value()) {
    auto jit_fn = tvm::ffi::Function::GetGlobalRequired(
        "msa_v1_m3_decode.jit_get_m3_decode_mega_atten_variant");
    mega_atten_variants_[index] =
        jit_fn(wait_deadline, enable_placement).cast<tvm::ffi::Function>();
  }
  return mega_atten_variants_[index].value();
}

} // namespace mega_atten::m3_decode
