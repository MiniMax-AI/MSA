// Test entries of the slab: a byte view at an address of this process (a rank's slab as this
// process maps it, the own one or a peer's through its IPC mapping; an arena or page of a slot from
// slab_slot), for the zero-start, addressing and poisoning checks. A view does not own the memory:
// a test drops it before slab_close. Also the layout constants the tests read the kernels'
// records and argument blocks with (ABI headers). Registered by tp7b_register_slab_test; not part
// of the stack's module.
#include "api_common.h"
#include "ia_m3_abi.h"
#include "ia_unit_layout.h"
#include "indexer_batch_launch.h"
#include "slot_layout.h"
#include <cstddef>
#include <cstdint>
#include <torch/extension.h>

namespace py = pybind11;

namespace tp7b_slab_test {
namespace {

torch::Tensor address_view(int64_t address, int64_t bytes, int64_t device) {
  TORCH_CHECK(address != 0 && bytes > 0, "address and size must be positive");
  return torch::from_blob(
      reinterpret_cast<void *>(address), {bytes},
      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, int(device)));
}

} // namespace
} // namespace tp7b_slab_test

void tp7b_register_slab_test(py::module_ &m) {
  using namespace tp7b_slab_test;
  namespace sl = m3batch::slot;
  namespace ug = m3ia::unit_geom;
  m.def("address_view", &address_view, py::arg("address"), py::arg("bytes"), py::arg("device"));
  m.attr("GRID") = py::int_(m3batch::kGrid);
  m.attr("SLOT_BYTES") = py::int_(int64_t(sl::kSlotBytes));
  m.attr("IA_ARENA_BYTES") = py::int_(int64_t(sl::kIaArenaBytes));
  // Selection records of a token in the main IA arena of an attention rank.
  m.attr("SEL_REC_OFFSET") = py::int_(int64_t(m3ia::arena::kSelRec));
  m.attr("SEL_REC_PER_TOKEN") = py::int_(m3batch::kSelRecPerTok);
  m.attr("INDEXER_LAUNCH_BYTES") = py::int_(int64_t(sizeof(m3idxb::IndexerBatchLaunch)));
  m.attr("IA_UNIT_TABLE_BYTES") = py::make_tuple(
      int64_t(ug::kQkMainTableBytes), int64_t(ug::kQkTailTableBytes), int64_t(ug::kWoTableBytes));
  py::dict layout;
  layout["size"] = int64_t(sizeof(m3ia::MegaArgs));
  layout["k_tmap_valid"] = int64_t(offsetof(m3ia::MegaArgs, k_tmap_valid));
  layout["k_pool_rows"] = int64_t(offsetof(m3ia::MegaArgs, k_pool_rows));
  layout["k_tmap"] = int64_t(offsetof(m3ia::MegaArgs, k_tmap));
  layout["k_tmap_encoded"] = int64_t(m3ia::kKTmapEncoded);
  layout["trace"] = int64_t(offsetof(m3ia::MegaArgs, trace));
  m.attr("MEGA_ARGS_LAYOUT") = layout;
}
