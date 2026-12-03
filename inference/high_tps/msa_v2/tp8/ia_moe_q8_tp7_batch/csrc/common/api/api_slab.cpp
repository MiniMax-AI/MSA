// Slab of the multi-request TP7 stack: per rank one allocation of `pool` layer slots
// (slot_layout.h), exported as one CUDA IPC handle and opened once by every peer. Layer l of a call
// uses slot l mod pool. slab_slot hands the plans of a layer the addresses of its slot on every
// rank; the plans keep no reference to the slab itself.
//
// The slab is zeroed once at creation on all eight ranks alike and never between calls (the
// protocols of ia_m3_abi.h and moe_packet_input.cuh start from a zeroed slot). The slab serves the
// multi-request kernels alone; the single-request module has its own slab.
#include "api_common.h"
#include "kernel_entry.h"
#include "request_table.h"
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <torch/extension.h>

namespace py = pybind11;

namespace tp7b_slab {
namespace {

namespace sl = m3batch::slot;
constexpr const char *kSlabCapsule = "tp7_batch_slab";

struct Slab {
  int rank = 0, world = 0, device = 0, layers = 0, pool = 0;
  uint8_t *base = nullptr;
  uint8_t *peers[m3batch::kWorld] = {};
  bool closed = false;
  size_t bytes() const { return size_t(pool) * sl::kSlotBytes; }
  uint8_t *slot(int r, int layer) const { return peers[r] + sl::slot_off(layer, pool); }
};

Slab *slab_of(const py::dict &state) {
  TORCH_CHECK(!state["closed"].cast<bool>(), "slab is closed");
  auto *s = static_cast<Slab *>(state["handle"].cast<py::capsule>().get_pointer());
  TORCH_CHECK(s != nullptr && !s->closed, "slab is closed");
  return s;
}

int64_t addr(const void *p) { return int64_t(reinterpret_cast<uintptr_t>(p)); }

// Collective over the default torch.distributed group: allocate and zero this rank's slab,
// exchange the IPC handles, open the seven peers. pool: the number of layer slots (clamped to the
// layer count; at least kPoolMin for three or more layers). A failure on any rank is exchanged
// first and raised on every rank after each rank has released what it mapped, so no rank is left
// waiting in a later collective.
py::dict slab_create(int64_t rank, int64_t world_size, int64_t device_index, int64_t layers,
                     int64_t pool) {
  TORCH_CHECK(world_size == m3batch::kWorld, "the stack runs on the full 8-rank group");
  TORCH_CHECK(rank >= 0 && rank < world_size, "rank out of range");
  TORCH_CHECK(layers >= 1 && layers <= sl::kMaxLayers, "1 .. ", sl::kMaxLayers, " layers per slab");
  const int64_t pool_min = std::min<int64_t>(layers, sl::kPoolMin);
  TORCH_CHECK(pool >= pool_min, "an arena pool of at least ", pool_min,
              " layer slots (a slot is reused only after every kernel of its previous use has "
              "completed)");
  const int device = int(device_index);
  auto s = std::make_unique<Slab>();
  s->rank = int(rank);
  s->world = int(world_size);
  s->device = device;
  s->layers = int(layers);
  s->pool = int(std::min<int64_t>(pool, layers));
  py::module dist = py::module::import("torch.distributed");
  std::string handle(size_t(m3moe_ipc_handle_size()), '\0');
  std::string err;
  if (cudaSetDevice(device) != cudaSuccess) {
    err = "cudaSetDevice failed";
  } else {
    void *base = nullptr;
    if (m3moe_ipc_create(device, s->bytes(), &base, handle.data()))
      err = m3moe_ipc_error();
    s->base = static_cast<uint8_t *>(base);
    if (err.empty()) {
      const cudaError_t e = cudaMemset(s->base, 0, s->bytes());
      if (e == cudaSuccess)
        cudaDeviceSynchronize();
      else
        err = std::string("zeroing the slab failed: ") + cudaGetErrorString(e);
    }
  }
  const auto release_peers = [&]() {
    for (int r = 0; r < m3batch::kWorld; ++r)
      if (r != s->rank && s->peers[r]) {
        m3moe_ipc_close(device, s->peers[r], 0);
        s->peers[r] = nullptr;
      }
  };
  const auto release_own = [&]() {
    if (s->base) {
      m3moe_ipc_close(device, s->base, 1);
      s->base = nullptr;
    }
  };
  py::list gathered(world_size);
  for (int i = 0; i < world_size; ++i)
    gathered[i] = py::none();
  dist.attr("all_gather_object")(gathered, py::make_tuple(py::bytes(handle), py::str(err)));
  for (int r = 0; r < world_size; ++r) {
    py::tuple m = gathered[r].cast<py::tuple>();
    const std::string e = m[1].cast<std::string>();
    if (!e.empty()) {
      release_own(); // no peer is mapped yet
      throw std::runtime_error("slab allocation failed on rank " + std::to_string(r) + ": " + e);
    }
  }
  std::string import_error;
  for (int r = 0; r < world_size; ++r) {
    if (r == rank) {
      s->peers[r] = s->base;
      continue;
    }
    py::tuple m = gathered[r].cast<py::tuple>();
    const std::string h = m[0].cast<std::string>();
    void *p = nullptr;
    if (m3moe_ipc_open(device, h.data(), &p)) {
      import_error = std::string("peer ") + std::to_string(r) + ": " + m3moe_ipc_error();
      break;
    }
    s->peers[r] = static_cast<uint8_t *>(p);
  }
  py::list errs(world_size);
  for (int i = 0; i < world_size; ++i)
    errs[i] = py::none();
  dist.attr("all_gather_object")(errs, import_error.empty() ? py::object(py::none())
                                                            : py::object(py::str(import_error)));
  for (int r = 0; r < world_size; ++r)
    if (!errs[r].is_none()) {
      dist.attr("barrier")(); // every rank has passed its imports
      release_peers();
      dist.attr("barrier")(); // every rank has unmapped its peers' slabs before any slab is freed
      release_own();
      throw std::runtime_error("slab import failed on rank " + std::to_string(r) + ": " +
                               errs[r].cast<std::string>());
    }
  dist.attr("barrier")();
  py::dict state;
  state["closed"] = false;
  state["rank"] = rank;
  state["device"] = device_index;
  state["layers"] = layers;
  state["pool"] = int64_t(s->pool);
  state["bytes"] = int64_t(s->bytes());
  state["base"] = addr(s->base);
  state["handle"] = py::capsule(s.release(), kSlabCapsule);
  return state;
}

// The slot of layer `layer` (its index in the call): the parts of the slot on every rank as this
// process maps them (slot_layout.h).
py::dict slab_slot(const py::dict &state, int64_t layer) {
  Slab *s = slab_of(state);
  TORCH_CHECK(layer >= 0 && layer < s->layers, "layer index outside the slab");
  py::list ia_main, ia_tail, moe, control;
  for (int r = 0; r < m3batch::kWorld; ++r) {
    uint8_t *base = s->slot(r, int(layer));
    ia_main.append(addr(base + sl::kIaMain));
    ia_tail.append(addr(base + sl::kIaTail));
    moe.append(addr(base + sl::kMoe));
    control.append(addr(base + sl::kControl));
  }
  py::dict d;
  d["slot"] = int64_t(sl::slot_of(int(layer), s->pool));
  d["rank"] = int64_t(s->rank);
  d["ia_main"] = ia_main;
  d["ia_tail"] = ia_tail;
  d["moe"] = moe;
  d["control"] = control;
  d["panel"] = addr(s->slot(s->rank, int(layer)) + sl::kPanel);
  return d;
}

// Collective: unmap the peers' slabs and free this rank's (every rank waits for its kernels first).
void slab_close(const py::dict &state) {
  if (state["closed"].cast<bool>())
    return;
  state["closed"] = true;
  auto *s = static_cast<Slab *>(state["handle"].cast<py::capsule>().get_pointer());
  if (s && !s->closed) {
    s->closed = true;
    cudaSetDevice(s->device);
    cudaDeviceSynchronize();
    py::module dist = py::module::import("torch.distributed");
    dist.attr("barrier")();
    for (int r = 0; r < s->world; ++r)
      if (r != s->rank && s->peers[r]) {
        m3moe_ipc_close(s->device, s->peers[r], 0);
        s->peers[r] = nullptr;
      }
    dist.attr("barrier")();
    if (s->base) {
      m3moe_ipc_close(s->device, s->base, 1);
      s->base = nullptr;
    }
  }
}

} // namespace
} // namespace tp7b_slab

void tp7b_register_slab(py::module_ &m) {
  using namespace tp7b_slab;
  m.def("slab_create", &slab_create, py::arg("rank"), py::arg("world_size"),
        py::arg("device_index"), py::arg("layers"), py::arg("pool"));
  m.def("slab_slot", &slab_slot, py::arg("slab"), py::arg("layer"));
  m.def("slab_close", &slab_close);
  m.attr("ARENA_POOL") = py::int_(sl::kPoolDefault);
  m.attr("MAX_LAYERS") = py::int_(sl::kMaxLayers);
  m.attr("POOL_MIN") = py::int_(sl::kPoolMin);
}
