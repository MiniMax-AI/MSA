// CUDA IPC allocations for the per-rank arena (one node, NVLink peers, no IMEX fabric): cudaMalloc
// + cudaIpcGetMemHandle on the owner, cudaIpcOpenMemHandle on every peer. Same C interface as
// m3_fabric.cu, so the extension binding is unchanged: a build links one of the two transports.
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <string>

namespace {
struct Mapping {
  void *address{nullptr};
  size_t size{0};
  bool owner{false}; // cudaMalloc'ed here (else opened from a peer's handle)
};
thread_local std::string g_error;

bool runtime(cudaError_t e, const char *what) {
  if (e == cudaSuccess)
    return false;
  g_error = std::string(what) + ": " + cudaGetErrorString(e);
  (void)cudaGetLastError();
  return true;
}
void cleanup(Mapping *m) {
  if (!m)
    return;
  if (m->address) {
    if (m->owner)
      cudaFree(m->address);
    else
      cudaIpcCloseMemHandle(m->address);
  }
  delete m;
}
} // namespace

extern "C" {
const char *m3_fabric_error() { return g_error.c_str(); }
int m3_fabric_handle_size() { return int(sizeof(cudaIpcMemHandle_t)); }

// Allocate `bytes` of device memory on `device`, zero it, export its IPC handle into `handle_out`
// (m3_fabric_handle_size() bytes) and return the mapping + its size.
int m3_fabric_create(int device, size_t bytes, void **out, void *handle_out, size_t *mapped_size) {
  *out = nullptr;
  int prev = -1;
  if (runtime(cudaGetDevice(&prev), "cudaGetDevice"))
    return -1;
  if (prev != device && runtime(cudaSetDevice(device), "cudaSetDevice"))
    return -1;
  auto *m = new Mapping;
  m->size = bytes;
  m->owner = true;
  if (runtime(cudaMalloc(&m->address, m->size), "cudaMalloc(arena)")) {
    cleanup(m);
    return -1;
  }
  cudaIpcMemHandle_t handle{};
  if (runtime(cudaIpcGetMemHandle(&handle, m->address), "cudaIpcGetMemHandle")) {
    cleanup(m);
    return -1;
  }
  std::memcpy(handle_out, &handle, sizeof(handle));
  if (runtime(cudaMemset(m->address, 0, m->size), "cudaMemset(arena)")) {
    cleanup(m);
    return -1;
  }
  if (runtime(cudaDeviceSynchronize(), "cudaDeviceSynchronize(arena)")) {
    cleanup(m);
    return -1;
  }
  if (prev != device)
    cudaSetDevice(prev);
  *out = m;
  *mapped_size = m->size;
  return 0;
}
int m3_fabric_import(int device, const void *handle, size_t size, void **out) {
  *out = nullptr;
  int prev = -1;
  if (runtime(cudaGetDevice(&prev), "cudaGetDevice"))
    return -1;
  if (prev != device && runtime(cudaSetDevice(device), "cudaSetDevice"))
    return -1;
  auto *m = new Mapping;
  m->size = size;
  cudaIpcMemHandle_t h{};
  std::memcpy(&h, handle, sizeof(h));
  if (runtime(cudaIpcOpenMemHandle(&m->address, h, cudaIpcMemLazyEnablePeerAccess),
              "cudaIpcOpenMemHandle")) {
    m->address = nullptr;
    cleanup(m);
    return -1;
  }
  if (prev != device)
    cudaSetDevice(prev);
  *out = m;
  return 0;
}
void *m3_fabric_address(void *mapping) {
  return mapping ? static_cast<Mapping *>(mapping)->address : nullptr;
}
int m3_fabric_close(void *mapping) {
  cleanup(static_cast<Mapping *>(mapping));
  return 0;
}
}
