// Cross-rank MoE arenas on one node: a cudaMalloc'ed, zeroed arena per rank, exported as a CUDA IPC
// memory handle and opened by the seven peers (the eight GPUs of a node see each other over NVLink;
// no fabric handles are involved).
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <string>

namespace {
thread_local std::string g_error;

bool runtime(cudaError_t e, const char *what) {
  if (e == cudaSuccess)
    return false;
  g_error = std::string(what) + ": " + cudaGetErrorString(e);
  (void)cudaGetLastError();
  return true;
}
} // namespace

extern "C" {
const char *m3moe_ipc_error() { return g_error.c_str(); }
int m3moe_ipc_handle_size() { return int(sizeof(cudaIpcMemHandle_t)); }

// Allocates and zeroes `bytes` on `device`; *base receives the address, handle_out (of
// m3moe_ipc_handle_size() bytes) the IPC handle of the allocation.
int m3moe_ipc_create(int device, size_t bytes, void **base, void *handle_out) {
  *base = nullptr;
  if (runtime(cudaSetDevice(device), "cudaSetDevice"))
    return -1;
  void *p = nullptr;
  if (runtime(cudaMalloc(&p, bytes), "cudaMalloc(arena)"))
    return -1;
  if (runtime(cudaMemset(p, 0, bytes), "cudaMemset(arena)") ||
      runtime(cudaDeviceSynchronize(), "cudaDeviceSynchronize(arena)")) {
    cudaFree(p);
    return -1;
  }
  cudaIpcMemHandle_t h;
  if (runtime(cudaIpcGetMemHandle(&h, p), "cudaIpcGetMemHandle")) {
    cudaFree(p);
    return -1;
  }
  std::memcpy(handle_out, &h, sizeof(h));
  *base = p;
  return 0;
}
// Maps a peer's arena (its handle from m3moe_ipc_create) into this process; *base receives the
// peer-accessible address.
int m3moe_ipc_open(int device, const void *handle, void **base) {
  *base = nullptr;
  if (runtime(cudaSetDevice(device), "cudaSetDevice"))
    return -1;
  cudaIpcMemHandle_t h;
  std::memcpy(&h, handle, sizeof(h));
  void *p = nullptr;
  if (runtime(cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess), "cudaIpcOpenMemHandle"))
    return -1;
  *base = p;
  return 0;
}
// Unmaps a peer mapping (owned == 0) or frees this rank's own arena (owned != 0).
int m3moe_ipc_close(int device, void *base, int owned) {
  if (base == nullptr)
    return 0;
  if (runtime(cudaSetDevice(device), "cudaSetDevice"))
    return -1;
  if (owned)
    return runtime(cudaFree(base), "cudaFree(arena)") ? -1 : 0;
  return runtime(cudaIpcCloseMemHandle(base), "cudaIpcCloseMemHandle") ? -1 : 0;
}
}
