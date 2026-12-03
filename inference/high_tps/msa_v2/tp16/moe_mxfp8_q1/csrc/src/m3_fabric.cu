// CUDA VMM fabric-handle allocations for the per-rank arena (NVL72 / IMEX): create+export on the
// owner, import+map on every peer. Imported peers serve direct GPU peer
// stores/loads.
#include <cstdint>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <string>

namespace {
struct Mapping {
  CUmemGenericAllocationHandle handle{};
  CUdeviceptr address{};
  size_t size{};
  bool created{false};
  bool mapped{false};
};
thread_local std::string g_error;

bool driver(CUresult r, const char *what) {
  if (r == CUDA_SUCCESS)
    return false;
  const char *s = nullptr;
  cuGetErrorString(r, &s);
  g_error = std::string(what) + ": " + (s ? s : "CUresult") + " (" + std::to_string(int(r)) + ")";
  return true;
}
bool runtime(cudaError_t e, const char *what) {
  if (e == cudaSuccess)
    return false;
  g_error = std::string(what) + ": " + cudaGetErrorString(e);
  (void)cudaGetLastError();
  return true;
}
bool map_region(Mapping *m, int device) {
  if (driver(cuMemAddressReserve(&m->address, m->size, 0, 0, 0), "cuMemAddressReserve"))
    return true;
  if (driver(cuMemMap(m->address, m->size, 0, m->handle, 0), "cuMemMap"))
    return true;
  m->mapped = true;
  CUmemAccessDesc access{};
  access.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  return driver(cuMemSetAccess(m->address, m->size, &access, 1), "cuMemSetAccess");
}
void cleanup(Mapping *m) {
  if (!m)
    return;
  if (m->mapped) {
    cuMemUnmap(m->address, m->size);
  }
  if (m->address) {
    cuMemAddressFree(m->address, m->size);
  }
  if (m->handle) {
    cuMemRelease(m->handle);
  }
  delete m;
}
} // namespace

extern "C" {
const char *m3_fabric_error() { return g_error.c_str(); }
int m3_fabric_handle_size() { return int(sizeof(CUmemFabricHandle)); }

// Create `bytes` (rounded to granularity) of device memory on `device`, map it locally, export a
// fabric handle into `handle_out` (m3_fabric_handle_size() bytes), zero it, and return the mapping
// + mapped size.
int m3_fabric_create(int device, size_t bytes, void **out, void *handle_out, size_t *mapped_size) {
  *out = nullptr;
  auto *m = new Mapping;
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
  size_t gran = 0;
  if (driver(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
             "cuMemGetAllocationGranularity")) {
    cleanup(m);
    return -1;
  }
  m->size = (bytes + gran - 1) / gran * gran;
  if (driver(cuMemCreate(&m->handle, m->size, &prop, 0), "cuMemCreate")) {
    cleanup(m);
    return -1;
  }
  m->created = true;
  if (map_region(m, device)) {
    cleanup(m);
    return -1;
  }
  if (driver(cuMemExportToShareableHandle(handle_out, m->handle, CU_MEM_HANDLE_TYPE_FABRIC, 0),
             "cuMemExportToShareableHandle")) {
    cleanup(m);
    return -1;
  }
  if (runtime(cudaMemset(reinterpret_cast<void *>(m->address), 0, m->size), "cudaMemset(arena)")) {
    cleanup(m);
    return -1;
  }
  if (runtime(cudaDeviceSynchronize(), "cudaDeviceSynchronize(arena)")) {
    cleanup(m);
    return -1;
  }
  *out = m;
  *mapped_size = m->size;
  return 0;
}
int m3_fabric_import(int device, const void *handle, size_t size, void **out) {
  *out = nullptr;
  auto *m = new Mapping;
  m->size = size;
  if (driver(cuMemImportFromShareableHandle(&m->handle, const_cast<void *>(handle),
                                            CU_MEM_HANDLE_TYPE_FABRIC),
             "cuMemImportFromShareableHandle")) {
    cleanup(m);
    return -1;
  }
  if (map_region(m, device)) {
    cleanup(m);
    return -1;
  }
  *out = m;
  return 0;
}
void *m3_fabric_address(void *mapping) {
  return mapping ? reinterpret_cast<void *>(static_cast<Mapping *>(mapping)->address) : nullptr;
}
int m3_fabric_close(void *mapping) {
  cleanup(static_cast<Mapping *>(mapping));
  return 0;
}
}
