// Locality domains of a B300-class device: SM membership and driver-localized weight placement.
//
// A device of two locality domains splits its SMs and its memory between them. The mega MoE
// locality-domain kernel (b17_64_ld) schedules each CTA's work by its SM's domain
// (sm_domain_table) and reads routed weights placed by expert on the two domains (place_split):
// one virtual address range per tensor, its first part backed by domain 0 memory and the rest by
// domain 1 memory, so the kernel's tensor maps are unchanged. Requires a driver with the
// locality-domain API (CUDA 13.4 or newer user-mode driver).
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstring>
#include <vector>

namespace mega_moe_locality {
namespace {

void check(CUresult status, char const *operation) {
  if (status != CUDA_SUCCESS) {
    char const *message = nullptr;
    cuGetErrorString(status, &message);
    TORCH_CHECK(false, operation, ": ", message ? message : "unknown driver error");
  }
}

CUmemAllocationProp domain_property(int device, int domain) {
  CUmemAllocationProp property{};
  property.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  property.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
  property.location.localized.deviceId = static_cast<unsigned char>(device);
  property.location.localized.localityDomainId = static_cast<unsigned char>(domain);
  return property;
}

// Records the SM of every CTA; each CTA stays resident long enough for the grid to cover every SM
// of the launching context.
__global__ void sm_of_cta(unsigned *sm, long long cycles) {
  unsigned id;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
  long long const start = clock64();
  while (clock64() - start < cycles) {
  }
  if (threadIdx.x == 0)
    sm[blockIdx.x] = id;
}

} // namespace

// Number of locality domains of `device` (0 when the driver does not report them).
int64_t domain_count(int64_t device) {
  CUdevice handle;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&handle, static_cast<int>(device)) != CUDA_SUCCESS)
    return 0;
  int count = 0;
  if (cuDeviceGetAttribute(&count, CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT, handle) !=
      CUDA_SUCCESS)
    return 0;
  return count;
}

// Locality domain of the byte at `offset` of `tensor` (-1 when the memory reports none).
int64_t pointer_domain(torch::Tensor tensor, int64_t offset) {
  int ordinal = -1;
  auto const address =
      reinterpret_cast<CUdeviceptr>(static_cast<char *>(tensor.data_ptr()) + offset);
  if (cuPointerGetAttribute(&ordinal, CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL, address) !=
      CUDA_SUCCESS)
    return -1;
  return ordinal;
}

// A copy of the contiguous CUDA tensor `source` in one virtual address range: bytes [0, split) on
// locality domain 0 and the rest on domain 1 (the split rounded to the allocation granularity).
torch::Tensor place_split(torch::Tensor source, int64_t split_bytes) {
  TORCH_CHECK(source.is_cuda() && source.is_contiguous(), "a contiguous CUDA tensor is required");
  int const device = source.get_device();
  CUmemAllocationProp const property = domain_property(device, 0);
  size_t granularity = 0;
  check(
      cuMemGetAllocationGranularity(&granularity, &property, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
      "query the allocation granularity");
  size_t const bytes = source.nbytes();
  size_t const total = (bytes + granularity - 1) / granularity * granularity;
  size_t split = (static_cast<size_t>(split_bytes) + granularity / 2) / granularity * granularity;
  if (split > total)
    split = total;
  CUdeviceptr base;
  check(cuMemAddressReserve(&base, total, granularity, 0, 0), "reserve a virtual address range");
  size_t const part[2] = {split, total - split};
  for (int domain = 0; domain < 2; ++domain) {
    if (part[domain] == 0)
      continue;
    CUmemAllocationProp const local = domain_property(device, domain);
    CUmemGenericAllocationHandle handle;
    check(cuMemCreate(&handle, part[domain], &local, 0), "allocate locality-domain memory");
    check(cuMemMap(base + (domain ? split : 0), part[domain], 0, handle, 0),
          "map locality-domain memory");
    check(cuMemRelease(handle), "release the allocation handle");
  }
  CUmemAccessDesc access{};
  access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access.location.id = device;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  check(cuMemSetAccess(base, total, &access, 1), "enable access to the placed memory");
  auto release = [base, total](void *) {
    cuMemUnmap(base, total);
    cuMemAddressFree(base, total);
  };
  torch::Tensor placed = torch::from_blob(reinterpret_cast<void *>(base), source.sizes(),
                                          source.strides(), release, source.options());
  placed.copy_(source);
  return placed;
}

// int8[256] CUDA tensor on `device`: the locality domain of each SM id (-1 for an SM of no domain).
// Each domain's SMs are found by filling a green context restricted to that domain.
torch::Tensor sm_domain_table(int64_t device) {
  TORCH_CHECK(cudaSetDevice(static_cast<int>(device)) == cudaSuccess, "select the CUDA device");
  TORCH_CHECK(cudaFree(nullptr) == cudaSuccess, "initialize the CUDA context");
  CUdevice handle;
  check(cuDeviceGet(&handle, static_cast<int>(device)), "get the CUDA device");
  CUcontext primary;
  check(cuCtxGetCurrent(&primary), "get the current context");
  int sms = 0;
  check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, handle),
        "query the SM count");
  std::vector<int8_t> table(256, -1);
  CUkernel kernel;
  TORCH_CHECK(cudaGetKernel(reinterpret_cast<cudaKernel_t *>(&kernel),
                            reinterpret_cast<void const *>(sm_of_cta)) == cudaSuccess,
              "look up the SM probe kernel");
  using SmResourceSplit =
      CUresult(CUDAAPI *)(CUdevResource *, unsigned int, CUdevResource const *, CUdevResource *,
                          unsigned int, CU_DEV_SM_RESOURCE_GROUP_PARAMS *);
  // Resolved at the driver's own version: a newer header's version is rejected by an older driver.
  int driver = 0;
  check(cuDriverGetVersion(&driver), "query the driver version");
  void *entry = nullptr;
  CUdriverProcAddressQueryResult query = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  check(
      cuGetProcAddress("cuDevSmResourceSplit", &entry, driver, CU_GET_PROC_ADDRESS_DEFAULT, &query),
      "look up cuDevSmResourceSplit");
  TORCH_CHECK(entry != nullptr, "the driver has no SM resource split by locality domain");
  auto const split = reinterpret_cast<SmResourceSplit>(entry);
  CUdevResource resource{};
  check(cuDeviceGetDevResource(handle, &resource, CU_DEV_RESOURCE_TYPE_SM), "get the SM resource");
  for (int domain = 0; domain < 2; ++domain) {
    CU_DEV_SM_RESOURCE_GROUP_PARAMS parameters{};
    parameters.flags = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID;
    parameters.localityDomainId = static_cast<unsigned>(domain);
    check(split(nullptr, 1, &resource, nullptr, 0, &parameters), "size the domain's SM group");
    TORCH_CHECK(parameters.smCount > 0, "locality domain ", domain, " has no SM");
    CUdevResource part{};
    check(split(&part, 1, &resource, nullptr, 0, &parameters), "split the domain's SMs");
    CUdevResourceDesc description;
    check(cuDevResourceGenerateDesc(&description, &part, 1), "describe the domain's SMs");
    CUgreenCtx green;
    check(cuGreenCtxCreate(&green, description, handle, CU_GREEN_CTX_DEFAULT_STREAM),
          "create the domain's green context");
    CUcontext context;
    check(cuCtxFromGreenCtx(&context, green), "enter the domain's green context");
    check(cuCtxSetCurrent(context), "enter the domain's green context");
    CUstream stream;
    check(cuGreenCtxStreamCreate(&stream, green, CU_STREAM_NON_BLOCKING, 0), "create a stream");
    int const grid = 8 * sms;
    CUdeviceptr sm_ids;
    check(cuMemAlloc(&sm_ids, grid * sizeof(unsigned)), "allocate the probe output");
    CUlaunchConfig config{};
    config.gridDimX = grid;
    config.gridDimY = config.gridDimZ = 1;
    config.blockDimX = 128;
    config.blockDimY = config.blockDimZ = 1;
    config.hStream = stream;
    long long cycles = 20000;
    void *arguments[] = {&sm_ids, &cycles};
    check(cuLaunchKernelEx(&config, reinterpret_cast<CUfunction>(kernel), arguments, nullptr),
          "launch the SM probe");
    check(cuStreamSynchronize(stream), "run the SM probe");
    std::vector<unsigned> ids(grid);
    check(cuMemcpyDtoH(ids.data(), sm_ids, grid * sizeof(unsigned)), "read the SM ids");
    for (unsigned id : ids) {
      TORCH_CHECK(id < 256, "SM id ", id, " out of range");
      TORCH_CHECK(table[id] < 0 || table[id] == domain, "SM ", id, " is in both domains");
      table[id] = static_cast<int8_t>(domain);
    }
    cuMemFree(sm_ids);
    cuStreamDestroy(stream);
    check(cuCtxSetCurrent(primary), "restore the primary context");
    check(cuGreenCtxDestroy(green), "destroy the domain's green context");
  }
  torch::Tensor host = torch::empty({256}, torch::dtype(torch::kInt8));
  std::memcpy(host.data_ptr(), table.data(), table.size());
  return host.to(torch::Device(torch::kCUDA, static_cast<int>(device)));
}

} // namespace mega_moe_locality

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("domain_count", &mega_moe_locality::domain_count);
  module.def("pointer_domain", &mega_moe_locality::pointer_domain);
  module.def("place_split", &mega_moe_locality::place_split);
  module.def("sm_domain_table", &mega_moe_locality::sm_domain_table);
}
