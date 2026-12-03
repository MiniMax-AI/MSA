// SM-to-domain table of a device of two locality domains.
//
// The driver splits the SMs of the device by locality domain; a probe kernel launched in a green
// context restricted to one domain's split records the SM ids of that domain. SMs that belong to
// neither split are assigned by latency: a pointer chain far larger than L2 is placed on domain 0,
// then on domain 1, and each such SM goes to the domain from whose memory its fastest walk is
// shorter.
#include "locality_api.hpp"
#include "sm100/common/locality_driver.hpp"
#include "sm100/kernel/sm_domain_probe.cuh"

#include <ATen/CPUGeneratorImpl.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace ops_common {
namespace {

constexpr int kSmTableSize = 256; // SM ids are below 256
constexpr int kNoSm = -1;

// Domain probe: enough resident CTAs for a while to reach every SM of the launching context.
constexpr int kRecordCtas = 4096;
constexpr int kRecordThreads = 128;
constexpr long long kRecordSpinCycles = 100000;

// Latency probe: one link per 128-byte line of a 256 MiB chain, walked by single-warp CTAs.
constexpr int64_t kChainBytes = int64_t{256} << 20;
constexpr int64_t kLineBytes = 128;
constexpr int64_t kLineInts = kLineBytes / static_cast<int64_t>(sizeof(int));
constexpr int64_t kChainLines = kChainBytes / kLineBytes;
constexpr uint64_t kChainSeed = 0;
constexpr int kChaseCtasPerSm = 4;
constexpr int kChaseThreads = 32;
constexpr int kWarmupSteps = 64;
constexpr int kChaseSteps = 256;
constexpr int kChaseRounds = 4; // repeated until every unattributed SM was sampled

using SmResourceSplit = CUresult(CUDAAPI *)(CUdevResource *, unsigned int, CUdevResource const *,
                                            CUdevResource *, unsigned int,
                                            CU_DEV_SM_RESOURCE_GROUP_PARAMS *);

// The split entry point of this header's version, or of the driver's when the driver is older: a
// version above the driver's is rejected, and a newer driver still returns the variant whose
// prototype SmResourceSplit spells out. Null when the driver has none.
SmResourceSplit find_sm_resource_split() {
  int driver = 0;
  if (cuDriverGetVersion(&driver) != CUDA_SUCCESS) {
    return nullptr;
  }
  int const version = driver < CUDA_VERSION ? driver : CUDA_VERSION;
  void *entry = nullptr;
  CUdriverProcAddressQueryResult query = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  if (cuGetProcAddress("cuDevSmResourceSplit", &entry, version, CU_GET_PROC_ADDRESS_DEFAULT,
                       &query) != CUDA_SUCCESS ||
      query != CU_GET_PROC_ADDRESS_SUCCESS) {
    return nullptr;
  }
  return reinterpret_cast<SmResourceSplit>(entry);
}

class GreenContext {
public:
  GreenContext(CUdevResourceDesc description, CUdevice device) {
    check_driver(cuGreenCtxCreate(&green_, description, device, CU_GREEN_CTX_DEFAULT_STREAM),
                 "create the green context of a locality domain");
  }
  ~GreenContext() { cuGreenCtxDestroy(green_); }
  GreenContext(GreenContext const &) = delete;
  GreenContext &operator=(GreenContext const &) = delete;

  CUgreenCtx get() const { return green_; }
  CUcontext context() const {
    CUcontext context;
    check_driver(cuCtxFromGreenCtx(&context, green_), "enter the green context");
    return context;
  }

private:
  CUgreenCtx green_ = nullptr;
};

// Makes `context` current on this thread while alive and then restores the previous context.
class CurrentContext {
public:
  explicit CurrentContext(CUcontext context) {
    check_driver(cuCtxGetCurrent(&previous_), "get the current context");
    check_driver(cuCtxSetCurrent(context), "make a context current");
  }
  ~CurrentContext() { cuCtxSetCurrent(previous_); }
  CurrentContext(CurrentContext const &) = delete;
  CurrentContext &operator=(CurrentContext const &) = delete;

private:
  CUcontext previous_ = nullptr;
};

class OwnedStream {
public:
  // A non-blocking stream of the current context.
  OwnedStream() {
    check_driver(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING), "create a probe stream");
  }
  // A non-blocking stream of `green`: kernels launched on it run on the green context's SMs only.
  explicit OwnedStream(CUgreenCtx green) {
    check_driver(cuGreenCtxStreamCreate(&stream_, green, CU_STREAM_NON_BLOCKING, 0),
                 "create a stream of the green context");
  }
  ~OwnedStream() { cuStreamDestroy(stream_); }
  OwnedStream(OwnedStream const &) = delete;
  OwnedStream &operator=(OwnedStream const &) = delete;

  CUstream get() const { return stream_; }

private:
  CUstream stream_ = nullptr;
};

// Device memory of the current context.
class DeviceArray {
public:
  explicit DeviceArray(size_t bytes) {
    check_driver(cuMemAlloc(&pointer_, bytes), "allocate probe memory");
  }
  ~DeviceArray() { cuMemFree(pointer_); }
  DeviceArray(DeviceArray const &) = delete;
  DeviceArray &operator=(DeviceArray const &) = delete;

  CUdeviceptr get() const { return pointer_; }

private:
  CUdeviceptr pointer_ = 0;
};

// One virtual address range backed by memory of a single locality domain.
class DomainMemory {
public:
  DomainMemory(int device, int domain, size_t bytes) {
    CUmemAllocationProp const property = domain_allocation_property(device, domain);
    size_t const granularity = domain_granularity(device);
    bytes_ = round_up(bytes, granularity);
    check_driver(cuMemAddressReserve(&base_, bytes_, granularity, 0, 0),
                 "reserve a virtual address range");
    CUmemGenericAllocationHandle handle;
    CUresult status = cuMemCreate(&handle, bytes_, &property, 0);
    if (status == CUDA_SUCCESS) {
      status = cuMemMap(base_, bytes_, 0, handle, 0);
      cuMemRelease(handle); // the mapping keeps the physical memory alive
      mapped_ = status == CUDA_SUCCESS;
    }
    if (status == CUDA_SUCCESS) {
      CUmemAccessDesc const access = device_access(device);
      status = cuMemSetAccess(base_, bytes_, &access, 1);
    }
    if (status != CUDA_SUCCESS) {
      release();
      check_driver(status, "allocate locality-domain memory for the latency probe");
    }
  }
  ~DomainMemory() { release(); }
  DomainMemory(DomainMemory const &) = delete;
  DomainMemory &operator=(DomainMemory const &) = delete;

  void *pointer() const { return reinterpret_cast<void *>(base_); }

private:
  void release() {
    if (mapped_) {
      cuMemUnmap(base_, bytes_);
    }
    if (base_ != 0) {
      cuMemAddressFree(base_, bytes_);
    }
    mapped_ = false;
    base_ = 0;
  }

  CUdeviceptr base_ = 0;
  size_t bytes_ = 0;
  bool mapped_ = false;
};

// SM ids of the CTAs of one record_sm_ids launch on `stream` (of the current context).
std::vector<unsigned> record_sm_ids_on(CUstream stream, CUkernel kernel) {
  DeviceArray output(kRecordCtas * sizeof(unsigned));
  CUlaunchConfig config{};
  config.gridDimX = kRecordCtas;
  config.gridDimY = config.gridDimZ = 1;
  config.blockDimX = kRecordThreads;
  config.blockDimY = config.blockDimZ = 1;
  config.hStream = stream;
  CUdeviceptr sm_ids = output.get();
  long long spin_cycles = kRecordSpinCycles;
  void *arguments[] = {&sm_ids, &spin_cycles};
  check_driver(cuLaunchKernelEx(&config, reinterpret_cast<CUfunction>(kernel), arguments, nullptr),
               "launch the SM probe");
  check_driver(cuStreamSynchronize(stream), "run the SM probe");
  std::vector<unsigned> ids(kRecordCtas);
  check_driver(cuMemcpyDtoH(ids.data(), sm_ids, ids.size() * sizeof(unsigned)), "read the SM ids");
  return ids;
}

struct DomainSms {
  std::vector<unsigned> ids;
  unsigned split_sm_count;
};

// SM ids observed in a green context that holds exactly the SM split of `domain`. The device is
// synchronized first: the probe stream does not wait for other streams, and work still queued
// there would keep SMs from the probe.
DomainSms domain_sm_ids(CUdevice device, SmResourceSplit split, int domain, CUkernel kernel) {
  C10_CUDA_CHECK(cudaDeviceSynchronize());
  CUdevResource resource{};
  check_driver(cuDeviceGetDevResource(device, &resource, CU_DEV_RESOURCE_TYPE_SM),
               "get the SM resource of the device");
  CU_DEV_SM_RESOURCE_GROUP_PARAMS parameters{};
  parameters.flags = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID;
  parameters.localityDomainId = static_cast<unsigned>(domain);
  // The first call fills in the SM count of the domain, the second one produces the resource.
  check_driver(split(nullptr, 1, &resource, nullptr, 0, &parameters),
               "size the SM split of a locality domain");
  TORCH_CHECK(parameters.smCount > 0, "locality domain ", domain, " has no SM");
  CUdevResource part{};
  check_driver(split(&part, 1, &resource, nullptr, 0, &parameters),
               "split the SMs of a locality domain");
  CUdevResourceDesc description;
  check_driver(cuDevResourceGenerateDesc(&description, &part, 1),
               "describe the SMs of a locality domain");
  GreenContext green(description, device);
  CurrentContext current(green.context());
  OwnedStream stream(green.get());
  return {record_sm_ids_on(stream.get(), kernel), part.sm.smCount};
}

// Assigns every SM of `unattributed` to the domain whose memory it reaches with the shorter
// fastest pointer-chain walk.
void assign_by_latency(int device, int sm_count, std::vector<unsigned> const &unattributed,
                       std::vector<int> &table) {
  // One cycle through all lines of the chain in random order; the same chain on both domains.
  at::Generator generator = at::detail::createCPUGenerator(kChainSeed);
  torch::Tensor const order = torch::randperm(kChainLines, generator, torch::dtype(torch::kInt64));
  torch::Tensor successor = torch::empty_like(order);
  successor.index_put_({order}, order.roll(-1));
  torch::Tensor const links = (successor * kLineInts).to(torch::kInt32);

  int const ctas = kChaseCtasPerSm * sm_count;
  torch::TensorOptions const on_device = torch::TensorOptions().device(torch::kCUDA, device);
  cudaStream_t const stream = at::cuda::getCurrentCUDAStream(device).stream();
  constexpr long long kNotSampled = std::numeric_limits<long long>::max();
  std::vector<long long> fastest(kDomainCount * kSmTableSize, kNotSampled);
  for (int domain = 0; domain < kDomainCount; ++domain) {
    DomainMemory memory(device, domain, kChainBytes);
    torch::Tensor chain = torch::from_blob(memory.pointer(), {kChainLines, kLineInts},
                                           on_device.dtype(torch::kInt32));
    chain.select(1, 0).copy_(links);
    torch::Tensor position =
        (torch::randint(kChainLines, {ctas}, generator, torch::dtype(torch::kInt64)) * kLineInts)
            .to(on_device.dtype(torch::kInt32));
    torch::Tensor sm_ids = torch::empty({ctas}, on_device.dtype(torch::kInt32));
    torch::Tensor cycles = torch::empty({ctas}, on_device.dtype(torch::kInt64));
    auto const chase = [&](int steps) {
      chase_pointer_chain<<<ctas, kChaseThreads, 0, stream>>>(
          chain.data_ptr<int>(), position.data_ptr<int>(),
          reinterpret_cast<unsigned *>(sm_ids.data_ptr<int>()),
          reinterpret_cast<long long *>(cycles.data_ptr<int64_t>()), steps);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    chase(kWarmupSteps); // page tables of the chain
    long long *const best = fastest.data() + domain * kSmTableSize;
    for (int round = 0; round < kChaseRounds; ++round) {
      chase(kChaseSteps);
      torch::Tensor const host_ids = sm_ids.cpu();
      torch::Tensor const host_cycles = cycles.cpu();
      int const *const id = host_ids.data_ptr<int>();
      int64_t const *const cycle = host_cycles.data_ptr<int64_t>();
      for (int cta = 0; cta < ctas; ++cta) {
        TORCH_CHECK(id[cta] >= 0 && id[cta] < kSmTableSize, "SM id ", id[cta], " out of range");
        best[id[cta]] = std::min(best[id[cta]], static_cast<long long>(cycle[cta]));
      }
      if (std::all_of(unattributed.begin(), unattributed.end(),
                      [&](unsigned sm) { return best[sm] != kNotSampled; })) {
        break;
      }
    }
    // The chain memory is released at the end of this iteration.
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  for (unsigned sm : unattributed) {
    long long const near_first = fastest[sm];
    long long const near_second = fastest[kSmTableSize + sm];
    TORCH_CHECK(near_first != kNotSampled && near_second != kNotSampled, "SM ", sm,
                " was never sampled by the latency probe");
    table[sm] = near_first < near_second ? 0 : 1;
  }
}

} // namespace

bool has_sm_resource_split() { return find_sm_resource_split() != nullptr; }

torch::Tensor probe_sm_domains(int64_t device_index) {
  int const device = static_cast<int>(device_index);
  TORCH_CHECK(domain_count(device) == kDomainCount, "device ", device,
              " does not report two locality domains");
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  C10_CUDA_CHECK(cudaFree(nullptr));       // the primary context exists and is current
  C10_CUDA_CHECK(cudaDeviceSynchronize()); // see domain_sm_ids
  CUdevice handle;
  check_driver(cuDeviceGet(&handle, device), "get the CUDA device");
  int sm_count = 0;
  check_driver(cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, handle),
               "query the SM count");
  cudaKernel_t record_kernel;
  C10_CUDA_CHECK(cudaGetKernel(&record_kernel, record_sm_ids));
  CUkernel const kernel = reinterpret_cast<CUkernel>(record_kernel);

  // Every SM id of the device, observed in its primary context.
  std::vector<bool> present(kSmTableSize, false);
  {
    OwnedStream stream;
    for (unsigned id : record_sm_ids_on(stream.get(), kernel)) {
      TORCH_CHECK(id < static_cast<unsigned>(kSmTableSize), "SM id ", id, " out of range");
      present[id] = true;
    }
  }
  int const reached = static_cast<int>(std::count(present.begin(), present.end(), true));
  TORCH_CHECK(reached == sm_count, "the SM probe reached ", reached, " of the device's ", sm_count,
              " SMs");

  std::vector<int> table(kSmTableSize, kNoSm);
  SmResourceSplit const split = find_sm_resource_split();
  TORCH_CHECK(split != nullptr, "the driver has no SM resource split by locality domain");
  for (int domain = 0; domain < kDomainCount; ++domain) {
    DomainSms const sms = domain_sm_ids(handle, split, domain, kernel);
    std::vector<bool> seen(kSmTableSize, false);
    for (unsigned id : sms.ids) {
      TORCH_CHECK(id < static_cast<unsigned>(kSmTableSize) && present[id],
                  "the probe of locality domain ", domain, " ran on unknown SM ", id);
      TORCH_CHECK(table[id] == kNoSm || table[id] == domain, "SM ", id,
                  " belongs to both locality domains");
      table[id] = domain;
      seen[id] = true;
    }
    unsigned const distinct = static_cast<unsigned>(std::count(seen.begin(), seen.end(), true));
    TORCH_CHECK(distinct == sms.split_sm_count, "the probe of locality domain ", domain,
                " reached ", distinct, " of its ", sms.split_sm_count, " SMs");
  }

  std::vector<unsigned> unattributed;
  for (int id = 0; id < kSmTableSize; ++id) {
    if (present[id] && table[id] == kNoSm) {
      unattributed.push_back(static_cast<unsigned>(id));
    }
  }
  if (!unattributed.empty()) {
    assign_by_latency(device, sm_count, unattributed, table);
  }
  torch::Tensor result = torch::empty({kSmTableSize}, torch::dtype(torch::kInt32));
  std::copy(table.begin(), table.end(), result.data_ptr<int>());
  return result;
}

} // namespace ops_common
