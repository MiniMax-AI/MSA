// Die-striped segments for torch.cuda.memory.CUDAPluggableAllocator.
//
// Every segment handed to PyTorch is one virtual address range built with the CUDA virtual memory
// management API. Consecutive chunks of `stripe` bytes are backed alternately by memory of locality
// domain 0 and 1; the domain of the first chunk alternates from one segment of an owner to the
// next, so that many small segments do not all start on the same domain. For the byte at offset o
// of a segment: domain(o) = ((o / stripe) + start) & 1.
//
// The allocator callbacks carry no user data, so the routing state and the registry of live
// segments are shared by the process, guarded by one mutex: an owner (one DieStripedPool) is the
// target of a device's allocations while it routes them, and every segment records its owner so
// that the owner's statistics and the placement of any address inside a segment can be found
// again. Each registry entry belongs to exactly one owner and is removed when the segment is
// released. Driver calls run outside the mutex, and the mutex is never held while calling into the
// caching allocator. The caching allocator calls the allocator callbacks with its device lock held,
// so routing cannot end while an allocation for the routing owner is in flight; the pools refuse
// the `release_lock_on_cudamalloc` allocator setting, which drops that lock, and the callbacks
// still fail an allocation cleanly when its route or owner is gone.
#include "locality_api.hpp"
#include "sm100/common/locality_driver.hpp"

#include <c10/cuda/CUDAAllocatorConfig.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <unordered_map>

namespace ops_common {
namespace {

constexpr int64_t kMaxStripeBytes = int64_t{1} << 40;

struct Segment {
  size_t bytes;
  size_t stripe_bytes;
  int start_domain;
  int64_t owner;
};

struct Owner {
  int device;
  size_t stripe_bytes;
  size_t granularity;
  uint64_t created_segments = 0; // its parity is the start domain of the next segment
  int64_t live_segments = 0;
  int64_t live_bytes = 0;
  bool closed = false;
};

struct AllocatorState {
  std::mutex mutex;
  std::map<CUdeviceptr, Segment> segments;   // live segments by base address
  std::unordered_map<int64_t, Owner> owners; // registered owners
  std::unordered_map<int, int64_t> routes;   // device -> owner that receives its allocations
  int64_t next_owner = 1;
};

// Never destroyed: PyTorch may release segments while static objects are torn down at exit.
AllocatorState &state() {
  static AllocatorState *instance = new AllocatorState();
  return *instance;
}

Owner &find_owner(AllocatorState &allocator, int64_t owner) {
  auto const found = allocator.owners.find(owner);
  TORCH_CHECK(found != allocator.owners.end(), "unknown die-striped pool ", owner);
  return found->second;
}

// The caching allocator must keep its device lock across the allocator callbacks (see above).
void check_allocator_keeps_lock() {
  TORCH_CHECK(!c10::cuda::CUDACachingAllocator::CUDAAllocatorConfig::release_lock_on_cudamalloc(),
              "die-striped pools do not support the PyTorch allocator setting "
              "release_lock_on_cudamalloc:True (PYTORCH_CUDA_ALLOC_CONF)");
}

bool stream_is_capturing(cudaStream_t stream) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(stream, &status) != cudaSuccess ||
         status != cudaStreamCaptureStatusNone;
}

// Backs [address, address + bytes) with new physical memory of `domain`. The handle is released at
// once: the mapping keeps the physical memory alive until the range is unmapped.
CUresult map_domain_memory(CUdeviceptr address, size_t bytes, int device, int domain) {
  CUmemAllocationProp const property = domain_allocation_property(device, domain);
  CUmemGenericAllocationHandle handle;
  CUresult status = cuMemCreate(&handle, bytes, &property, 0);
  if (status != CUDA_SUCCESS) {
    return status;
  }
  status = cuMemMap(address, bytes, 0, handle, 0);
  cuMemRelease(handle);
  return status;
}

// Unmaps [base, base + mapped) and frees the reservation [base, base + bytes).
void release_range(CUdeviceptr base, size_t mapped, size_t bytes) {
  if (mapped != 0) {
    cuMemUnmap(base, mapped);
  }
  cuMemAddressFree(base, bytes);
}

void *allocate_striped(size_t size, int device) {
  AllocatorState &allocator = state();
  int64_t owner_id = 0;
  size_t stripe = 0;
  size_t granularity = 0;
  int start = 0;
  {
    std::lock_guard<std::mutex> lock(allocator.mutex);
    auto const route = allocator.routes.find(device);
    if (route == allocator.routes.end()) {
      return nullptr;
    }
    owner_id = route->second;
    auto const found = allocator.owners.find(owner_id);
    if (found == allocator.owners.end()) {
      return nullptr;
    }
    Owner &owner = found->second;
    stripe = owner.stripe_bytes;
    granularity = owner.granularity;
    start = static_cast<int>(owner.created_segments & 1u);
    ++owner.created_segments;
  }

  size_t const bytes = round_up(size == 0 ? 1 : size, granularity);
  CUdeviceptr base = 0;
  if (cuMemAddressReserve(&base, bytes, granularity, 0, 0) != CUDA_SUCCESS) {
    return nullptr;
  }
  CUresult status = CUDA_SUCCESS;
  size_t mapped = 0; // [base, base + mapped) is mapped
  for (size_t offset = 0; status == CUDA_SUCCESS && offset < bytes; offset += stripe) {
    size_t const chunk = bytes - offset < stripe ? bytes - offset : stripe; // the last may be short
    int const domain = static_cast<int>(((offset / stripe) + static_cast<size_t>(start)) & 1u);
    status = map_domain_memory(base + offset, chunk, device, domain);
    if (status == CUDA_SUCCESS) {
      mapped = offset + chunk;
    }
  }
  if (status == CUDA_SUCCESS) {
    CUmemAccessDesc const access = device_access(device);
    status = cuMemSetAccess(base, bytes, &access, 1);
  }
  if (status != CUDA_SUCCESS) {
    release_range(base, mapped, bytes);
    return nullptr;
  }

  {
    std::lock_guard<std::mutex> lock(allocator.mutex);
    auto const owner = allocator.owners.find(owner_id);
    if (owner != allocator.owners.end() && !owner->second.closed) {
      allocator.segments.emplace(base, Segment{bytes, stripe, start, owner_id});
      ++owner->second.live_segments;
      owner->second.live_bytes += static_cast<int64_t>(bytes);
      return reinterpret_cast<void *>(base);
    }
  }
  release_range(base, mapped, bytes);
  return nullptr;
}

void release_striped(void *pointer, int device) {
  AllocatorState &allocator = state();
  CUdeviceptr const base = reinterpret_cast<CUdeviceptr>(pointer);
  size_t bytes = 0;
  {
    std::lock_guard<std::mutex> lock(allocator.mutex);
    auto const found = allocator.segments.find(base);
    if (found == allocator.segments.end()) {
      return;
    }
    bytes = found->second.bytes;
    // An owner stays registered while it has segments.
    auto const owner = allocator.owners.find(found->second.owner);
    if (owner != allocator.owners.end()) {
      --owner->second.live_segments;
      owner->second.live_bytes -= static_cast<int64_t>(bytes);
      if (owner->second.closed && owner->second.live_segments == 0) {
        allocator.owners.erase(owner);
      }
    }
    allocator.segments.erase(found);
  }
  // PyTorch may release a cached segment whose last kernels are still queued, and unmapping does
  // not wait for them: wait for the device first, as cudaFree does.
  int previous = device;
  cudaGetDevice(&previous);
  if (previous != device) {
    cudaSetDevice(device);
  }
  cudaDeviceSynchronize();
  cuMemUnmap(base, bytes);
  cuMemAddressFree(base, bytes);
  if (previous != device) {
    cudaSetDevice(previous);
  }
}

} // namespace

std::tuple<int64_t, int64_t> create_striped_owner(int64_t device, int64_t stripe_bytes) {
  TORCH_CHECK(stripe_bytes >= 1 && stripe_bytes <= kMaxStripeBytes, "stripe of ", stripe_bytes,
              " bytes is outside 1 .. ", kMaxStripeBytes);
  TORCH_CHECK(domain_count(device) == kDomainCount, "device ", device,
              " does not report two locality domains");
  check_allocator_keeps_lock();
  int const index = static_cast<int>(device);
  size_t const granularity = domain_granularity(index);
  size_t const stripe = round_up(static_cast<size_t>(stripe_bytes), granularity);
  AllocatorState &allocator = state();
  std::lock_guard<std::mutex> lock(allocator.mutex);
  int64_t const owner = allocator.next_owner++;
  allocator.owners.emplace(owner, Owner{index, stripe, granularity});
  return {owner, static_cast<int64_t>(stripe)};
}

void begin_striped_routing(int64_t owner, uint64_t pool_first, uint64_t pool_second) {
  check_allocator_keeps_lock();
  AllocatorState &allocator = state();
  int device = 0;
  {
    std::lock_guard<std::mutex> lock(allocator.mutex);
    Owner const &record = find_owner(allocator, owner);
    TORCH_CHECK(!record.closed, "the die-striped pool is closed");
    device = record.device;
    TORCH_CHECK(allocator.routes.find(device) == allocator.routes.end(),
                "a die-striped pool is already active on device ", device);
    allocator.routes.emplace(device, owner);
  }
  try {
    // Streams under CUDA graph capture keep allocating from their graph's pool.
    c10::cuda::CUDACachingAllocator::beginAllocateToPool(
        static_cast<c10::DeviceIndex>(device), {pool_first, pool_second},
        [](cudaStream_t stream) { return !stream_is_capturing(stream); });
  } catch (...) {
    std::lock_guard<std::mutex> lock(allocator.mutex);
    allocator.routes.erase(device);
    throw;
  }
}

void end_striped_routing(int64_t owner, uint64_t pool_first, uint64_t pool_second) {
  AllocatorState &allocator = state();
  int device = 0;
  {
    std::lock_guard<std::mutex> lock(allocator.mutex);
    device = find_owner(allocator, owner).device;
    auto const route = allocator.routes.find(device);
    TORCH_CHECK(route != allocator.routes.end() && route->second == owner,
                "the die-striped pool is not active");
  }
  c10::DeviceIndex const index = static_cast<c10::DeviceIndex>(device);
  c10::cuda::CUDACachingAllocator::endAllocateToPool(index, {pool_first, pool_second});
  // Balances the reference beginAllocateToPool took on the pool.
  c10::cuda::CUDACachingAllocator::releasePool(index, {pool_first, pool_second});
  std::lock_guard<std::mutex> lock(allocator.mutex);
  allocator.routes.erase(device);
}

void empty_pool_cache(uint64_t pool_first, uint64_t pool_second) {
  c10::cuda::CUDACachingAllocator::emptyCache({pool_first, pool_second});
}

void close_striped_owner(int64_t owner) {
  AllocatorState &allocator = state();
  std::lock_guard<std::mutex> lock(allocator.mutex);
  Owner &record = find_owner(allocator, owner);
  auto const route = allocator.routes.find(record.device);
  TORCH_CHECK(route == allocator.routes.end() || route->second != owner,
              "the die-striped pool is still active");
  record.closed = true;
  if (record.live_segments == 0) {
    allocator.owners.erase(owner);
  }
}

std::tuple<int64_t, int64_t> striped_owner_stats(int64_t owner) {
  AllocatorState &allocator = state();
  std::lock_guard<std::mutex> lock(allocator.mutex);
  auto const found = allocator.owners.find(owner);
  if (found == allocator.owners.end()) {
    return {0, 0};
  }
  return {found->second.live_segments, found->second.live_bytes};
}

std::optional<std::tuple<int64_t, int64_t, int64_t>> striped_segment(int64_t address) {
  AllocatorState &allocator = state();
  CUdeviceptr const target = static_cast<CUdeviceptr>(address);
  std::lock_guard<std::mutex> lock(allocator.mutex);
  auto found = allocator.segments.upper_bound(target);
  if (found == allocator.segments.begin()) {
    return std::nullopt;
  }
  --found;
  if (target >= found->first + found->second.bytes) {
    return std::nullopt;
  }
  return std::make_tuple(static_cast<int64_t>(found->first),
                         static_cast<int64_t>(found->second.stripe_bytes),
                         static_cast<int64_t>(found->second.start_domain));
}

} // namespace ops_common

extern "C" {

void *ops_die_striped_malloc(size_t size, int device, cudaStream_t) {
  return ops_common::allocate_striped(size, device);
}

void ops_die_striped_free(void *pointer, size_t, int device, cudaStream_t) {
  ops_common::release_striped(pointer, device);
}
}
