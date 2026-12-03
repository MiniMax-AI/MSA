// Host API of the locality-domain extension of ops.common.
//
// A two-die Blackwell GPU exposes each die as a CUDA locality domain: a set of SMs and the device
// memory attached to them. This extension reports the domains, measures which domain every SM id
// belongs to, and backs a PyTorch memory pool whose segments alternate between the two domains in
// fixed-size stripes (die-striped memory).
#pragma once

#include <cuda_runtime_api.h>
#include <torch/extension.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>

namespace ops_common {

// Number of locality domains `device` reports; 0 when the driver does not report them.
int64_t domain_count(int64_t device);

// Locality domain of the device memory at `address`; -1 when the memory is not localized to one
// domain or the driver cannot tell.
int64_t address_domain(int64_t address);

// Whether the driver provides the SM resource split by locality domain that the probe needs.
bool has_sm_resource_split();

// Host int32[256] tensor: the locality domain of every SM id of `device`, -1 for ids without an SM.
// The SMs of each domain are observed by running a probe kernel in a green context restricted to
// that domain's SM split; SMs that belong to no split are assigned to the domain from whose memory
// they load faster. Synchronizes the device before every probe launch. Requires a device of two
// locality domains; raises when the probe fails.
torch::Tensor probe_sm_domains(int64_t device);

// Registers a die-striped pool owner on `device` and returns (owner id, stripe bytes), the stripe
// rounded up to the allocation granularity of locality-domain memory.
std::tuple<int64_t, int64_t> create_striped_owner(int64_t device, int64_t stripe_bytes);

// Routes every allocation of the owner's device that is not part of a CUDA graph capture, from any
// thread, to the caching-allocator pool `(pool_first, pool_second)` whose segments the owner backs.
// Raises when a pool is already routed on that device.
void begin_striped_routing(int64_t owner, uint64_t pool_first, uint64_t pool_second);

// Ends the routing started by begin_striped_routing.
void end_striped_routing(int64_t owner, uint64_t pool_first, uint64_t pool_second);

// Returns the cached segments of the released pool `(pool_first, pool_second)` to the driver.
void empty_pool_cache(uint64_t pool_first, uint64_t pool_second);

// Marks the owner closed; its record is dropped once its last segment is released.
void close_striped_owner(int64_t owner);

// (live segments, their total bytes) of the owner; (0, 0) for an unknown owner.
std::tuple<int64_t, int64_t> striped_owner_stats(int64_t owner);

// (segment base, stripe bytes, domain of the first stripe) of the die-striped segment that holds
// `address`, or nothing when no live segment holds it.
std::optional<std::tuple<int64_t, int64_t, int64_t>> striped_segment(int64_t address);

} // namespace ops_common

// Allocator entry points of torch.cuda.memory.CUDAPluggableAllocator.
extern "C" {
__attribute__((visibility("default"))) void *ops_die_striped_malloc(size_t size, int device,
                                                                    cudaStream_t stream);
__attribute__((visibility("default"))) void ops_die_striped_free(void *pointer, size_t size,
                                                                 int device, cudaStream_t stream);
}
