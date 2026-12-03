// CUDA driver helpers shared by the locality-domain translation units.
#pragma once

#include <c10/util/Exception.h>
#include <cuda.h>

#include <cstddef>

namespace ops_common {

// The runtime targets devices whose two dies are reported as two locality domains.
inline constexpr int kDomainCount = 2;

inline void check_driver(CUresult status, char const *operation) {
  if (status != CUDA_SUCCESS) {
    char const *message = nullptr;
    cuGetErrorString(status, &message);
    TORCH_CHECK(false, operation, ": ", message ? message : "unknown driver error", " (CUresult ",
                static_cast<int>(status), ")");
  }
}

inline size_t round_up(size_t value, size_t multiple) {
  return (value + multiple - 1) / multiple * multiple;
}

// Pinned device memory of `device` that physically lies on locality domain `domain`.
inline CUmemAllocationProp domain_allocation_property(int device, int domain) {
  CUmemAllocationProp property{};
  property.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  property.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
  property.location.localized.deviceId = static_cast<unsigned char>(device);
  property.location.localized.localityDomainId = static_cast<unsigned char>(domain);
  return property;
}

// Read-write access of `device` to a mapped virtual address range.
inline CUmemAccessDesc device_access(int device) {
  CUmemAccessDesc access{};
  access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access.location.id = device;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  return access;
}

// Recommended allocation granularity of locality-domain memory on `device`.
inline size_t domain_granularity(int device) {
  CUmemAllocationProp const property = domain_allocation_property(device, 0);
  size_t granularity = 0;
  check_driver(
      cuMemGetAllocationGranularity(&granularity, &property, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
      "query the allocation granularity of locality-domain memory");
  return granularity;
}

} // namespace ops_common
