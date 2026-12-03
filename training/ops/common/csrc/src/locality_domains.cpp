// Locality-domain queries answered by the driver.
#include "locality_api.hpp"

#include <cuda.h>

namespace ops_common {

int64_t domain_count(int64_t device) {
  CUdevice handle;
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&handle, static_cast<int>(device)) != CUDA_SUCCESS) {
    return 0;
  }
  int count = 0;
  if (cuDeviceGetAttribute(&count, CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT, handle) !=
      CUDA_SUCCESS) {
    return 0;
  }
  return count;
}

int64_t address_domain(int64_t address) {
  int ordinal = -1;
  if (cuPointerGetAttribute(&ordinal, CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL,
                            static_cast<CUdeviceptr>(address)) != CUDA_SUCCESS) {
    return -1;
  }
  return ordinal;
}

} // namespace ops_common
