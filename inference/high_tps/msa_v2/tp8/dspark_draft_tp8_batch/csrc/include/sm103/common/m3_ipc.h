#pragma once
// The C interface of the CUDA IPC allocator of the per-rank arena (csrc/src/m3_ipc.cu), declared
// once for the extension binding. m3_ipc.cu is kept byte-identical between the batched draft and
// head packages and does not include this header.
#include <cstddef>

extern "C" {
// 0 = success, -1 = failure with m3_fabric_error() the reason.
const char *m3_fabric_error();
int m3_fabric_handle_size();
int m3_fabric_create(int device, size_t bytes, void **out, void *handle_out, size_t *mapped_size);
int m3_fabric_import(int device, const void *handle, size_t size, void **out);
void *m3_fabric_address(void *mapping);
int m3_fabric_close(void *mapping);
}
