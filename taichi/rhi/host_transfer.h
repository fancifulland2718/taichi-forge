#pragma once

#include <exception>
#include "taichi/rhi/public_device.h"

namespace taichi::lang {

// The C API retains its error category and copies the original driver message.
// Status-only RHI callers use the same backend operation without an error sink.
struct HostTransferResult {
  RhiResult status{RhiResult::success};
  std::exception_ptr cause;

  void check(const char *operation) const;
};

HostTransferResult upload_data(Device &device,
                               DevicePtr *pointers,
                               const void **data,
                               size_t *sizes,
                               int count = 1);
HostTransferResult readback_data(Device &device,
                                 DevicePtr *pointers,
                                 void **data,
                                 size_t *sizes,
                                 int count = 1);
HostTransferResult readback_data(Device &device,
                                 DevicePtr *pointers,
                                 void **data,
                                 size_t *sizes,
                                 int count,
                                 const std::vector<StreamSemaphore> &wait);
RhiResult readback_packed(Device &device,
                          DevicePtr *pointers,
                          void **data,
                          size_t *sizes,
                          int count,
                          DevicePtr staging,
                          size_t capacity,
                          const std::vector<StreamSemaphore> &wait = {});
HostTransferResult map_memory(Device &device,
                              DeviceAllocation alloc,
                              void **pointer);

}  // namespace taichi::lang
