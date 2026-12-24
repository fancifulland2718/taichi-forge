#pragma once
#include "taichi/python/export.h"

namespace taichi {
void export_torch_cuda(py::module &m);
}
