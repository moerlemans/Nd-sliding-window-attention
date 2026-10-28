// Registers the kernels as PyTorch custom operators (TORCH_LIBRARY) instead of a
// pybind11 module. Two consequences:
//   - the extension uses only the Python limited API (abi3), so one wheel serves
//     every CPython >= 3.10 for a given torch/CUDA build;
//   - the ops are visible to the dispatcher, so torch.compile can trace them (the
//     fake/meta implementations and autograd are registered in attention.py).
// The ops live under torch.ops.sliding_window_attention.*; Python never calls into
// this module directly - importing it only runs the registrations below.
//
// This is the setuptools build. The HF kernel-builder build registers the same ops
// (register_ops.h) from torch-ext/torch_binding.cpp under its own namespace.
#include <Python.h>

#include "register_ops.h"

TORCH_LIBRARY(sliding_window_attention, m) {
    swa_binding::register_ops(m);
}

// A minimal module init so `import sliding_window_attention._C` loads the library
// (and runs the registrations above) through the normal import machinery.
extern "C" {
PyObject* PyInit__C(void) {
    static struct PyModuleDef module_def = {PyModuleDef_HEAD_INIT, "_C", nullptr, -1, nullptr};
    return PyModule_Create(&module_def);
}
}
