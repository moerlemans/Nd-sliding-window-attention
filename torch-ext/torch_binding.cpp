// HF kernel-builder entry point (see build.toml). Same ops as
// the setuptools build (sliding_window_attention/csrc/register_ops.h); only the
// namespace differs: kernel-builder sets TORCH_EXTENSION_NAME to a per-build unique
// name and generates registration.h and the matching Python `_ops` module.
#include "registration.h"
#include "register_ops.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
    swa_binding::register_ops(ops);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
