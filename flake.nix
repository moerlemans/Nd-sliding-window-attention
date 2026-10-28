{
  # HF kernel-builder entry point: `kernel-builder build-and-copy -L` builds every
  # required Torch/CUDA variant from build.toml. Commit flake.lock (created by the first
  # build or `nix flake lock`), otherwise builds are flagged dirty.
  description = "Nd sliding window attention with registers";

  inputs = {
    kernel-builder.url = "github:huggingface/kernels";
  };

  outputs =
    { self, kernel-builder, ... }:
    kernel-builder.lib.genKernelFlakeOutputs {
      inherit self;
      path = ./.;
    };
}
