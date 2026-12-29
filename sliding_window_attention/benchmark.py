"""Benchmark sliding window attention on your GPU.

    python -m sliding_window_attention.benchmark            # --quick: a few minutes
    python -m sliding_window_attention.benchmark --full     # more sizes + FlexAttention, longer
    python -m sliding_window_attention.benchmark --json results.json

1. Correctness: every rank (1D, 2D, 3D, 4D, 6D), forward and backward, against dense
   masked attention in float64. Stops if anything is off.
2. Speed: one training step (forward + backward) of the attention op, against
   - dense:  torch scaled_dot_product_attention over ALL tokens (what you would run
             without a window; FlashAttention backend where available),
   - flex:   FlexAttention with the same window + registers mask (--full only; it
             compiles a kernel per shape).
   Out-of-memory is caught and reported as OOM in the table.
"""

import argparse
import gc
import json
import math
import sys
import time

import torch
import torch.nn.functional as F

from .attention import sliding_window_attention
from .reference import build_nd_window_mask

HEADS, HEAD_DIM, REGISTERS = 8, 32, 4

# (rank, radius, quick shapes, extra shapes for --full). 4D/6D keep the last axis >= 8,
# which the tensor-core path needs.
SWEEP = [
    (1, 64, [(4096,), (16384,), (65536,)], [(262144,)]),
    (2, 7, [(64, 64), (128, 128), (256, 256)], [(512, 512)]),
    (3, 2, [(16, 16, 16), (32, 32, 32), (48, 48, 48)], [(64, 64, 64)]),
    (4, 1, [(8, 8, 8, 8), (12, 12, 12, 12), (16, 16, 16, 16)], [(20, 20, 20, 20)]),
    (6, 1, [(4, 4, 4, 4, 4, 8), (5, 5, 5, 5, 5, 8), (6, 6, 6, 6, 6, 8)], [(7, 7, 7, 7, 7, 8)]),
]
CHECKS = [((96,), 5), ((12, 10), 2), ((6, 6, 8), 1), ((4, 4, 4, 8), 1), ((3, 3, 3, 3, 3, 8), 1)]


class Progress:
    """One-line progress bar on stderr."""

    def __init__(self, total, width=30):
        self.total, self.done, self.width, self.t0 = total, 0, width, time.time()

    def show(self, label):
        frac = self.done / self.total
        bar = "#" * int(frac * self.width) + "-" * (self.width - int(frac * self.width))
        sys.stderr.write(f"\r[{bar}] {self.done}/{self.total} {time.time() - self.t0:5.0f}s  {label:<34}")
        sys.stderr.flush()

    def step(self, label=""):
        self.done += 1
        self.show(label)

    def close(self):
        sys.stderr.write("\n")


def _spatial(shape):
    return list(shape) if len(shape) > 1 else None


def _dense_masked(q, k, v, radius, shape):
    mask = build_nd_window_mask(shape, radius, REGISTERS, q.device)
    qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))
    s = (qh @ kh.transpose(-2, -1)) * q.shape[-1] ** -0.5
    return (torch.softmax(s.masked_fill(mask, float("-inf")), -1) @ vh).transpose(1, 2)


def check_correctness(dtype, progress):
    """Max error per rank (forward and gradients) against float64; tolerance by dtype."""
    tol = 1e-3 if dtype == torch.float32 else 3e-2
    rows = []
    for shape, radius in CHECKS:
        progress.show(f"check {len(shape)}D {'x'.join(map(str, shape))}")
        torch.manual_seed(0)
        t = REGISTERS + math.prod(shape)
        q, k, v = (torch.randn(1, t, HEADS, HEAD_DIM, device="cuda", dtype=dtype, requires_grad=True)
                   for _ in range(3))
        out = sliding_window_attention(q, k, v, radius, REGISTERS, _spatial(shape))
        go = torch.randn_like(out)
        grads = torch.autograd.grad(out, (q, k, v), go)
        ref_in = [x.detach().double().requires_grad_(True) for x in (q, k, v)]
        ref = _dense_masked(*ref_in, radius, shape)
        ref_grads = torch.autograd.grad(ref, ref_in, go.double())
        err = max((a.double() - b).abs().max().item()
                  for a, b in zip((out, *grads), (ref, *ref_grads)))
        rows.append((len(shape), shape, err, err <= tol))
        progress.step()
    return rows, tol


def _time_step(fn, q, k, v, iters):
    """Median ms of forward + backward."""
    go = torch.randn_like(q)
    for _ in range(3):
        torch.autograd.grad(fn(q, k, v), (q, k, v), go)
    times = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        torch.autograd.grad(fn(q, k, v), (q, k, v), go)
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    return sorted(times)[len(times) // 2]


def _make_flex(shape, radius, t):
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    def mask_mod(b, h, qi, ki):
        qg, kg = qi - REGISTERS, ki - REGISTERS
        near = qg >= 0  # placeholder all-true of the right type
        for n in reversed(shape):
            near = near & ((qg % n - kg % n).abs() <= radius)
            qg, kg = qg // n, kg // n
        return (qi < REGISTERS) | (ki < REGISTERS) | near

    # _compile=True builds the block mask block by block; without it torch materialises
    # the dense t x t mask, which runs out of memory from ~65k tokens on a 48 GB GPU.
    # A fresh compile per shape: past torch.compile's recompile limit flex_attention silently
    # falls back to eager, which materialises the dense score matrix.
    torch._dynamo.reset()
    block_mask = create_block_mask(mask_mod, None, None, t, t, device="cuda", _compile=True)
    compiled = torch.compile(flex_attention)

    def fn(q, k, v):
        return compiled(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                        block_mask=block_mask).transpose(1, 2)
    return fn


def run_arm(name, shape, radius, dtype, iters):
    """(ms, peak MB) or ('OOM' / 'n/a', None)."""
    t = REGISTERS + math.prod(shape)
    q = k = v = None
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        q, k, v = (torch.randn(1, t, HEADS, HEAD_DIM, device="cuda", dtype=dtype, requires_grad=True)
                   for _ in range(3))
        if name == "ours":
            def fn(q, k, v):
                return sliding_window_attention(q, k, v, radius, REGISTERS, _spatial(shape))
        elif name == "dense":
            def fn(q, k, v):
                return F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        else:
            fn = _make_flex(shape, radius, t)
        ms = _time_step(fn, q, k, v, iters)
        return ms, torch.cuda.max_memory_allocated() / 2**20
    except torch.cuda.OutOfMemoryError:
        return "OOM", None
    except Exception as e:  # e.g. FlexAttention unavailable for this shape/torch
        return f"n/a ({type(e).__name__})", None
    finally:
        del q, k, v
        gc.collect()
        torch.cuda.empty_cache()


def _fmt_ms(x):
    return f"{x:.2f}" if isinstance(x, float) else x.split(" ")[0]


def _speedup(base, ours):
    return f"{base / ours:.1f}x" if isinstance(base, float) and isinstance(ours, float) else "-"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="default: 3 sizes per rank, no FlexAttention")
    mode.add_argument("--full", action="store_true", help="more sizes, plus FlexAttention")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--json", metavar="PATH", help="also write the results as JSON")
    args = p.parse_args(argv)

    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found - this benchmark needs one.")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    full = args.full
    arms = ["ours", "dense"] + (["flex"] if full else [])
    iters = 20 if full else 10
    jobs = [(rank, radius, s) for rank, radius, quick, extra in SWEEP for s in quick + (extra if full else [])]

    gpu = torch.cuda.get_device_name()
    cc = ".".join(map(str, torch.cuda.get_device_capability()))
    print(f"GPU {gpu} (sm {cc}) | torch {torch.__version__} | {args.dtype} | "
          f"{HEADS} heads x head_dim {HEAD_DIM}, {REGISTERS} registers, batch 1 | "
          f"{'full' if full else 'quick'} mode")
    cap = torch.cuda.get_device_capability()
    if dtype == torch.float32:
        print("note: fp32 has no tensor-core path; use bf16/fp16 for the fast kernels.")
    elif dtype == torch.bfloat16 and cap < (8, 0):
        print("note: bf16 tensor cores need sm_80+; on this GPU try --dtype fp16.")
    elif cap < (8, 0):
        print("note: sm < 8.0 runs the older tensor-core variant; sm_80+ is faster.")

    progress = Progress(len(CHECKS) + len(jobs) * len(arms))
    checks, tol = check_correctness(dtype, progress)
    if not all(ok for *_, ok in checks):
        progress.close()
        for rank, shape, err, ok in checks:
            print(f"  {rank}D {shape}: max error {err:.2e} {'ok' if ok else 'FAIL'} (tolerance {tol:.0e})")
        sys.exit("Correctness check FAILED - not benchmarking. Please report this with the output above.")

    results = []
    for rank, radius, shape in jobs:
        row = {"rank": rank, "shape": list(shape), "radius": radius,
               "tokens": math.prod(shape), "neighbours": (2 * radius + 1) ** rank}
        for arm in arms:
            progress.show(f"{rank}D {'x'.join(map(str, shape))} {arm}")
            row[arm], row[f"{arm}_mb"] = run_arm(arm, shape, radius, dtype, iters)
            progress.step()
        results.append(row)
    progress.close()

    print("\nCorrectness (max abs error vs float64, forward + grads): " +
          ", ".join(f"{r}D {e:.1e}" for r, _, e, _ in checks) + f"  -> all ok (tol {tol:.0e})")
    head = ["rank", "shape", "tokens", "window", "ours ms", "dense ms"] + (["flex ms"] if full else []) + \
           ["vs dense"] + (["vs flex"] if full else []) + ["ours MB"]
    lines = []
    for r in results:
        line = [f"{r['rank']}D", "x".join(map(str, r["shape"])), f"{r['tokens']:,}", f"{r['neighbours']:,}",
                _fmt_ms(r["ours"]), _fmt_ms(r["dense"])] + ([_fmt_ms(r["flex"])] if full else []) + \
               [_speedup(r["dense"], r["ours"])] + ([_speedup(r["flex"], r["ours"])] if full else []) + \
               [f"{r['ours_mb']:.0f}" if r["ours_mb"] else "-"]
        lines.append(line)
    widths = [max(len(h), *(len(l[i]) for l in lines)) for i, h in enumerate(head)]
    print("Forward + backward, median ms (window = neighbours per token):")
    print("  ".join(h.rjust(w) for h, w in zip(head, widths)))
    print("  ".join("-" * w for w in widths))
    for line in lines:
        print("  ".join(c.rjust(w) for c, w in zip(line, widths)))

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"gpu": gpu, "capability": cc, "torch": torch.__version__, "dtype": args.dtype,
                       "heads": HEADS, "head_dim": HEAD_DIM, "registers": REGISTERS,
                       "correctness": [{"rank": r, "shape": list(s), "max_err": e} for r, s, e, _ in checks],
                       "results": results}, f, indent=1)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
