"""Microbenchmark for custom-operator dispatch and a fused kernel.

The script reports two numbers per configuration:

* ``dispatch`` — nanoseconds to call a one-node custom operator;
* ``rmsnorm`` — microseconds for the fused example operator and for the
  equivalent composition of TensorPlay ops.

Run it on a machine with a GCU and the vendor stack installed::

    python benchmarks/custom_ops.py --rows 8192 --cols 4096

Without the vendor stack the script still runs against the host adapters,
and the numbers describe the simulation rather than the device.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import tensorplay as tp

from tensorplay_gcu import library

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "examples" / "custom_ops"))

from rmsnorm import rmsnorm  # noqa: E402


@library.custom_op("bench::noop", mutates_args=())
def noop(x: tp.Tensor) -> tp.Tensor:
    """One-node operator used to measure custom-operator dispatch cost."""

    return x


def _synchronize() -> None:
    synchronize = getattr(tp.gcu, "synchronize", None)
    if synchronize is not None:
        synchronize()


def _nanoseconds(fn, iterations: int) -> float:
    fn()
    _synchronize()
    start = time.perf_counter_ns()
    for _ in range(iterations):
        fn()
    _synchronize()
    return (time.perf_counter_ns() - start) / iterations


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="gcu")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=("float32", "float64"),
        help="float64 keeps the benchmark on the portable body",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse()
    import tensorplay_gcu

    tensorplay_gcu.load()

    dtype = getattr(tp, args.dtype)
    x = tp.randn(args.rows, args.cols, device=args.device, dtype=dtype)
    weight = tp.ones(args.cols, device=args.device, dtype=dtype)

    def fused() -> tp.Tensor:
        return rmsnorm(x, weight)

    def composed() -> tp.Tensor:
        rms = (x * x).mean(dim=-1, keepdim=True)
        return x * weight / tp.sqrt(rms + 1e-6)

    for _ in range(args.warmup):
        fused()
        composed()
    _synchronize()

    fused_ns = _nanoseconds(fused, args.iterations)
    composed_ns = _nanoseconds(composed, args.iterations)
    dispatch_ns = _nanoseconds(lambda: noop(x), args.iterations * 10)

    print(f"device      : {args.device}")
    print(f"shape       : {args.rows} x {args.cols} ({args.dtype})")
    print(f"dispatch    : {dispatch_ns:.0f} ns/op")
    print(f"fused       : {fused_ns / 1000.0:.2f} us/op")
    print(f"composed    : {composed_ns / 1000.0:.2f} us/op")
    print(f"speedup     : {composed_ns / fused_ns:.2f}x")


if __name__ == "__main__":
    main()
