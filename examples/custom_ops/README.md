# Fused RMSNorm custom operator

This example is a complete custom operator:

| Piece | File |
| --- | --- |
| Python declaration, GCU kernel, fake kernel, autograd | `rmsnorm.py` |
| C entry point built against the vendor stack | `rmsnorm_gcu.cpp` |

The Python side declares `acme::rmsnorm` with a portable reference body, then
registers a GCU kernel that calls `acme_rmsnorm_f32`. The C kernel handles
contiguous `float32` buffers; every other dtype or layout keeps the portable
body, so the operator stays usable while a specialised kernel is added for
one case at a time.

In host-simulation builds the C kernel runs its loop on host memory. In a
device build it builds `topsatenTensor` descriptors over the buffers and
launches the vendor RMSNorm operator, returning `0` only when the launch
succeeds; a non-zero status makes the Python kernel keep its reference body.

## Run

```bash
python examples/custom_ops/rmsnorm.py
```

The script loads the backend, compiles the C kernel with
`tensorplay_gcu.native.load`, compares the fused forward with the reference
body and runs `tensorplay.autograd.gradcheck` on the registered backward.

Without a GCU and vendor stack, the backend uses its host adapters. The
example then exercises the reference body and the autograd formula, while the
C kernel compiles in simulation mode.

## Use from Python

```python
import tensorplay as tp

from rmsnorm import rmsnorm

x = tp.randn(8, 512, device="gcu")
weight = tp.ones(512, device="gcu")
y = rmsnorm(x, weight)
```

The operator is registered when `rmsnorm.py` is imported; put
`examples/custom_ops` on `sys.path` or import the file directly.
