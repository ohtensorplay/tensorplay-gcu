# Custom operators on GCU

A custom operator has two halves:

1. a **Python declaration** — its name, mutation contract, fake kernel,
   autograd formula and device kernels;
2. an optional **native kernel** — the code that runs on the GCU.

`tensorplay_gcu` supports both. The Python half is
`tensorplay_gcu.library`; the native half is `tensorplay_gcu.native`.

---

## 1. A portable operator with a GCU kernel

```python
import tensorplay as tp
import tensorplay_gcu
from tensorplay_gcu import library

tensorplay_gcu.load()

@library.custom_op("acme::scaled_relu", mutates_args=())
def scaled_relu(x: tp.Tensor, scale: float) -> tp.Tensor:
    # Device-agnostic reference implementation.  CPU tests and compilers use
    # it; on GCU it would also run, but the kernel below is the fast path.
    return (x * scale).relu()

@library.register_kernel("acme::scaled_relu")   # defaults to the GCU slot
def _scaled_relu_gcu(x, scale):
    return (x * scale).relu()

@library.register_fake("acme::scaled_relu")
def _scaled_relu_meta(x, scale):
    return x.new_empty(x.shape)

x = tp.randn(1024, device="gcu")
y = scaled_relu(x, 2.0)
```

`register_kernel` accepts `"gcu"`, `"privateuseone"` and `"PrivateUse1"`;
all three are canonicalised to the framework slot. Pass `"cpu"` (or a list)
to attach another backend.

If the operator only exists on the accelerator, use `gcu_op` instead:

```python
@library.gcu_op("acme::gcu_only", mutates_args=())
def gcu_only(x):
    return x + 1
```

The body is registered for the GCU slot only; calling it on a CPU tensor
raises `NotImplementedError` unless a CPU kernel is added.

### Autograd

Registered operators need an explicit backward. `setup_context` receives
`(ctx, inputs, output)`:

```python
@library.custom_op("acme::square", mutates_args=())
def square(x: tp.Tensor) -> tp.Tensor:
    return x * x

@library.register_autograd(
    "acme::square",
    lambda ctx, grad: 2 * ctx.saved_tensors[0] * grad,
    setup_context=lambda ctx, inputs, output: ctx.save_for_backward(*inputs),
)

x = tp.randn(8, device="gcu")
x.requires_grad_(True)
square(x).sum().backward()
```

Without `register_autograd` the operator is treated as non-differentiable
even if its body is built from differentiable TensorPlay ops.

### Autocast, fake and vmap

```python
from tensorplay_gcu import library

library.register_autocast("acme::scaled_relu", tp.float16)
library.register_fake("acme::scaled_relu", lambda x, s: x.new_empty(x.shape))
library.register_vmap("acme::scaled_relu", vmap_formula)
```

`register_autocast` keys the rule by the runtime device name (`"gcu"`) as
well as the dispatch slot, because TensorPlay resolves custom-op autocast
rules from the tensor's device type.

### Validation

`tensorplay.library.opcheck` and `tensorplay.autograd.gradcheck` work on GCU
operators:

```python
from tensorplay.library import opcheck
opcheck(scaled_relu, (input_tensor, 2.0))   # schema/fake/autograd checks
```

---

## 2. Native kernels

### Build and load

`tensorplay_gcu.native.load` compiles C++ sources against the installed
TopsRider stack and TensorPlay's `p10` headers, links `libp10`,
`libtopsrt.so` and `libtopsaten.so`, embeds the vendor rpath and caches the
result:

```python
from tensorplay_gcu import native

lib = native.load(
    "acme_gcu_ops",
    ["csrc/acme_scale.cpp"],
    extra_cflags=["-DACME_FAST_MATH=1"],
    link_eccl=False,          # True for kernels that launch collectives
)
```

In host-simulation mode (`TP_GCU_FORCE_AVAILABLE=1` without the SDK) the
same sources compile with `-DTP_GCU_SIMULATION=1`, so the tiling and Python
layers can be exercised on a machine without a card.

Each source is compiled on its own with `-MMD`: the object is rebuilt only when
the source, a header named by its depfile, the flags, the compiler or
`libp10` changed. Editing one header recompiles the translation units that
include it, not every kernel in the library. `native.load_inline` accepts the
source text directly and uses the same cache:

```python
kernel = native.load_inline(
    "acme_inline",
    r'''
extern "C" int acme_scale_f32(void* out, const void* x, int64_t n, float f) {
  // device launch, or a host loop in simulation builds
  return 0;
}
''',
)
```

### AOT: `setup.py`

`GCUExtension` and `BuildExtension` are the packaging path. They add the
TopsRider and `p10` include/library directories, link `libp10`,
`libtopsrt`, `libtopsaten` (and optionally `libeccl`), and honour
`define_macros` / `undef_macros`:

```python
from setuptools import setup
from tensorplay_gcu.utils.cpp_extension import GCUExtension, BuildExtension

setup(
    name="acme_gcu_ops",
    ext_modules=[GCUExtension(
        "acme_gcu_ops",
        sources=["csrc/acme_scale.cpp"],
        eccl=False,
        extra_compile_args={"cxx": ["-O3", "-DACME_FAST_MATH=1"]},
    )],
    cmdclass={"build_ext": BuildExtension},
)
```

Both paths share the same per-translation-unit build logic: each object records
the headers its depfile named, so an edit recompiles only the translation
units that include the changed header.

For a build system that is neither `setup.py` nor `native.load`,
`tensorplay_gcu.utils` exposes the pieces: `include_dirs()`,
`library_dirs()`, `link_flags(eccl=...)`, `load_custom_ops()` and
`resolve_symbol()`.

### Path A — exported C symbol (new operators)

This is the recommended path for a brand-new operator. The C kernel takes
raw buffers; the Python kernel owns the TensorPlay Tensor plumbing.

```cpp
// csrc/acme_scale.cpp
#include "tp_gcu_custom_op.h"
#include <cstdint>

extern "C" TP_GCU_EXPORT int acme_scale_f32(
    void* out, const void* x, int64_t n, float factor) {
  if (out == nullptr || x == nullptr || n < 0) return -1;
  const auto* src = static_cast<const float*>(x);
  auto* dst = static_cast<float*>(out);
  for (int64_t i = 0; i < n; ++i) dst[i] = src[i] * factor;
  return 0;
}
```

The loop above is a host reference for simulation builds. A device build must
launch a tiled program against the buffer addresses and return `0` only after
the launch succeeds; a non-zero status makes the Python kernel keep its
portable body. When the vendor library already provides the operator, build
`topsatenTensor` descriptors over the buffers and launch it instead of
re-deriving the chain — `examples/custom_ops/rmsnorm_gcu.cpp` calls
`topsteRmsNormFwd` this way.

```python
import ctypes
import tensorplay as tp
from tensorplay_gcu import library, native

lib = native.load("acme_gcu_ops", ["csrc/acme_scale.cpp"])
acme_scale_f32 = native.function(
    lib, "acme_scale_f32",
    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_float],
    ctypes.c_int,
)

@library.gcu_op("acme::scale", mutates_args=())
def scale(x: tp.Tensor, factor: float) -> tp.Tensor:
    x = x.contiguous()
    out = tp.empty_like(x)
    rc = acme_scale_f32(
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_int64(x.numel()),
        ctypes.c_float(float(factor)),
    )
    if rc != 0:
        raise RuntimeError(f"acme_scale_f32 failed with status {rc}")
    return out
```

The same shape works with a vendor entry point instead of your own kernel:
bind the `libtopsaten` symbol and call it from the Python kernel. That is
what `tensorplay_gcu.gcu.efficient` does for the fused RMSNorm, RoPE,
SwiGLU and FP8 helpers.

### Path B — dispatcher registration (existing operators)

For an operator TensorPlay already knows — a built-in op, or an op produced
by TensorPlay's C++ codegen — register the kernel in the native dispatcher:

```cpp
#include "tp_gcu_custom_op.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace sig = tensorplay::kernel_signatures;

namespace {
Tensor acme_mm(const Tensor& a, const Tensor& b) {
  // ... launch the vendor kernel ...
}
}  // namespace

TP_GCU_LIBRARY_IMPL(AcmeKernels) {
  m.impl("mm", static_cast<sig::mm*>(&acme_mm));
}
```

`TP_GCU_LIBRARY_IMPL` is exactly
`TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NAME)`. Loading the shared object runs
the static initialiser, and the kernel is live for every later call.

> TensorPlay's YAML→C++ generator (`tools/codegen/tensorplaygen.py`) currently
> emits `CPU`/`CUDA` dispatch keys only. A brand-new C++ operator should use
> Path A, or the generator needs a `PrivateUse1` entry before the generated
> binding can resolve on GCU. Path B is the right tool for replacing a kernel
> that already has a call site.

---

## 3. Loading prebuilt libraries

Ship kernels separately from the Python package and load them at startup:

```bash
export TENSORPLAY_GCU_CUSTOM_OPS=/opt/acme/libacme_gcu_ops.so:/opt/acme/ops.d
```

* entries are `os.pathsep`-separated (`:` on Linux);
* a directory loads its `*.so` files in sorted order;
* duplicates are opened once;
* a broken entry raises during `tensorplay_gcu.load()`. Set
  `TP_GCU_CUSTOM_OPS_STRICT=0` to warn and continue with the rest.

The explicit form is:

```python
import tensorplay_gcu
tensorplay_gcu.load()
tensorplay_gcu.load_custom_ops("/opt/acme/libacme_gcu_ops.so")
```

Libraries load after every built-in registration, so their kernels win
without depending on import order.

---

## 4. Device slot and dispatch

The GCU device occupies TensorPlay's out-of-tree `PrivateUse1` slot, which
the backend renames to `gcu`. Three names therefore refer to the same
thing:

| Spelling | Where it appears |
| --- | --- |
| `"gcu"` | `tp.device("gcu:0")`, `tensor.device.type`, `register_kernel` |
| `"privateuseone"` | the framework's internal registry key |
| `"PrivateUse1"` | `TENSORPLAY_LIBRARY_IMPL`, explicit slot registration |

The helpers in `tensorplay_gcu.library` accept all three and convert them
to the canonical key, so a caller never has to know which layer a name
belongs to.

A Python kernel registered for the slot is selected after the exact device
name misses: `_kernel_for` first looks up `"gcu"`, then maps the slot and
looks up `"privateuseone"`, and finally falls back to the device-agnostic
body. That ordering is why `custom_op` can carry a portable body and a
specialised GCU kernel at the same time.

---

## 5. Performance rules

* Put the whole hot path inside one custom op. A Python body that calls ten
  TensorPlay ops pays ten dispatches; a fused kernel pays one.
* Use a fake kernel and let `tensorplay.compile` capture the operator as an
  opaque node. The compiler never traces into the Python body, so the kernel
  boundary and the fusion opportunity survive.
* Do not call `.item()`, `.cpu()` or NumPy inside a device kernel. Each one
  synchronises the stream and turns a device op into a host round trip.
* For built-in operators that still run through
  `cpu_fallback::register_host_fallbacks`, use
  `tp.utils.count_host_fallbacks()` to find them; a custom op does not fix a
  missing built-in kernel, it only packages a new operation.

### Measuring

[`benchmarks/custom_ops.py`](https://github.com/ohtensorplay/tensorplay-gcu/blob/main/benchmarks/custom_ops.py) reports the
per-call dispatch cost of a one-node custom operator, the latency of the
fused RMSNorm example and the latency of the same computation built from
TensorPlay ops:

```bash
python benchmarks/custom_ops.py --rows 8192 --cols 4096
```

Run it on the target device; without the vendor stack the numbers describe
the host adapters, not the accelerator.
