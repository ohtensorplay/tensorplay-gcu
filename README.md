<p align="center">
  <img src="docs/enflame.png" alt="Enflame" width="300">
</p>

<h1 align="center">tensorplay-gcu</h1>

**Enflame GCU backend for [TensorPlay]** — native GCU accelerator support in
the [TensorPlay Mega](https://www.tensorplay.cn/) ecosystem (*Travel light.
Reach the frontier.*), built on the TopsRider SDK, vendor operator library,
and ECCL.

```python
import tensorplay as tp
import tensorplay_gcu            # compiles the native part on first load

x = tp.randn(64, 64, device="gcu")
y = (x @ x).relu().sum()
print(y.item())
```

[![build_and_test](https://img.shields.io/github/actions/workflow/status/ohtensorplay/tensorplay-gcu/build_and_test.yml?style=flat-square&label=build%20%26%20test)](https://github.com/ohtensorplay/tensorplay-gcu/actions/workflows/build_and_test.yml)
[![lint](https://img.shields.io/github/actions/workflow/status/ohtensorplay/tensorplay-gcu/lint.yml?style=flat-square&label=lint)](https://github.com/ohtensorplay/tensorplay-gcu/actions/workflows/lint.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![TensorPlay](https://img.shields.io/badge/powered%20by-TensorPlay-orange)](https://github.com/bluemoon-o2/TensorPlay)

<p align="center">
  <a href="./README.md"><strong>English</strong></a> ·
  <a href="./README.zh.md">中文</a> ·
  <a href="https://www.tensorplay.cn/docs/backends/gcu/">Backend Manual</a> ·
  <a href="https://www.tensorplay.cn/">Website</a> ·
  <a href="https://mega.tensorplay.cn/">MegaHub</a>
</p>

---

## What this is

TensorPlay reserves one out-of-tree device slot (`PrivateUse1`) for
accelerators that live outside the framework. This package fills that slot
for Enflame GCU:

- memory comes from the TopsRider runtime through a **caching allocator**;
- the hot operator families run on **vendor library kernels**;
- every operator without a GCU kernel yet runs on the **host** through the
  generic fallback, so models work end to end from day one;
- the device is spelled `"gcu"` in TensorPlay (`tp.ones(3, device="gcu")`).

Around the kernels, the backend registers the device runtime, streams and
events, graph capture (`GCUGraph`), per-device random generators, autocast and
loss scaling, profiler hooks, the `eccl` distributed backend, the
`transfer_to_gcu` migration helper, and **TensorPlay Layer 0 Mega contracts**
(`tensorplay_gcu.mega_ops`):

- all **13 canonical `tensorplay.ops.mega` primitives** routed to TopsRider
  native fused hooks (`tp_gcu_fused_add_rms_norm`, `tp_gcu_fused_swiglu`,
  `tp_gcu_fused_rope`, FP8 quant/dequant, native GCU ops) with portable
  fallbacks;
- **`GCUGraph`** registered onto `tp.accelerator.Graph(device="gcu")`;
- non-throwing **VMM capability probe** registered onto `tensorplay.nn.cache`
  (automatically selecting `SlabPagedCache` when VMM paging is absent);
- **`"gcu"` serve backend** registered onto `tensorplay.serve.GraphRuntime`
  (`backend="auto"`).

See [`benchmarks/bench_mega_ops_bringup.py`](benchmarks/bench_mega_ops_bringup.py)
for reproducible GCU400 Layer 0 verification and `tp_observability` evidence
logging.

The native sources ship inside the wheel and are compiled against the
installed TopsRider SDK the first time the backend is loaded, then cached
under `~/.cache/tensorplay_extensions`.

## Installation

### Requirements

- an Enflame GCU card with the **TopsRider SDK** installed (runtime, operator
  library and ECCL)
- TensorPlay installed in the same environment (`pip install tensorplay`)

### Environment variables

```bash
export TOPSRIDER_HOME=/usr/local/tops   # TopsRider install path
export LD_LIBRARY_PATH=$TOPSRIDER_HOME/lib:$LD_LIBRARY_PATH
```

`TP_GCU_HOME` overrides `TOPSRIDER_HOME`.

### Install the package

```bash
git clone https://github.com/ohtensorplay/tensorplay-gcu.git
cd tensorplay-gcu
pip install .            # or: pip install -e .
```

`import tensorplay` auto-loads the backend through the `tensorplay.backends`
entry point when the SDK is present. You can also load it explicitly:

```python
import tensorplay_gcu
tensorplay_gcu.load()
```

### Verify

```python
import tensorplay as tp
import tensorplay_gcu

tensorplay_gcu.load()
a = tp.randn(2, 3, device="gcu")
print(a.abs().sum().cpu().item())   # needs a GCU
```

## Quick start

```python
import tensorplay as tp
import tensorplay_gcu

tensorplay_gcu.load()
tp.manual_seed(0)

x = tp.randn(256, 256, device="gcu")
w = tp.randn(256, 256, device="gcu")

y = x @ w                # native matrix product
z = y.relu().softmax(-1) # activations and reductions
loss = z.sum()
loss.backward()          # autograd works through the backend

print(z.cpu().shape, float(loss.cpu()))
```

## Supported operations

The backend implements the hot paths natively on the device:

| Area | Operators |
| --- | --- |
| Memory | `empty`, `*_like`, `copy_` (host/device, casts, broadcasting), `fill_`, `zero_`, `clone`, `contiguous`, `item` |
| Binary | `add`/`sub`/`mul`/`div` and `addcmul` with broadcasting, in-place and scalar forms |
| Unary | `exp`, `log`, `sqrt`, `rsqrt`, `neg`, `abs`, `relu`, `sigmoid`, `tanh`, `silu`, `gelu`, trigonometric and error functions, and their backward kernels |
| Blas | `mm`, `addmm`, `bmm`, `matmul`, `linear` |
| Reduce | `sum`, `mean`, `max`, `min`, `prod`, `var`/`std`, `softmax`/`log_softmax` with backward |
| Neural network | convolutions (1D/2D/3D, transposed, dilated, grouped), pooling, normalization (`layer_norm`, `group_norm`), embedding, dropout, losses, scaled dot-product attention and fused AdamW |
| Indexing and shape | indexing, `scatter`/`gather`, `where`, triangular helpers, `eye`/`linspace` and broadcast shape operators |
| Random | `rand`, `randn`, `randint`, `randperm`, `bernoulli`, `uniform_`, `normal_`, `random_` and generator variants |
| Distributed | `all_reduce`, `broadcast`, `all_gather`, `barrier` on the `eccl` backend |
| Profiling | per-operation device time and kernel-level records through the profiler hooks |

Everything else runs on the host through
`cpu_fallback::register_host_fallbacks`, so **every model runs**; data types
the device does not support also take the host path.

## Custom operators

The backend exposes the GCU slot to TensorPlay's custom-operator layer, so a
new operation can be declared once and given a device kernel without touching
the framework:

```python
import tensorplay as tp
import tensorplay_gcu
from tensorplay_gcu import library

tensorplay_gcu.load()

@library.custom_op("acme::scaled_relu", mutates_args=())
def scaled_relu(x: tp.Tensor, scale: float) -> tp.Tensor:
    return (x * scale).relu()          # portable reference body

@library.register_kernel("acme::scaled_relu")   # defaults to the GCU slot
def _scaled_relu_gcu(x, scale):
    return (x * scale).relu()          # device kernel

@library.register_fake("acme::scaled_relu")
def _scaled_relu_meta(x, scale):
    return x.new_empty(x.shape)
```

`library` also covers `register_autograd`, `register_vmap`,
`register_autocast` and `opcheck`; `register_kernel` accepts `"gcu"`,
`"privateuseone"` and `"PrivateUse1"`.

Native kernels are built against the same TopsRider stack as the backend:

```python
from tensorplay_gcu import native

lib = native.load("acme_gcu_ops", ["csrc/acme_scale.cpp"])
kernel = native.function(
    lib, "acme_scale_f32",
    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_float],
)
```

`native.load` adds the vendor include paths, `-ltopsrt`/`-ltopsaten`, the
rpath and a per-source depfile cache: editing one header recompiles only the
translation units that include it. `native.load_inline` takes the source text
directly, and `GCUExtension` + `BuildExtension` provide the `setup.py` path
over the same build logic. The shipped
[`tp_gcu_custom_op.h`](tensorplay_gcu/include/tp_gcu_custom_op.h) provides
`TP_GCU_LIBRARY_IMPL(NAME)` for dispatcher registration. Prebuilt custom-op
libraries can be loaded at startup from `TENSORPLAY_GCU_CUSTOM_OPS`
(`:`-separated files or directories).

See [docs/custom-operators.md](docs/custom-operators.md) for the full guide.
A complete fused example is in
[`examples/custom_ops`](examples/custom_ops/rmsnorm.py), and
[`benchmarks/custom_ops.py`](benchmarks/custom_ops.py) reports custom-op
dispatch cost and fused throughput.

## Distributed (ECCL)

`dist.init_process_group("eccl")` selects a process group that runs the
collectives over Enflame **ECCL** on GCU tensors. The backend registers itself
when the extension loads, so no extra import or environment variable is
needed:

```python
import tensorplay as tp
import tensorplay_gcu

tensorplay_gcu.load()
import tensorplay.distributed as dist

dist.init_process_group("eccl", init_method="env://")
x = tp.ones(4, device="gcu") * dist.get_rank()
dist.all_reduce(x, op=dist.ReduceOp.SUM)
dist.destroy_process_group()
```

Launch one process per card with the usual `RANK` / `WORLD_SIZE` /
`MASTER_ADDR` / `MASTER_PORT` variables. A store-backed group bootstraps a
real communicator: rank 0 publishes the unique id and every rank joins with
its own device index. The collective library is loaded at run time from
`libeccl.so` (override the name with `TP_GCU_ECCL_LIB`).

## Profiling

```python
from tensorplay.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]) as prof:
    train_step()
print(prof.key_averages().table(sort_by="device_time_total", row_limit=10))
prof.export_chrome_trace("gcu-step.json")
```

Each operation gets its GCU time from an event pair recorded around it on the
device's stream. `tensorplay_gcu.gcu.profiler` re-exports the core profiling
surface (`profile`, `schedule`, `supported_activities`,
`tensorboard_trace_handler`, `record_function`, `ProfilerActivity`,
`DeviceType`) and adds a device-aware session helper plus a streaming
observer that finalizes a chrome trace on stop.

## Versioning and compatibility

`tensorplay-gcu` is versioned independently of TensorPlay (semver, see
`pyproject.toml`). It targets the out-of-tree device slot TensorPlay
reserves for accelerators, so the two projects move at their own pace:

| Component | Version / branch |
| --- | --- |
| `tensorplay-gcu` | `0.1.0` (this repository, `main`) |
| TensorPlay | any release that ships the `PrivateUse1` slot (`pip install tensorplay`) |
| TopsRider SDK | the stack installed on the target machine (runtime, operator library, ECCL) |
| Tested hardware | Enflame GCU |

The native sources are compiled against the installed SDK on first load and
cached under `~/.cache/tensorplay_extensions`, so a `pip install -U
tensorplay-gcu` picks up new kernels without rebuilding TensorPlay.

## Development

The test suite compares the backend against the host and runs without an
accelerator:

```bash
pip install pytest
pytest tests
```

How the out-of-tree slot works is documented in [Adding a device backend] in
the TensorPlay repository.

## License

[Apache License 2.0](LICENSE).

*Enflame and the Enflame logo are trademarks of Enflame Technology Co., Ltd.
This project is not affiliated with or endorsed by Enflame.*

[TensorPlay]: https://github.com/bluemoon-o2/TensorPlay
[Adding a device backend]: https://github.com/bluemoon-o2/TensorPlay/blob/main/docs/source/notes/backends.md
