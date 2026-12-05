<p align="center">
  <img src="docs/enflame.png" alt="Enflame" width="300">
</p>

# TensorPlay GCU backend

`tensorplay-gcu` is a complete device backend for the Enflame GCU accelerator.
It occupies the out-of-tree device slot of TensorPlay and names that device
`gcu`, so the same model code runs on the host and on GCU hardware:

```python
import tensorplay as tp
import tensorplay_gcu

x = tp.randn(64, 64, device="gcu")
y = (x @ x).relu().sum()
y.backward()
```

The native half is compiled the first time the package is imported. It is
built against the installed GCU software stack (runtime, operator library and
collective library) and cached under `~/.cache/tensorplay_extensions`.

## What the backend provides

| Layer | Implementation |
| --- | --- |
| Device | `gcu` device name, device count, current device, device guard, synchronization, peer access |
| Memory | Caching allocator with per-device pools, large-allocation bypass, pinned host memory, memory statistics and snapshot |
| Execution | Streams, events, cross-stream dependencies, graph capture and replay, wrap-on-host-function |
| Operators | Native kernels for factories, copies/casts/fills, elementwise, reductions, normalization, attention, random and matrix products; generic host fallback for everything else |
| Random | Per-device generators with seeding, state snapshots and uniform/normal/bernoulli/randperm kernels |
| Autograd | Derivatives are registered for the device slot, so `backward()` flows through the backend kernels |
| AMP | Autocast policy and loss scaling under `tp.autocast("gcu")` |
| Profiling | Device timer hooks and kernel-level activity hooks feeding `tensorplay.profiler`, exported in chrome traces and kernel tables |
| Distributed | ECCL process group with collectives and point-to-point operations, registered under the `eccl` backend name |
| Compiler | Graph-capture helpers and an inductor-style backend hook for captured regions |
| Migration | `transfer_to_gcu` rewrites accelerator-placement calls in existing programs to the `gcu` device |

## Install

```bash
pip install -e .
```

`tensorplay` is the only required dependency. Building the native part needs
the GCU Software Development Kit: set `TOPSRIDER_HOME` (default
`/usr/local/tops`) so that `include/`, `lib/` and the runtime are discoverable.
With no SDK present the package builds a host-side implementation of the same
interfaces; device detection then reports no hardware unless
`TP_GCU_FORCE_AVAILABLE=1` is set. This makes the full Python and dispatcher
path testable on a machine without an accelerator.

## Configuration

| Variable | Meaning |
| --- | --- |
| `TOPSRIDER_HOME` | Root of the vendor SDK |
| `TP_GCU_HOME` | Override for the SDK root |
| `TP_GCU_ARCH` | Target architecture of the operator library |
| `TP_GCU_FORCE_AVAILABLE` | Treat the device as present (for tests without hardware) |
| `TP_GCU_MAX_JOBS` | Parallel native build jobs |
| `TP_GCU_OP_DEBUG` | Dump dispatched operator names and statistics |
| `TENSORPLAY_EXTENSIONS_DIR` | Cache directory for compiled libraries |
| `TENSORPLAY_DEVICE_BACKEND_AUTOLOAD` | Set to `0` to skip loading on `import tensorplay` |

## Profiling

```python
from tensorplay.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]) as p:
    train_step()
print(p.key_averages().table(sort_by="device_time_total"))
p.export_chrome_trace("gcu-step.json")
```

The backend registers both a timer (an event pair around each dispatched
operation) and an activity collector (kernels, copies and fills with a
correlation id that joins each record to the operation that launched it).
`tensorplay_gcu.profiler` re-exports the core profiling surface (`profile`,
`schedule`, `supported_activities`, `tensorboard_trace_handler`,
`record_function`, `ProfilerActivity`, `DeviceType`) and adds a device-aware
session helper plus a streaming observer:

```python
from tensorplay_gcu.gcu.profiler import ExecutionTraceObserver

observer = ExecutionTraceObserver().register_callback("step.json")
observer.start()
train_step()
observer.stop()          # writes step.json
```

## Distributed

```python
import tensorplay.distributed as dist
import tensorplay_gcu          # registers the "eccl" backend on import
dist.init_process_group("eccl", rank=rank, world_size=world_size)
```

A store-backed group bootstraps a communicator: rank 0 publishes the unique id
and every rank joins with its own device index. The collective library is
loaded at run time from `libeccl.so` (override the name with
`TP_GCU_ECCL_LIB`); when it is absent, groups keep the local transport that
reduces registered device buffers.

## Testing

The suite runs against the host adapters, so it needs no accelerator:

```bash
TP_GCU_FORCE_AVAILABLE=1 TP_GCU_DEVICE_COUNT=4 PYTHONPATH=. pytest -q
```

`TP_GCU_DEVICE_COUNT` (or `TP_GCU_VISIBLE_DEVICES`) decides how many devices
the host adapter exposes; the multi-card tests use four.

With a TopsRider stack present, `TP_GCU_HOME` selects the SDK and the same
suite runs on the device without the host adapters. On a single-device machine
the multi-card cases are skipped; the remaining 50 tests pass.

## Repository layout

```
tensorplay_gcu/
  __init__.py        package entry point, autoload, device naming
  _build.py          cached native build
  runtime.py         device management backing tp.gcu
  transfer_to_gcu.py source rewriting for accelerator placement
  distributed/       ECCL process-group registration and collectives
  gcu/               the tp.gcu namespace
    __init__.py      re-exports runtime, streams, graphs and generators
    streams.py       Stream / Event API
    memory.py        memory statistics, snapshot and cache control
    random.py        per-device generators and seeding
    graphs.py        graph capture and replay
    profiler/        profiling helpers
    amp/             autocast and grad scaler
    inductor/        captured-region backend hook
    efficient/       fused operator helpers
    autograd/        autograd profiling helpers
  csrc/
    gcu/             device runtime, caching allocators, streams, events,
                     graphs, hooks, generators
    ops/aot_ops/    native kernels (factories, elementwise, reductions,
                     BLAS, normalization, attention, random, fused AdamW)
    distributed/     ECCL process group
    profiler/        timer and activity hooks
    python/          C entry points used through ctypes
tests/               device, operator, multi-card, random, profiler,
                     graph/stream and ecosystem tests
third_party/         vendored GCU backend reference tree
```

