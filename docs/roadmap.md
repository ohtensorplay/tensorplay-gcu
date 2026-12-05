# GCU backend roadmap

This document tracks how far the backend has come and what still depends on
real hardware or the vendor software stack.

## Implemented

### Device and memory

- `gcu` device name, device count, current device, device guard.
- Device properties (`name`, `total_memory`, `major`/`minor` capability,
  multiprocessor count, threads per multiprocessor, sip count) read from the
  runtime and exposed as `get_device_properties`, `get_device_name`,
  `get_device_capability` and `get_sip_count`.
- Per-device caching allocator with small/large pools, peak statistics,
  cache release and memory snapshot.
- Pinned host allocator used for staged peer transfers.
- Peer access query/enable and cross-device copies.

### Execution

- Per-device stream tables with stream/event creation, recording, waiting,
  elapsed time and synchronization.
- Graph capture, replay and a shared pool handle.
- Operator families dispatch to the vendor operator library by default
  (elementwise, reductions, softmax, layer normalization, matrix multiply,
  batched matrix multiply, copy, cast, fill); the staged host kernels remain
  the fallback for shapes the vendor call does not cover.
- Device timer hooks and kernel activity hooks that feed
  `tensorplay.profiler` and chrome trace export.
- The core profiling surface (`profile`, `schedule`, `supported_activities`,
  `tensorboard_trace_handler`, `record_function`, `ProfilerActivity`,
  `DeviceType`) available through `tensorplay_gcu.gcu.profiler`, together with a
  device-aware session helper and a streaming execution observer that finalizes
  a chrome trace on stop.

### Operators

- Factories: `empty`, `zeros_like`, `ones_like`, `full_like`, `clone`,
  `contiguous`.
- Copies, casts and fills: `copy_`, `item`, `fill_`, `zero_`, `_to_copy`,
  `_copy_from`.
- Elementwise binary and unary families, scalar power, affine passes and
  `addcmul`.
- Reductions over all elements and single axes: sum, mean, max, min, prod.
- Normalization: softmax, log-softmax, layer norm.
- BLAS: matrix multiply and batched matrix multiply.
- Attention helper and fused AdamW update.
- Random: `rand`, `randn`, `randint`, `randperm`, `bernoulli`, `uniform_`,
  `normal_`, `random_` and generator/out variants.

### Random numbers

- One generator per device with a four-word state block.
- `manual_seed`, `manual_seed_all`, `seed`, `seed_all`, `initial_seed`.
- `get_rng_state`, `set_rng_state`, their `_all` forms and a `Generator`
  object in `tensorplay_gcu.gcu.random`.

### Ecosystem

- Autograd through the device dispatch key.
- AMP: autocast policy and `GradScaler`.
- Distributed: ECCL process group with broadcast, all-reduce (with average),
  all-gather and barrier, registered as the `eccl` backend.
- Compiler: captured-region hook and graph replay helpers.
- Migration: `transfer_to_gcu` source rewriting.

### Testing

- Device, operator, autograd, multi-card collective, random, profiler,
  graph/stream and ecosystem suites.
- All suites run on the host adapters with `TP_GCU_FORCE_AVAILABLE=1` and a
  configurable device count.

## Validated on hardware

The backend was built from source against a TopsRider stack with one GCU
device and the full suite was run on the vendor path (no host adapters):
54 passed and 10 skipped, the skipped cases being the multi-card ones. The
vendor build links the runtime, operator and collective libraries, uses the
runtime allocator, streams and events, and stages operands between device
memory and the compute kernels. A store-backed group joins a real
communicator and runs broadcast, all-reduce, all-gather and barrier on it; the
single-device machine exercises the one-rank form of that path.

## Hardware-dependent work

The following paths are wired but need more than one device or further
integration before they can be called complete:

- Multi-rank communication: the communicator bootstrap needs one process per
  device, so it can only be exercised end to end on a machine with several
  cards.
- Actual peer-access capability and device-to-device bandwidth.
- Profiler timestamps from hardware events rather than the host clock.

## Next steps

1. Run the multi-card cases on a machine with at least two GCU devices,
   including the store-backed communicator with one process per device.
2. Add more fused kernels for the operator families that currently use the
   host fallback.
3. Expand the compiler hook to cover dynamic shapes and buffer reuse.
