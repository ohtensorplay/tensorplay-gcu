# Operations

The hot paths run natively on the card:

| Area | Operators |
| --- | --- |
| Memory | `empty`, `*_like`, `copy_` (host/device, casts, broadcasting), `fill_`, `zero_`, `clone`, `contiguous`, `item` |
| Binary | `add`/`sub`/`mul`/`div` and `addcmul` with broadcasting, in-place and scalar forms |
| Unary | `exp`, `log`, `sqrt`, `rsqrt`, `neg`, `abs`, `relu`, `sigmoid`, `tanh`, `silu`, `gelu`, trigonometric and error functions, and their backward kernels |
| Blas | `mm`, `addmm`, `bmm`, `matmul`, `linear` |
| Reduce | `sum`, `mean`, `max`, `min`, `prod`, `var`/`std`, `softmax`/`log_softmax` with backward |
| Neural network | convolutions (1D/2D/3D, transposed, dilated, grouped), pooling, normalization (`layer_norm`, `group_norm`), embedding, dropout, losses, scaled dot-product attention, fused AdamW |
| Indexing and shape | indexing, `scatter`/`gather`, `where`, triangular helpers, `eye`/`linspace`, broadcast shape operators |
| Random | `rand`, `randn`, `randint`, `randperm`, `bernoulli`, `uniform_`, `normal_`, `random_` and generator variants |
| Distributed | `all_reduce`, `broadcast`, `all_gather`, `barrier` on the `eccl` backend |
| Profiling | per-operation device time and kernel-level records through the profiler hooks |

Everything else runs on the host through
`cpu_fallback::register_host_fallbacks`, so a model does not have to wait for
kernel coverage to run. Dtypes the device does not compute in take the host
path as well.

## Counting the fallbacks

Which operators still leave the device is countable, which is how the
remaining gaps are found on a machine:

```python
import tensorplay_gcu

tensorplay_gcu.load()
tensorplay_gcu.set_host_call_counting()
tensorplay_gcu.reset_host_call_counts()
run_your_model()
for name, count in tensorplay_gcu.host_call_counts():
    print(f"{name:40s} {count}")
```

Each entry is an operator with no native kernel yet, ordered by how often it
was called.

## Profiling

```python
from tensorplay.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]) as prof:
    train_step()
print(prof.key_averages().table(sort_by="device_time_total", row_limit=10))
prof.export_chrome_trace("gcu-step.json")
```

Each operation gets its GCU time from an event pair recorded around it on the
device stream. `tensorplay_gcu.gcu.profiler` re-exports the core profiling
surface (`profile`, `schedule`, `supported_activities`,
`tensorboard_trace_handler`, `record_function`, `ProfilerActivity`,
`DeviceType`) and adds a device-aware session helper plus a streaming observer
that finalizes a Chrome trace on stop.
