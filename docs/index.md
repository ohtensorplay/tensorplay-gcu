# tensorplay-gcu

TensorPlay's Enflame GCU backend: a native, out-of-tree device backend that
fills TensorPlay's `PrivateUse1` slot for Enflame GCU cards through the
TopsRider runtime and the vendor operator library.

This manual is also published at <https://www.tensorplay.cn/docs/backends/gcu/>,
beside the core reference.

```python
import tensorplay as tp
import tensorplay_gcu            # compiles the native part on first load

x = tp.randn(64, 64, device="gcu")
y = (x @ x).relu().sum()
print(y.item())
```

## What it provides

- memory from the TopsRider runtime through a **caching allocator**;
- the hot operator families on **vendor library kernels**;
- every operator without a GCU kernel on the **host** through the generic
  fallback, so a model runs end to end from the first day;
- the device spelled `"gcu"` (`tp.ones(3, device="gcu")`).

Around the kernels the backend registers the device runtime, streams and
events, graph capture (`GCUGraph`), per-device random generators, autocast and
loss scaling, profiler hooks, the `eccl` distributed backend, the
`transfer_to_gcu` migration helper, and TensorPlay Layer 0 contracts
(`tensorplay_gcu.mega_ops`: 13 `tensorplay.ops.mega` primitives, `GCUGraph`
via `tp.accelerator.Graph`, non-throwing VMM probe with `SlabPagedCache`
fallback, and `"gcu"` backend for `tensorplay.serve.GraphRuntime`).

The native sources ship inside the wheel and are compiled against the
installed TopsRider SDK the first time the backend loads, then cached under
`~/.cache/tensorplay_extensions`.

## Quick start

```python
import tensorplay as tp
import tensorplay_gcu

tensorplay_gcu.load()
tp.manual_seed(0)

x = tp.randn(256, 256, device="gcu")
w = tp.randn(256, 256, device="gcu")

y = x @ w
z = y.relu().softmax(-1)
loss = z.sum()
loss.backward()

print(z.cpu().shape, float(loss.cpu()))
```

## Where to go next

- [Installation](installation.md) — TopsRider, environment, verification
- [Operations](operations.md) — what runs on the card, what falls back
- [Custom operators](custom-operators.md) — `library`, `native`, and TopsRider extensions
- [Distributed](distributed.md) — `eccl` collectives

Source, issues and releases live at
[ohtensorplay/tensorplay-gcu](https://github.com/ohtensorplay/tensorplay-gcu).
