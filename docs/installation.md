# Installation

## Requirements

- an Enflame GCU card with the **TopsRider SDK** installed (runtime, operator
  library and ECCL);
- TensorPlay in the same environment (`pip install tensorplay`);
- a host C++ compiler for the first load.

## Environment

```bash
export TOPSRIDER_HOME=/usr/local/tops   # TopsRider install path
export LD_LIBRARY_PATH=$TOPSRIDER_HOME/lib:$LD_LIBRARY_PATH
```

`TP_GCU_HOME` overrides `TOPSRIDER_HOME` when the toolkit lives somewhere
else.

## Install

```bash
pip install .            # or: pip install -e .
```

The first `import tensorplay_gcu` compiles the native sources against the
installed TopsRider SDK and caches the result under
`~/.cache/tensorplay_extensions`. Later loads reuse the cached build; a
toolkit upgrade changes the cache key and triggers one rebuild.

## Verify

```python
import tensorplay as tp
import tensorplay_gcu

tensorplay_gcu.load()
a = tp.randn(2, 3, device="gcu")
print(a.abs().sum().cpu().item())
```

If the toolkit is not visible, `load()` explains what it could not find
instead of leaving the device half registered.
