# Distributed (ECCL)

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
its own device index.

The collective library is loaded at run time from `libeccl.so`; override the
name with `TP_GCU_ECCL_LIB` when it is installed under a different soname.
