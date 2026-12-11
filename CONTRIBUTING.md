# Contributing to tensorplay-gcu

Thanks for helping! This backend is small and deliberately follows the
patterns of the TensorPlay out-of-tree device slot. Please keep changes in the
same style so the whole file stays readable in one pass.

## Development setup

You need a machine with:

- an Enflame GCU card and the **TopsRider SDK** installed;
- TensorPlay installed (`pip install tensorplay`) or a checkout on
  `PYTHONPATH`;
- Python 3.11+ and `pytest`.

```bash
pip install -e .
pytest tests
```

The suite compares every kernel against the same computation on the host. The
native half falls back to host adapters when the vendor stack is absent, so the
structure and Python-level contracts run anywhere; the numeric legs that need
a card skip themselves when no device is present.

## Adding or changing a kernel

- Host wiring lives in `tensorplay_gcu/csrc/`, grouped by area.
- The fused LLM operators live in `tensorplay_gcu/gcu/efficient/`; the
  runtime, streams, graphs and profiler live next to them under
  `tensorplay_gcu/gcu/`.
- Cast a kernel to its exact signature from
  `tensorplay/ops/KernelSignatures.h` (`sig::add__Tensor`, ...) so a mismatch is
  a compile error, not undefined behaviour.
- Follow the host kernels' conventions exactly (statistics shapes and dtypes,
  mask dtypes, which total a reduction reports) so a forward on the device pairs
  with a backward on either side.
- If the device kernel does not cover an input (shape, dtype, stride), fall back
  to the host path instead of guessing.
- Add a case to the matching `tests/test_*.py` that checks the device result
  against the host.
- Keep comments neutral: describe this project's semantics, not the reference
  implementation.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/): `type: subject`
with `fix(scope)` / `feat(scope)` carrying a scope (`kernels`, `autograd`,
`compiler`, `cuda`, `build`, `docs`, `frontend`, `distributed`). Keep the
subject under 100 characters.

## Reporting issues

Include:

- the GCU card, driver and TopsRider version;
- the TensorPlay and `tensorplay-gcu` versions;
- a minimal reproducer;
- the output of `tp.gcu.memory_stats()` if the problem is memory related.
