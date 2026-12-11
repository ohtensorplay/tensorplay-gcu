# Security policy

## Supported versions

Only the latest release receives fixes. The backend tracks TensorPlay and the
TopsRider SDK independently, so a fix is published as a new version rather than
backported.

| Version | Supported |
| --- | --- |
| 0.1.x | yes |

## Reporting a vulnerability

Use GitHub's private advisory channel:
<https://github.com/ohtensorplay/tensorplay-gcu/security/advisories/new>.
Please do not open a public issue first — a memory-safety report is a working
exploit until it is fixed.

Include the version, the card and TopsRider version, and the smallest
reproduction you have. Reports are acknowledged within a week; the fix and an
advisory follow, and you are credited unless you ask otherwise.

## What is in scope

- the native half under `tensorplay_gcu/csrc/`: bounds, device-memory lifetime,
  stream ordering, and the caching allocator;
- the fused LLM operators under `tensorplay_gcu/gcu/efficient/`, which write
  device memory directly;
- the profiler and graph-capture paths under `tensorplay_gcu/`.

## What is not in scope

- TopsRider, the driver, the operator library, and ECCL themselves — report
  those to Enflame;
- vulnerabilities in TensorPlay itself — report them to that project;
- a wrong result that only appears with inputs outside the dtypes and layouts
  the README lists as supported (that is a bug, not a vulnerability; open an
  issue).
