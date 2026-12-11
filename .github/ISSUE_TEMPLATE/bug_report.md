---
name: Bug report
about: Something does not work as expected on the GCU backend
title: ""
labels: bug
assignees: ""
---

## Environment

- Enflame GCU card and driver version
- TopsRider SDK version
- TensorPlay version (`python -c "import tensorplay; print(tensorplay.__version__)"`)
- `tensorplay-gcu` version or commit
- OS / Python version

## Reproducer

```python
import tensorplay as tp
import tensorplay_gcu
tensorplay_gcu.load()
# ... minimal code ...
```

## Expected behavior

## Actual behavior

## Notes
