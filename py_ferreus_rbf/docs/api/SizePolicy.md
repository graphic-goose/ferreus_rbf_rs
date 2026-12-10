# SizePolicy

::: ferreus_rbf.config.SizePolicy

Use `SizePolicy.Auto` to calculate a size when building the tree,
or `SizePolicy.Fixed(n)` to retain an explicit positive limit.

```python
from ferreus_rbf.config import FmmCompressionType, FmmParams, SizePolicy

fmm = FmmParams(
    accuracy=None,
    max_points_per_cell=SizePolicy.Fixed(512),
    compression_type=FmmCompressionType.ACA,
    eval_chunk_size=1024,
)
```
