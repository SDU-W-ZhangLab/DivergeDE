# Mouse adipose progenitor data

## Source

This dataset contains 8,071 mouse cells and 2,851 genes from the Merrick et al.
adipose progenitor scRNA-seq data (GSE128890), reconstructed for the tradeSeq
case study. The deposited matrix contains the raw counts for this filtered
subset.

## Files

- `expression.csv`: non-negative integer counts, with cells as rows and genes as columns.
- `cell_type.csv`: marker-derived cell-state annotations used in the adipose figure.
- `pseudotime.csv`: Palantir-based branch-soft-ECDF pseudotime scaled to [0, 1].
- `branch_probabilities.csv`: normalized Palantir fate probabilities in model order,
  with B1 in `ICAM1` and B2 in `CD142_Clec11a`.

The four CSVs use the same `cell_id` index and row order. Cell-state annotations
were inferred from marker expression. The Car3+ state is an adipocyte-like proxy.

## Processing

The figure analysis adds one to every count once, including zeros, and fits
the shifted counts with size factors disabled. The common terminal range
retains 8,068 cells. The heatmap uses a separate display-only normalization
based on the total count across the 2,851 genes, divided by the median total
among the retained cells.

From the repository root, the following code fits the data with DivergeDE
0.2.0 at [commit 6ec5ef1](https://github.com/SDU-W-ZhangLab/DivergeDE/commit/6ec5ef1283653c2184fb2d2aaa109d1254b4e3bd).
The paper figure also uses post-fit classification and figure-specific plotting
data.

```python
from pathlib import Path
import pandas as pd
import divergede

data = Path("data/real/mouse_adipose")

def read_cells(filename):
    return pd.read_csv(data / filename, index_col="cell_id", float_precision="round_trip")

counts = read_cells("expression.csv")
pseudotime = read_cells("pseudotime.csv")["pseudotime"]
probabilities = read_cells("branch_probabilities.csv")
result = divergede.fit(
    counts + 1,
    pseudotime,
    probabilities[["ICAM1", "CD142_Clec11a"]],
    branch_names=("ICAM1", "CD142_Clec11a"),
    size_factors=None,
    spline_df=5,
    kappa=12.0,
    tau_quantiles=(0.05, 0.95),
    tau_grid_size=9,
    n_starts=3,
    max_iter=100,
    likelihood_tolerance=1e-6,
    parameter_tolerance=1e-4,
)
```

## References

- Merrick D. et al. *Science* 364, eaav2501 (2019). [Article](https://doi.org/10.1126/science.aav2501).
- [GEO GSE128890](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE128890).
- Van den Berge K. et al. *Nature Communications* 11, 1201 (2020). [Article](https://doi.org/10.1038/s41467-020-14766-3).
