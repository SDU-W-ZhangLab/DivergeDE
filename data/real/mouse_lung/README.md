# Mouse lung data

## Source

This subset of the Treutlein et al. (2014) mouse distal lung dataset (GSE52583)
contains 182 cells and the 218 features in the Monocle 2 lung example panel.
The cells span E14.5 (44), E16.5 (27), E18.5 (65), and adulthood (46).

## Files

- `expression.csv`: integer fragment counts, with cells as rows and genes as columns.
- `cell_type.csv`: source cell-type labels, as recorded in the analysis input.
- `pseudotime.csv`: original Palantir pseudotime in [0, 1].
- `branch_probabilities.csv`: Palantir probabilities for the AT1 and AT2 branches.
- `cell_metadata.csv`: public sequencing run accession, sampling stage (`Time`),
  analysis group (`State_name`), and full-transcriptome normalization factor (`size_factor_full`).
- `gene_metadata.csv`: analysis gene names, original symbols, Ensembl identifiers, and
  reference lineage. The panel includes 31 AT1 and 31 AT2 reference markers from
  Supplementary Data 4 of the original study. Empty lineage entries indicate genes
  outside that reference set.

## Processing

Public reads were re-quantified with Subjunc and featureCounts against mouse
GRCm38, Ensembl release 75. Two bulk controls and one no-cell control
(SRR1033873, SRR1033874 and SRR1033935) were excluded. Size factors use the
full-transcriptome cell total divided by the cohort median. The all-zero
`Qk` feature is retained. `Qk_1` identifies a separate Ensembl feature with
the same original symbol.

Palantir used 11 principal components, 20 neighbors, seven diffusion dimensions
and seed 42. For percentile alignment, the E14.5 and E16.5 cells form the
shared group. The later cells were assigned to the branch with the higher
fate probability (55 AT1 and 56 AT2). Rank alignment uses these groups for
time scaling and retains the soft probabilities in the expression likelihood.

From the repository root, the following code reproduces the rank-aligned fit:

```python
from pathlib import Path
import pandas as pd
import divergede

data = Path("data/real/mouse_lung")
def read_cells(filename):
    return pd.read_csv(data / filename, index_col="cell_id", float_precision="round_trip")

counts = read_cells("expression.csv")
cells = read_cells("cell_metadata.csv").join(read_cells("pseudotime.csv"))
cells = cells.join(read_cells("branch_probabilities.csv").add_prefix("P_"))
result = divergede.fit_from_cells(counts, cells, time_mode="rank", r="shared_time_varying")
```

## References

- Treutlein B. et al. *Reconstructing lineage hierarchies of the distal lung epithelium using single-cell RNA-seq.* Nature 509, 371–375 (2014). [Article](https://doi.org/10.1038/nature13173).
- [GEO GSE52583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE52583) and [SRA SRP033209](https://www.ncbi.nlm.nih.gov/sra/?term=SRP033209).
