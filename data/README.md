# Data

The repository contains two compact simulated datasets used by the examples.
They are not installed in the Python wheel.

Each dataset contains:

- `counts.csv`: cells by genes, with original integer counts.
- `cell_metadata.csv`: pseudotime, size factor, and two soft branch probabilities.
- `gene_truth.csv`: simulated gene-level parameters and DE truth.

The [real data directory](real/README.md) contains the mouse bone marrow and
mouse lung datasets. Each has a README describing its source and processing.

