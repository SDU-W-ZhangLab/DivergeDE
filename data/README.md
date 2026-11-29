# Data

The paper's simulation figure has three benchmark entries:

| Benchmark | Panels | Repository contents |
| --- | --- | --- |
| [Branch-divergent gene detection](simulated/gene_detection) | A–C | Base simulated dataset |
| [Divergence-onset estimation](simulated/onset_estimation) | D–F | Representative simulated dataset |
| [Expression pattern recognition](simulated/pattern_recognition) | H | Benchmark description |

The two example datasets are available in the source repository. Each contains:

- `counts.csv`: cells by genes, with original integer counts.
- `cell_metadata.csv`: pseudotime, size factor, and two soft branch probabilities.
- `gene_truth.csv`: simulated gene-level parameters and DE truth.

The [real data directory](real/README.md) contains the mouse bone marrow and
mouse lung datasets. Each has a README describing its source and processing.

