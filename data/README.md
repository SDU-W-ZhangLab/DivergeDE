# Data

The paper's simulation figure has three benchmark entries:

| Benchmark | Panels | Repository contents |
| --- | --- | --- |
| [Branch-divergent gene detection](simulated/gene_detection) | A–C | Base simulated dataset |
| [Divergence-onset estimation](simulated/onset_estimation) | D–F | Representative simulated dataset |
| [Expression pattern recognition](simulated/pattern_recognition) | H | First simulated replicate |

The [figure data release](https://github.com/SDU-W-ZhangLab/DivergeDE/releases/tag/paper-figure-data-v1)
provides the tables and plotting script for panels A–F and H.

Each example dataset has three CSV files.

- `counts.csv`: cells by genes, with original integer counts.
- `cell_metadata.csv`: pseudotime, size factor, and two soft branch probabilities.
- `gene_truth.csv`: simulated gene-level parameters and DE truth.

The [real data directory](real/README.md) contains the mouse bone marrow and
mouse lung datasets. Each has a README describing its source and processing.

