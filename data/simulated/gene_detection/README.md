# Branch-divergent gene detection

This baseline dataset contains 500 cells and 1,000 simulated genes, including
300 structurally divergent genes. The paper evaluates detection against the
200 genes with a true mean absolute post-onset log2 fold change of at least 1.

Panels A and B use the baseline dataset for detection and ROC analysis. Panel C
evaluates AUROC after adding Gaussian noise on the `log1p` count scale.
