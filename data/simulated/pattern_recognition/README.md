# Expression pattern recognition

Panel H reports recognition across 50 independent simulations. Each simulation
contains 500 cells and 480 genes, with 60 genes per expression pattern. The
60 genes in each pattern are balanced across three effect levels.

The three CSV files contain the first simulation (seed 4078753863).
Panel H pools all 50 simulations and uses simulations as the resampling unit
for its 95% bootstrap intervals. See the [v2 figure data release](https://github.com/SDU-W-ZhangLab/DivergeDE/releases/tag/paper-figure-data-v2)
for the 50 replicate-level results and `data/pattern_seeds.csv`.

Use `panel_h_seed` for the 480-gene simulation (master seed 2026100803).
The separate 160-gene sensitivity experiment used
`standardized_sensitivity_seed`, starting with 1833597355.
The bootstrap seed for the intervals in panel H was 2026100804.
