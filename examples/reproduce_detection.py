"""Refit DivergeDE and reconstruct the simulation detection panels (A–C).

Pass the unpacked paper-figure-data-v2 directory. The other four methods
use archived per-gene ranking scores. No fit values are read for DivergeDE.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.special import expit

import divergede


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "data" / "simulated" / "gene_detection"
METHODS = ["DivergeDE", "scFates", "scMaSigPro", "BEAM", "tradeSeq endDiff"]
SIGMAS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2)


def roc(truth, scores):
    """One point per distinct score, with ties pooled and both endpoints."""
    if not scores.index.equals(truth.index) or not np.isfinite(scores).all():
        raise ValueError("Every simulated gene needs an aligned finite ranking score.")
    groups = truth.astype(int).groupby(scores).agg(["sum", "size"]).sort_index(ascending=False)
    tp = groups["sum"].cumsum().to_numpy()
    fp = groups["size"].cumsum().to_numpy() - tp
    return np.r_[0.0, fp / fp[-1]], np.r_[0.0, tp / tp[-1]]


def panel_a_effect(fit, kappa):
    """The archived plot averages the fitted contrast up to simulated time 1."""
    t = np.linspace(fit.tau, 1.0, 100)
    gate = 2.0 * np.maximum(expit(kappa * (t - fit.tau)) - 0.5, 0.0)
    values = (fit.delta1 - fit.delta2) * gate / np.log(2)
    return trapezoid(values, t) / (1.0 - fit.tau)


def reproduce(archive, output, jobs):
    counts = pd.read_csv(INPUTS / "counts.csv", index_col="cell_id")
    cells = pd.read_csv(INPUTS / "cell_metadata.csv", index_col="cell_id").loc[counts.index]
    genes = pd.read_csv(INPUTS / "gene_truth.csv", index_col="gene_id").loc[counts.columns]
    truth = genes.is_de & genes.true_abs_mean_posttau_log2fc.ge(1)
    if counts.shape != (500, 1000) or truth.sum() != 200:
        raise ValueError("Expected the 500-cell benchmark with 200 effect-qualified positives.")

    data = archive / "data"
    if output.resolve() in (data.resolve(), INPUTS.resolve()):
        raise ValueError("Use a separate output directory for regenerated tables.")
    comparators = pd.read_csv(
        data / "ranking_scores.csv",
        usecols=["sigma_log1p", "gene_id", *METHODS[1:]],
        float_precision="round_trip",
    ).set_index(["sigma_log1p", "gene_id"], verify_integrity=True)

    # The experiment uses the same standard-normal draw at every noise level.
    z = np.random.default_rng(7132).normal(size=counts.shape)
    log_counts = np.log1p(counts.to_numpy())
    curves, areas = [], []
    for sigma in SIGMAS:
        noisy = np.rint(np.expm1(np.maximum(log_counts + sigma * z, 0))).astype(np.int64)
        result = divergede.fit(
            pd.DataFrame(noisy, index=counts.index, columns=counts.columns),
            cells.pseudotime,
            cells[["branch1_probability", "branch2_probability"]],
            boundary_policy="legacy",
            n_jobs=jobs,
            verbose=0,
        )
        fit = result.summary.set_index("gene").loc[truth.index]
        valid = fit.converged & np.isfinite(fit.delta_bic)
        if not valid.any():
            raise RuntimeError(f"No converged fits at sigma={sigma}.")
        if sigma == 0:
            effects = pd.Series(
                {g: panel_a_effect(f, result.settings["kappa"]) for g, f in result.fits.items()}
            ).reindex(truth.index)
            calls = valid & fit.delta_bic.gt(10) & effects.abs().ge(1)
            tp = int((calls & truth).sum())
            fp = int((calls & ~truth).sum())
            print(f"A: TP={tp}, FP={fp}, recall={tp/truth.sum():.1%}, precision={tp/max(1, tp+fp):.1%}")
            panel = pd.DataFrame({
                "is_DE": truth.astype(int),
                "true_direction": np.sign(genes.true_delta1 - genes.true_delta2).fillna(0).astype(int),
                "converged": fit.converged,
                "delta_bic": fit.delta_bic,
                "mean_posttau_log2fc": effects,
            })

        # All non-converged genes share a score below every valid score.
        ranked = comparators.loc[sigma].loc[truth.index].copy()
        ranked["DivergeDE"] = fit.delta_bic.where(valid, fit.delta_bic[valid].min() - 1.0)
        area = {"sigma_log1p": sigma}
        for method in METHODS:
            fpr, tpr = roc(truth, ranked[method])
            area[method] = trapezoid(tpr, fpr)
            if sigma == 0:
                curves.append(pd.DataFrame({"method": method, "fpr": fpr, "tpr": tpr}))
        areas.append(area)
        print(f"sigma={sigma:.1f}  converged={valid.sum()}  AUROC={area['DivergeDE']:.8f}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    panel.to_csv(output / "detection.csv", index_label="gene_id")
    pd.concat(curves).to_csv(output / "roc.csv", index=False)
    pd.DataFrame(areas).to_csv(output / "noise_auroc.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Unpacked paper-figure-data-v2 folder")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "examples/output/reproduced_detection")
    args = parser.parse_args()
    reproduce(args.archive, args.output, args.jobs)
