"""Boundary handling must affect start selection, including parallel fits and retries."""

from pathlib import Path

import pandas as pd
import pytest

import divergede


def _example():
    directory = Path(__file__).resolve().parents[1] / "data/simulated/gene_detection"
    counts = pd.read_csv(
        directory / "counts.csv", index_col="cell_id", usecols=["cell_id", "gene_0152"]
    )
    cells = pd.read_csv(directory / "cell_metadata.csv", index_col="cell_id").rename(
        columns={"branch1_probability": "P_A", "branch2_probability": "P_B"}
    )
    return counts, cells


@pytest.mark.parametrize("policy", [None, True, "wrong"])
def test_invalid_boundary_policy(policy):
    with pytest.raises(ValueError, match="boundary_policy"):
        divergede.fit(None, None, None, boundary_policy=policy)


def test_legacy_policy_requires_constant_dispersion():
    with pytest.raises(ValueError, match="requires r='constant'"):
        divergede.fit(None, None, None, r="shared_time_varying", boundary_policy="legacy")


def test_legacy_selects_interior_start_before_ranking(tmp_path):
    counts, cells = _example()
    options = dict(n_jobs=1, verbose=0)
    default = divergede.fit_from_cells(counts, cells, **options)
    explicit = divergede.fit_from_cells(counts, cells, boundary_policy="allow", **options)
    pd.testing.assert_frame_equal(default.summary, explicit.summary)
    assert default.settings["boundary_policy"] == "allow"
    assert default.fits["gene_0152"].delta1 == pytest.approx(5.0, abs=1e-6)

    archived = divergede.fit_from_cells(counts, cells, boundary_policy="legacy", **options)
    parallel = divergede.fit_from_cells(
        counts, cells, boundary_policy="legacy", n_jobs=2, verbose=0
    )
    pd.testing.assert_frame_equal(archived.summary, parallel.summary, rtol=1e-5, atol=1e-6)
    row = archived.summary.iloc[0]
    assert row.converged
    assert row.tau == pytest.approx(0.66564, abs=0.001)
    assert row.delta_bic == pytest.approx(12.2212, abs=0.01)
    assert row.mean_posttau_log2fc > 1
    assert default.summary.mean_posttau_log2fc.item() < 1
    assert archived.common_terminal == default.common_terminal
    path = tmp_path / "legacy.joblib"
    archived.save(path)
    assert divergede.load_result(path).settings["boundary_policy"] == "legacy"


@pytest.mark.parametrize("stored_policy", [None, "legacy"])
def test_refit_uses_saved_policy_and_supports_older_settings(stored_policy):
    counts, cells = _example()
    result = divergede.fit_from_cells(counts, cells, n_jobs=1, verbose=0)
    result.settings["fit_statuses"]["gene_0152"] = "max_iter"
    if stored_policy is None:
        result.settings.pop("boundary_policy")
    else:
        result.settings["boundary_policy"] = stored_policy
    retried = divergede.refit_failed(result, verbose=0)
    assert retried.summary.converged.item()
    assert retried.diagnostics.refit_attempts.item() == 1
    assert (retried.summary.tau.item() < 0.8) == (stored_policy == "legacy")
    assert result.diagnostics.refit_attempts.item() == 0
