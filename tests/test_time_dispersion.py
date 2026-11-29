import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp
from scipy.stats import nbinom

import divergede
from divergede._model import branch_log_weights, branch_means, evaluate_basis
from divergede._validation import prepare_data


def test_metadata_shorthand_reproduces_explicit_fit_with_reordered_metadata():
    t = np.tile(np.linspace(0, 1, 24), 2)
    probability = np.repeat([.9, .1], 24)
    cells = pd.DataFrame({"pseudotime_native": t, "pseudotime": 1-t,
                          "P_A": probability, "P_B": 1-probability,
                          "State_name": np.where(t < .2, "Shared", np.where(probability>.5,"A","B")),
                          "size_factor_full": 1+t})
    counts = pd.DataFrame({"g": np.random.default_rng(7).poisson(2 + 10*t*probability)})
    opts = dict(time_mode="rank", n_jobs=1, verbose=0)
    explicit = divergede.fit(counts,t,cells[["P_A","P_B"]],branch_names=["A","B"],
                             size_factors=cells.size_factor_full,cell_types=cells.State_name,
                             early_types=["Shared"],**opts)
    simple = divergede.fit_from_cells(counts,cells.iloc[::-1],**opts)
    pd.testing.assert_frame_equal(simple.summary,explicit.summary)
    assert simple.branch_names == ("A","B")
    np.testing.assert_array_equal(simple.pseudotime,explicit.pseudotime)
    with pytest.raises(ValueError,match="two distinct branch names"):
        divergede.fit_from_cells(counts,cells.assign(P_extra=.1))


def test_rank_alignment_by_annotation_matches_explicit_mask():
    index = list("abcdefgh")
    counts = pd.DataFrame({"g": np.ones(8)}, index=index)
    time = np.array([0, .1, .3, .3, .5, .4, .7, 1.])
    probs = np.array([[.5,.5]] * 2 + [[.8,.2]] * 3 + [[.2,.8]] * 3)
    types = pd.Series(["BP", "Early"] + ["Late"] * 6, index=index)
    args = (counts, time, probs, None, None, None)
    labels = prepare_data(*args, time_mode="rank", cell_types=types.iloc[::-1], early_types=["BP","Early"])
    mask = prepare_data(*args, time_mode="rank", early_mask=types.ne("Late"))
    np.testing.assert_allclose(labels.pseudotime,[0,1/7,2/7,2/7,1,2/7,4.5/7,1])
    np.testing.assert_array_equal(labels.pseudotime, mask.pseudotime)
    np.testing.assert_array_equal(labels.original_pseudotime, time)
    np.testing.assert_allclose(labels.probabilities, probs)
    with pytest.raises(ValueError, match="requires early"):
        prepare_data(*args, time_mode="rank")
    with pytest.raises(ValueError, match="unique maximum"):
        prepare_data(*args, time_mode="rank", early_mask=[True]+[False]*7)
    named = pd.Series(["Early"]*2 + ["A"]*3 + ["B"]*3, index=index)
    tied = prepare_data(counts, time, np.full((8,2),.5), None, ["A","B"], None,
                        time_mode="rank",cell_types=named,early_types="Early")
    np.testing.assert_array_equal(labels.pseudotime, tied.pseudotime)
    assert tied.fit_mask.all()


def test_shared_dispersion_persistence_and_likelihood(tmp_path):
    t = np.tile(np.linspace(0,1,32),2)
    p = np.repeat([[.8,.2],[.2,.8]],32,axis=0)
    counts = pd.DataFrame({"g":np.random.default_rng(10).poisson(2+t*12*p[:,0]), "zero":0})
    with pytest.warns(RuntimeWarning):
        result = divergede.fit(counts,t,p,r="shared_time_varying",n_jobs=1,verbose=0)
    result.save(tmp_path/"saved.joblib")
    result = divergede.load_result(tmp_path/"saved.joblib")
    row = result.summary.set_index("gene").loc["g"]
    fit = result.fits["g"]
    assert row.converged and row.r_null == row.r_alternative
    assert -5 <= fit.log_r_slope == row.log_r_slope <= 5
    r = np.clip(row.r_null*np.exp(row.log_r_slope*(t-.5)),1e-4,1e6)
    mu = np.exp(np.clip(evaluate_basis(t,fit.basis_spec)@fit.beta,-30,30))
    _, a, b = branch_means(mu,t,fit.tau,fit.delta1,fit.delta2,result.settings["kappa"])
    terms = nbinom.logpmf(counts.g.to_numpy(),r,r/(r+np.maximum([a,b],1e-9)))
    ll = logsumexp(terms+np.array(branch_log_weights(t,fit.tau,p)),axis=0).sum()
    np.testing.assert_allclose(ll,row.loglik_alternative,atol=1e-6)
    assert np.isnan(result.summary.set_index("gene").at["zero","log_r_slope"])
    with pytest.raises(ValueError, match="r must"):
        divergede.fit(counts,t,p,r="invalid")


def test_shared_refit_reuses_dispersion_and_rank_coordinates():
    t=np.tile(np.linspace(0,1,26),2)
    p=np.repeat([[.9,.1],[.1,.9]],26,axis=0)
    y=np.random.default_rng(7).poisson(3+10*t*p[:,0])[:,None]
    with pytest.warns(RuntimeWarning):
        short=divergede.fit(y,t,p,time_mode="rank",early_mask=t<.2,r="shared_time_varying",
                            max_iter=1,n_jobs=1,verbose=0)
    assert short.diagnostics.fit_status.item()=="max_iter"
    retried=divergede.refit_failed(short,max_iter=350,verbose=0)
    assert retried.summary.converged.item()
    assert not short.summary.converged.item()
    np.testing.assert_array_equal(retried.pseudotime,short.pseudotime)
    assert retried.summary.log_r_slope.notna().all()
