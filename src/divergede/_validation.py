"""Input validation and alignment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass(slots=True)
class PreparedData:
    counts: np.ndarray | sparse.spmatrix
    gene_names: list[str]
    cell_ids: np.ndarray
    pseudotime: np.ndarray
    probabilities: np.ndarray
    size_factors: np.ndarray
    size_factor_mode: str
    branch_names: tuple[str, str]
    fit_mask: np.ndarray
    common_terminal: float
    original_pseudotime: np.ndarray | None = None
    early_mask: np.ndarray | None = None


def _aligned_vector(values, index: pd.Index | None, name: str) -> np.ndarray:
    if isinstance(values, pd.Series) and index is not None:
        if values.index.has_duplicates:
            raise ValueError(f"{name} has duplicate cell identifiers.")
        values = values.reindex(index)
        if values.isna().any():
            raise ValueError(f"{name} is missing values for one or more count-matrix cells.")
    array = np.asarray(values, dtype=float).reshape(-1)
    return array


def _validate_counts(counts) -> tuple[np.ndarray | sparse.spmatrix, list[str], pd.Index | None]:
    if isinstance(counts, pd.DataFrame):
        if counts.index.has_duplicates:
            raise ValueError("counts has duplicate cell identifiers.")
        if counts.columns.has_duplicates:
            raise ValueError("counts has duplicate gene names.")
        matrix = counts.to_numpy(dtype=float)
        names = [str(column) for column in counts.columns]
        index = counts.index
    elif sparse.issparse(counts):
        matrix = counts.tocsr().astype(float)
        names = [f"gene_{index}" for index in range(matrix.shape[1])]
        index = None
    else:
        matrix = np.asarray(counts, dtype=float)
        if matrix.ndim != 2:
            raise ValueError("counts must be a two-dimensional cell-by-gene matrix.")
        names = [f"gene_{index}" for index in range(matrix.shape[1])]
        index = None
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("counts must contain at least one cell and one gene.")
    values = matrix.data if sparse.issparse(matrix) else matrix
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("counts must contain finite, non-negative values.")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError("counts must contain integer values; transformed expression is not supported.")
    return matrix, names, index


def _select_genes(
    matrix: np.ndarray | sparse.spmatrix,
    names: list[str],
    genes: Sequence[str | int] | None,
) -> tuple[np.ndarray | sparse.spmatrix, list[str]]:
    if genes is None:
        return matrix, names
    requested = list(genes)
    if not requested:
        raise ValueError("genes cannot be an empty sequence.")
    if len(set(requested)) != len(requested):
        raise ValueError("genes contains duplicates.")
    name_to_index = {name: index for index, name in enumerate(names)}
    indices: list[int] = []
    selected_names: list[str] = []
    for gene in requested:
        if isinstance(gene, (int, np.integer)):
            index = int(gene)
            if index < 0 or index >= len(names):
                raise KeyError(f"Gene index {index} is out of range.")
        else:
            key = str(gene)
            if key not in name_to_index:
                raise KeyError(f"Gene {key!r} is not present in counts.")
            index = name_to_index[key]
        indices.append(index)
        selected_names.append(names[index])
    return matrix[:, indices], selected_names


def _rank_time(t, probabilities, branch_names, cell_index, early_mask, cell_types, early_types):
    """Pool early cells, then align the ranks of the two later branches."""
    labels = None
    if early_mask is not None:
        if cell_types is not None or early_types is not None:
            raise ValueError("Supply either early_mask or cell_types with early_types.")
        mask = _aligned_vector(early_mask, cell_index, "early_mask")
        if mask.shape != t.shape or not np.isin(mask, [0, 1]).all():
            raise ValueError("early_mask must contain one boolean value per cell.")
        early = mask.astype(bool)
    else:
        if cell_types is None or early_types is None:
            raise ValueError("rank time requires early_mask or cell_types with early_types.")
        labels = pd.Series(cell_types)
        if isinstance(cell_types, pd.Series) and cell_index is not None:
            if labels.index.has_duplicates:
                raise ValueError("cell_types has duplicate cell identifiers.")
            labels = labels.reindex(cell_index)
        if len(labels) != len(t) or labels.isna().any():
            raise ValueError("cell_types requires one nonmissing label per cell.")
        early = labels.isin([early_types] if isinstance(early_types, str) else early_types).to_numpy()
    n_early = int(early.sum())
    if not 0 < n_early < len(t):
        raise ValueError("rank time requires both early and later cells.")
    terminal = probabilities.argmax(axis=1)
    unresolved = (~early) & (probabilities[:, 0] == probabilities[:, 1])
    if labels is not None:
        for j, name in enumerate(branch_names):
            annotated = (~early) & labels.eq(name).to_numpy(dtype=bool)
            terminal[annotated] = j
            unresolved[annotated] = False
    if unresolved.any():
        raise ValueError("Later cells require a matching branch label or a unique maximum branch probability.")
    aligned = np.empty_like(t)
    late_start = n_early / (len(t) - 1)
    groups = [(early, 0., (n_early - 1) / (len(t) - 1))]
    groups.extend(((~early) & (terminal == j), late_start, 1.) for j in (0, 1))
    for subset, start, end in groups:
        if start == end and subset.any():
            aligned[subset] = start
            continue
        ranks = pd.Series(t[subset]).rank(method="average").to_numpy()
        if not ranks.size or np.ptp(ranks) == 0:
            raise ValueError("Each rank interval of positive width needs two distinct pseudotimes.")
        aligned[subset] = start + (end - start) * ((ranks - ranks.min()) / np.ptp(ranks))
    terminal[early] = -1
    return aligned, early, terminal


def prepare_data(
    counts,
    pseudotime,
    branch_probabilities,
    genes,
    branch_names,
    size_factors,
    endpoint_branch_labels=None,
    *, time_mode="raw", early_mask=None, cell_types=None, early_types=None,
) -> PreparedData:
    matrix, names, cell_index = _validate_counts(counts)
    n_cells = matrix.shape[0]
    t = _aligned_vector(pseudotime, cell_index, "pseudotime")
    if t.size != n_cells:
        raise ValueError("pseudotime length must equal the number of cells.")
    if not np.isfinite(t).all() or np.any(t < 0.0) or np.any(t > 1.0):
        raise ValueError("pseudotime must contain finite values in [0, 1]; DivergeDE does not normalize it.")

    probability_columns: tuple[str, str] | None = None
    if isinstance(branch_probabilities, pd.DataFrame):
        if branch_probabilities.index.has_duplicates:
            raise ValueError("branch_probabilities has duplicate cell identifiers.")
        if branch_probabilities.columns.has_duplicates:
            raise ValueError("branch_probabilities has duplicate branch names.")
        if branch_probabilities.shape[1] != 2:
            raise ValueError("branch_probabilities must have exactly two columns.")
        if cell_index is not None:
            branch_probabilities = branch_probabilities.reindex(cell_index)
            if branch_probabilities.isna().any().any():
                raise ValueError("branch_probabilities is missing values for one or more cells.")
        probability_columns = tuple(str(value) for value in branch_probabilities.columns)
        probabilities = branch_probabilities.to_numpy(dtype=float)
    else:
        probabilities = np.asarray(branch_probabilities, dtype=float)
    if probabilities.shape != (n_cells, 2):
        raise ValueError("branch_probabilities must have shape (n_cells, 2).")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("branch_probabilities must contain finite, non-negative values.")
    totals = probabilities.sum(axis=1)
    if np.any(totals <= 0):
        raise ValueError("Each branch-probability row must have a positive sum.")
    probabilities = probabilities / totals[:, None]

    if branch_names is None:
        resolved_branch_names = probability_columns or ("Branch 1", "Branch 2")
    else:
        if len(branch_names) != 2:
            raise ValueError("branch_names must contain exactly two names.")
        resolved_branch_names = (str(branch_names[0]), str(branch_names[1]))
    if resolved_branch_names[0] == resolved_branch_names[1]:
        raise ValueError("branch_names must be distinct.")

    original_time = rank_early = rank_labels = None
    if time_mode == "rank":
        original_time = t.copy()
        t, rank_early, rank_labels = _rank_time(
            t, probabilities, resolved_branch_names, cell_index, early_mask, cell_types, early_types
        )
    elif time_mode != "raw":
        raise ValueError("time_mode must be 'raw' or 'rank'.")
    elif any(value is not None for value in (early_mask, cell_types, early_types)):
        raise ValueError("Early-cell annotations for rank alignment require time_mode='rank'.")

    if size_factors is None:
        factors = np.ones(n_cells, dtype=float)
        factor_mode = "none"
    elif isinstance(size_factors, str):
        if size_factors != "library_size":
            raise ValueError("size_factors must be None, 'library_size', or a positive vector.")
        totals = np.asarray(matrix.sum(axis=1)).reshape(-1).astype(float)
        if np.any(totals <= 0) or not np.isfinite(totals).all():
            raise ValueError("Library-size factors require every cell to have a positive total count.")
        median = float(np.median(totals))
        factors = totals / median
        factor_mode = "library_size"
    else:
        factors = _aligned_vector(size_factors, cell_index, "size_factors")
        if factors.size != n_cells or not np.isfinite(factors).all() or np.any(factors <= 0):
            raise ValueError("size_factors must be finite, positive, and match the number of cells.")
        factor_mode = "provided"

    if rank_labels is not None and endpoint_branch_labels is None:
        branch1 = rank_labels == 0
        branch2 = rank_labels == 1
    elif endpoint_branch_labels is None:
        branch1 = probabilities[:, 0] > probabilities[:, 1]
        branch2 = probabilities[:, 1] > probabilities[:, 0]
    else:
        endpoint_labels = _aligned_vector(
            endpoint_branch_labels, cell_index, "endpoint_branch_labels"
        )
        if endpoint_labels.size != n_cells:
            raise ValueError(
                "endpoint_branch_labels length must equal the number of cells."
            )
        if not np.isfinite(endpoint_labels).all() or not np.isin(
            endpoint_labels, [0.0, 1.0]
        ).all():
            raise ValueError("endpoint_branch_labels must contain only 0 and 1.")
        branch1 = endpoint_labels == 0.0
        branch2 = endpoint_labels == 1.0
    if not np.any(branch1) or not np.any(branch2):
        raise ValueError("Both branches need at least one probability-dominant cell to define their endpoints.")
    endpoint1 = float(np.max(t[branch1]))
    endpoint2 = float(np.max(t[branch2]))
    common_terminal = min(endpoint1, endpoint2)
    fit_mask = t <= common_terminal + 1e-12
    if not np.any(fit_mask & branch1) or not np.any(fit_mask & branch2):
        raise ValueError("The common pseudotime range must retain cells supporting both branches.")

    selected_matrix, selected_names = _select_genes(matrix, names, genes)
    if cell_index is None:
        cell_ids = np.asarray([f"cell_{index}" for index in range(n_cells)], dtype=object)
    else:
        cell_ids = cell_index.astype(str).to_numpy()
    return PreparedData(
        counts=selected_matrix,
        gene_names=selected_names,
        cell_ids=cell_ids,
        pseudotime=t,
        probabilities=probabilities,
        size_factors=factors,
        size_factor_mode=factor_mode,
        branch_names=resolved_branch_names,
        fit_mask=fit_mask,
        common_terminal=common_terminal,
        original_pseudotime=original_time,
        early_mask=rank_early,
    )
