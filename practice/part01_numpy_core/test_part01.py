"""Auto-grader for Part 01. Set PRACTICE_SOLUTIONS=1 to test solutions.py instead."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).parent
_FILE = "solutions.py" if os.environ.get("PRACTICE_SOLUTIONS") == "1" else "exercises.py"
_spec = importlib.util.spec_from_file_location(f"part01_{_FILE[:-3]}", _HERE / _FILE)
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# ★ ---------------------------------------------------------------------------

def test_checkerboard():
    np.testing.assert_array_equal(ex.checkerboard(3), [[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    b = ex.checkerboard(4)
    assert b.shape == (4, 4) and b[0, 0] == 0 and b.sum() == 8
    assert np.issubdtype(b.dtype, np.integer)


def test_replace_negatives_does_not_mutate():
    a = np.array([-1.0, 2.0, -3.0, 0.0])
    original = a.copy()
    out = ex.replace_negatives(a, value=9)
    np.testing.assert_array_equal(out, [9, 2, 9, 0])
    np.testing.assert_array_equal(a, original)
    assert not np.shares_memory(out, a)


def test_argmax_2d():
    a = np.array([[1, 8, 3], [4, 2, 9.5], [0, 7, 6]])
    r, c = ex.argmax_2d(a)
    assert (int(r), int(c)) == (1, 2)


# ★★ --------------------------------------------------------------------------

def test_row_normalize():
    X = np.array([[1, 3], [0, 0], [2, 2]])
    out = ex.row_normalize(X)
    np.testing.assert_allclose(out, [[0.25, 0.75], [0, 0], [0.5, 0.5]])
    assert not np.isnan(out).any()


def test_standardize_columns(rng):
    X = rng.normal(5, 3, size=(100, 4))
    X[:, 2] = 7.0  # constant column
    original = X.copy()
    Z = ex.standardize_columns(X)
    np.testing.assert_array_equal(X, original)
    np.testing.assert_allclose(Z[:, [0, 1, 3]].mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(Z[:, [0, 1, 3]].std(axis=0), 1, atol=1e-12)
    np.testing.assert_array_equal(Z[:, 2], 0)


def test_one_hot():
    out = ex.one_hot(np.array([2, 0, 1, 2]), 3)
    np.testing.assert_array_equal(
        out, [[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    )
    assert out.dtype.kind == "f"


def test_pick_per_row(rng):
    P = rng.random((50, 5))
    y = rng.integers(0, 5, size=50)
    expected = np.array([P[i, y[i]] for i in range(50)])
    out = ex.pick_per_row(P, y)
    assert out.shape == (50,)
    np.testing.assert_array_equal(out, expected)


def test_top_k_indices():
    np.testing.assert_array_equal(ex.top_k_indices(np.array([5, 1, 9, 3]), 2), [2, 0])
    x = np.random.default_rng(1).permutation(100).astype(float)
    np.testing.assert_array_equal(ex.top_k_indices(x, 3), np.argsort(-x)[:3])


def test_impute_nan_with_column_mean():
    X = np.array([[1.0, np.nan], [3.0, 4.0], [np.nan, 8.0]])
    original = X.copy()
    out = ex.impute_nan_with_column_mean(X)
    np.testing.assert_allclose(out, [[1, 6], [3, 4], [2, 8]])
    np.testing.assert_array_equal(np.isnan(X), np.isnan(original))  # input untouched


# ★★★ -------------------------------------------------------------------------

def test_count_occurrences(rng):
    np.testing.assert_array_equal(ex.count_occurrences(np.array([0, 0, 2]), 4), [2, 0, 1, 0])
    idx = rng.integers(0, 10, size=1000)
    out = ex.count_occurrences(idx, 12)
    assert out.shape == (12,) and out.sum() == 1000
    np.testing.assert_array_equal(out[:10], [(idx == k).sum() for k in range(10)])


def test_first_true_index():
    mask = np.array(
        [[False, True, True], [False, False, False], [True, False, False], [False, False, True]]
    )
    out = ex.first_true_index(mask)
    np.testing.assert_array_equal(out, [1, -1, 0, 2])
    assert np.issubdtype(out.dtype, np.integer)


def test_moving_average(rng):
    np.testing.assert_allclose(ex.moving_average(np.array([1, 2, 3, 4, 5]), 3), [2, 3, 4])
    x = rng.normal(size=200)
    expected = np.array([x[i : i + 7].mean() for i in range(len(x) - 6)])
    np.testing.assert_allclose(ex.moving_average(x, 7), expected, atol=1e-10)


def test_train_val_split():
    X = np.arange(20).reshape(10, 2)
    y = np.arange(10) * 10
    X_tr, X_val, y_tr, y_val = ex.train_val_split(X, y, val_frac=0.3, seed=7)
    assert len(X_val) == 3 and len(X_tr) == 7
    perm = np.random.default_rng(7).permutation(10)
    np.testing.assert_array_equal(X_val, X[perm[:3]])
    np.testing.assert_array_equal(y_tr, y[perm[3:]])
    np.testing.assert_array_equal(X_tr[:, 0] // 2 * 10, y_tr)  # rows stay aligned


def test_minibatches():
    X = np.arange(22).reshape(11, 2)
    y = np.arange(11)
    batches = ex.minibatches(X, y, batch_size=4, seed=3)
    assert [len(b[1]) for b in batches] == [4, 4, 3]
    all_y = np.concatenate([b[1] for b in batches])
    np.testing.assert_array_equal(all_y, np.random.default_rng(3).permutation(11))
    for Xb, yb in batches:
        np.testing.assert_array_equal(Xb[:, 0] // 2, yb)
