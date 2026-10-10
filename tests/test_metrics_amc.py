"""Numpy-only AMC evaluation helpers (confusion matrix, accuracy vs SNR) on
synthetic data, plus torch-gated checks for the training/prediction path."""

import numpy as np
import pytest

from phylayer.metrics import accuracy_vs_snr, confusion_matrix


def test_confusion_matrix_counts():
    y_true = np.array([0, 0, 1, 2, 2, 2])
    y_pred = np.array([0, 1, 1, 2, 0, 2])
    cm = confusion_matrix(y_true, y_pred, 3)
    expected = np.array([[1, 1, 0],
                         [0, 1, 0],
                         [1, 0, 2]])
    np.testing.assert_array_equal(cm, expected)
    assert cm.sum() == y_true.size
    assert cm.dtype == np.int64


def test_confusion_matrix_perfect_is_diagonal():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 500)
    cm = confusion_matrix(y, y, 5)
    np.testing.assert_array_equal(cm, np.diag(np.bincount(y, minlength=5)))


def test_accuracy_vs_snr_synthetic_bins():
    # 4 samples per bin: bin [0,4) all correct, bin [4,8) half correct, bin [8,12) none
    snrs = np.array([0.5, 1.0, 2.0, 3.0, 4.5, 5.0, 6.0, 7.0, 8.5, 9.0, 10.0, 11.0])
    y_true = np.zeros(12, dtype=int)
    y_pred = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    edges = np.array([0.0, 4.0, 8.0, 12.0])
    centers, acc = accuracy_vs_snr(y_true, y_pred, snrs, edges)
    np.testing.assert_allclose(centers, [2.0, 6.0, 10.0])
    np.testing.assert_allclose(acc, [1.0, 0.5, 0.0])


def test_accuracy_vs_snr_skips_empty_bins():
    snrs = np.array([1.0, 1.5, 20.0])
    y = np.array([0, 1, 2])
    edges = np.array([0.0, 4.0, 8.0, 24.0])
    centers, acc = accuracy_vs_snr(y, y, snrs, edges)
    np.testing.assert_allclose(centers, [2.0, 16.0])
    np.testing.assert_allclose(acc, [1.0, 1.0])


def test_accuracy_vs_snr_upper_edge_exclusive():
    snrs = np.array([4.0])  # falls in [4, 8), not [0, 4)
    y = np.array([0])
    centers, acc = accuracy_vs_snr(y, y, snrs, np.array([0.0, 4.0, 8.0]))
    np.testing.assert_allclose(centers, [6.0])
    np.testing.assert_allclose(acc, [1.0])


def test_amc_set_seed_makes_init_reproducible():
    torch = pytest.importorskip("torch")
    from phylayer.amc import AMCNet, set_seed

    set_seed(123)
    w1 = AMCNet(n_classes=5).stem[0].weight.detach().clone()
    set_seed(123)
    w2 = AMCNet(n_classes=5).stem[0].weight.detach().clone()
    assert torch.equal(w1, w2)


def test_amc_train_model_reproducible_small():
    pytest.importorskip("torch")
    from phylayer.amc import AMCNet, set_seed, train_model

    rng = np.random.default_rng(0)
    X = rng.standard_normal((32, 2, 128)).astype(np.float32)
    y = rng.integers(0, 5, 32).astype(np.int64)

    def run():
        set_seed(7)
        m = AMCNet(n_classes=5, width=8)
        return train_model(m, X, y, epochs=2, batch_size=16, seed=7, device="cpu")

    a, b = run(), run()
    np.testing.assert_allclose(a, b, rtol=1e-6)
