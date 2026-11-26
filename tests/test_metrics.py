import numpy as np
import pytest

from src.ano import metrics


def test_roc_auc_perfect_separation():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert metrics.roc_auc(labels, scores) == pytest.approx(1.0)


def test_roc_auc_reversed_is_zero():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    assert metrics.roc_auc(labels, scores) == pytest.approx(0.0)


def test_roc_auc_ties_give_half():
    labels = np.array([0, 1, 0, 1])
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    assert metrics.roc_auc(labels, scores) == pytest.approx(0.5)


def test_roc_auc_single_class_is_nan():
    assert np.isnan(metrics.roc_auc(np.array([1, 1]), np.array([0.1, 0.2])))


def test_pixel_auc_on_flat_maps():
    labels = np.zeros((1, 4, 4), dtype=np.uint8)
    labels[0, :2, :2] = 1
    smap = np.zeros((1, 4, 4), dtype=np.float32)
    smap[0, :2, :2] = 1.0
    assert metrics.pixel_auc(labels, smap) == pytest.approx(1.0)


def test_best_f1_threshold_between_classes():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.0, 0.2, 0.7, 0.9])
    f1, thr = metrics.best_f1(labels, scores)
    assert f1 == pytest.approx(1.0)
    assert 0.2 < thr <= 0.7
