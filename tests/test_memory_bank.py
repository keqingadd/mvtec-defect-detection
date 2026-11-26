import numpy as np
import pytest

from src.ano import memory_bank


def test_patchify_upsamples_and_flattens():
    fm = np.arange(8, dtype=np.float32).reshape(1, 2, 2, 2)
    out = memory_bank.patchify(fm, 4)
    assert out.shape == (16, 2)


def test_embedding_concatenates_layers():
    a = np.random.default_rng(0).standard_normal((1, 8, 4, 4)).astype(np.float32)
    b = np.random.default_rng(1).standard_normal((1, 16, 2, 2)).astype(np.float32)
    out = memory_bank.embedding([a, b], size=8)
    assert out.shape == (64, 24)


def test_coreset_keeps_requested_fraction():
    pool = np.random.default_rng(0).standard_normal((1000, 16)).astype(np.float32)
    cores = memory_bank.greedy_coreset(pool, 0.1)
    assert cores.shape == (100, 16)


def test_coreset_ratio_one_returns_all():
    pool = np.random.default_rng(0).standard_normal((50, 4)).astype(np.float32)
    assert memory_bank.greedy_coreset(pool, 1.0).shape[0] == 50


def test_l2_normalize_unit_norm():
    x = np.random.default_rng(0).standard_normal((10, 5)).astype(np.float32)
    n = np.linalg.norm(memory_bank.l2_normalize(x), axis=1)
    assert np.allclose(n, 1.0, atol=1e-5)


def test_bank_score_identical_patch_is_zero():
    core = np.random.default_rng(0).standard_normal((4, 8)).astype(np.float32)
    bank = memory_bank.MemoryBank(core)
    scores, image_score = bank.score(core[:1])
    assert scores[0] == pytest.approx(0.0, abs=1e-5)
    assert image_score == pytest.approx(0.0, abs=1e-5)


def test_bank_topk_averages():
    core = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    bank = memory_bank.MemoryBank(core)
    patches = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    s1, iscore1 = bank.score(patches, topk=1)
    s2, iscore2 = bank.score(patches, topk=2)
    assert iscore1 <= iscore2
