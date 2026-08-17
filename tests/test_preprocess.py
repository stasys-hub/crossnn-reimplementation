import numpy as np

from scripts.common import binarize, informative_mask


def test_binarize_encoding():
    x = np.array([[0.0, 0.3, 0.6, 0.61, 1.0, np.nan]])
    out = binarize(x)
    assert out.dtype == np.int8
    assert out.tolist() == [[-1, -1, -1, 1, 1, 0]]


def test_binarize_threshold_exclusive():
    x = np.array([[0.6, 0.599, 0.6001]])
    out = binarize(x)
    assert out.tolist() == [[-1, -1, 1]]


def test_informative_mask():
    meth = np.array([0, 3, 5, 5])  # always-unmeth, mixed, all-meth
    mask = informative_mask(meth, n_samples=5)
    assert mask.tolist() == [False, True, False, False]


def test_cv_splits_are_stratified_and_shared():
    from scripts.common import cv_splits

    y = np.repeat(np.arange(6), 10)  # 6 classes x 10
    splits = cv_splits(y)
    assert len(splits) == 5
    for train, test in splits:
        assert set(train).isdisjoint(test)
        assert len(np.unique(y[test])) == 6
