import numpy as np
import pytest
import deepchem as dc
from deepchem.splits.series import _Forest, _allocate


def data(ids=None):
    if ids is None:
        ids = [
            "Cc1ccccc1",
            "Oc1ccccc1",
            "C(C)O",
            "CCO",
            "C1CCCCC1",
            "c1ccncc1",
            "CCC",
            "CCN",
            "COC",
            "CCCl",
        ]
    return dc.data.NumpyDataset(np.arange(len(ids))[:, None], ids=np.asarray(ids))


def test_spanning_forest():
    f = _Forest(5)
    f.join(0, 1, "identity")
    f.join(2, 3, "scaffold")
    f.join(1, 3, "similarity", 0.76)
    f.join(0, 3, "redundant")
    assert f.components() == ((0, 1, 2, 3), (4,))
    assert len(f.links) == 3


def test_transitive_split():
    dataset = data()
    s = dc.splits.ConnectedSeriesSplitter(0.72)
    parts, a = s.split_with_audit(dataset, 0.6, 0.2, 0.2, seed=10)
    assert parts == s.split(dataset, 0.6, 0.2, 0.2, seed=10)
    assert sorted(sum(parts, [])) == list(range(10))
    assert all(v < 0.72 for v in a.nearest_external)
    for i, j in [(0, 1), (2, 3)]:
        assert any(i in p and j in p for p in parts)
    assert sum(a.sizes) == len(dataset)
    assert a.largest_deviation < 1e-10


def test_zero_fraction():
    s = dc.splits.ConnectedSeriesSplitter(None)
    parts, a = s.split_with_audit(data(), 1, 0, 0)
    assert parts[1:] == ([], [])
    assert all(x is None for x in a.nearest_external)


@pytest.mark.parametrize(
    "ids", [["C.C", "CCC", "CC"], ["", "CCC", "CC"], ["CCO", "C(C)O", "CCO"]]
)
def test_bad_structure_or_infeasibility(ids):
    with pytest.raises(ValueError):
        dc.splits.ConnectedSeriesSplitter().split(data(ids))


def test_deepchem_public_api(tmp_path):
    train, valid, test = dc.splits.ConnectedSeriesSplitter().train_valid_test_split(
        data(),
        *(str(tmp_path / n) for n in ("train", "valid", "test")),
        frac_train=0.6,
        frac_valid=0.2,
        frac_test=0.2,
        seed=8,
    )
    assert sorted(len(d) for d in (train, valid, test)) == [2, 2, 6]


def test_labels_are_irrelevant():
    d = data()
    s = dc.splits.ConnectedSeriesSplitter()
    ix = s.split(d, seed=90)
    d2 = dc.data.NumpyDataset(d.X, np.arange(len(d))[::-1], ids=d.ids)
    assert ix == s.split(d2, seed=90)


@pytest.mark.parametrize("cutoff", [0, -1, 1.1, np.nan])
def test_bad_threshold(cutoff):
    with pytest.raises(ValueError):
        dc.splits.ConnectedSeriesSplitter(cutoff)


def test_allocator_preserves_components():
    rng = np.random.default_rng(42)
    for count in range(3, 26):
        groups = []
        idx = 0
        for size in rng.integers(1, 12, count):
            groups.append(tuple(range(idx, idx + size)))
            idx += size
        p = _allocate(groups, np.array([0.8, 0.1, 0.1]), 13, 3)
        assert all(p)
        assert sorted(sum(p, [])) == list(range(idx))
        for group in groups:
            assert sum(set(group) <= set(part) for part in p) == 1
