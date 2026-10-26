# How much does a molecular split change when the similarity threshold moves?

[Extension guide](deepchem/splits/SERIES_SPLITS.md) · [Implementation](deepchem/splits/series.py) · [Regression tests](deepchem/splits/tests/test_connected_series.py)

## Identical split sizes can hide different tasks

A split by connected chemical series links canonical duplicates, common nonempty scaffolds and pairs whose fingerprint similarity meets the cutoff. Every connected group stays intact. A lower cutoff can therefore increase the size of the unit being held out even if the partition counts hardly move.

The fixture below uses the same ten IDs and seed as the extension guide. The feature column stores row numbers only. The final column reports the largest Tanimoto similarity observed across any partition boundary.

| Cutoff | Components | Largest group | Train / validation / test | Closest cross-boundary pair |
|---:|---:|---:|---|---:|
| 0.72 | 8 | 2 | 6 / 2 / 2 | 0.4286 |
| 0.45 | 8 | 2 | 6 / 2 / 2 | 0.4286 |
| 0.30 | 5 | 5 | 6 / 2 / 2 | 0.1765 |
| 0.20 | 5 | 5 | 6 / 2 / 2 | 0.1765 |

## Repeat the audit

Run from this fork’s root in a DeepChem environment with RDKit installed. The code calls the downstream splitter and requires this checkout on the import path.

```sh
python - <<'PYTHON'
import numpy as np
import deepchem as dc

ids = ["Cc1ccccc1", "Oc1ccccc1", "C(C)O", "CCO", "C1CCCCC1",
       "c1ccncc1", "CCC", "CCN", "COC", "CCCl"]
dataset = dc.data.NumpyDataset(np.arange(len(ids))[:, None], ids=ids)
for cutoff in (0.72, 0.45, 0.30, 0.20):
    splitter = dc.splits.ConnectedSeriesSplitter(similarity_cutoff=cutoff)
    parts, audit = splitter.split_with_audit(dataset, 0.6, 0.2, 0.2, seed=10)
    print(cutoff, len(audit.components), max(map(len, audit.components)),
          audit.sizes, max(audit.nearest_external))
    assert max(audit.nearest_external) < cutoff
    assert len(audit.witnesses) == len(ids) - len(audit.components)
PYTHON
```

## Why the assertions help

A cross-partition pair at or above the cutoff should have forced a merge. Check the nearest external neighbors directly, independently of whether a learner later achieves high accuracy. The audit’s witness list records only successful unions. Each reduces the component count by one, so ten records in five groups must have five witnesses.

For a new dataset, keep each witness’s rule and original row indices. A large group might connect through a chain of different rules. There is no requirement that every pair inside a group have high similarity.

## When to stop

If a connected group exceeds the largest requested partition, exact target counts are impossible. If there are fewer groups than nonempty partitions, the split itself is infeasible. Record these failures before trying other cutoffs. Selecting a cutoff after observing downstream test scores would let the test set influence the evaluation design.

This analysis exercises the downstream extension in a small synthetic dataset. The [upstream DeepChem project](https://github.com/deepchem/deepchem) retains its own documentation and licensing.
