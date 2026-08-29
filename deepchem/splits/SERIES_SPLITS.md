# Evaluating an unseen chemical series

A compound can link to one record by canonical identity, another by scaffold and a third by fingerprint similarity. A split that enforces only direct edges can still put a chain of related structures on opposite sides. The split unit here is the entire connected component of the union of those relations.

## Run with DeepChem

Install the upstream package and its RDKit dependency in a compatible environment. From the repository root, use the public split API.

```python
import numpy as np
import deepchem as dc
from dataclasses import asdict

ids = ["Cc1ccccc1", "Oc1ccccc1", "C(C)O", "CCO", "C1CCCCC1",
       "c1ccncc1", "CCC", "CCN", "COC", "CCCl"]
dataset = dc.data.NumpyDataset(np.arange(len(ids))[:, None], ids=ids)
splitter = dc.splits.ConnectedSeriesSplitter(similarity_cutoff=0.72)
parts, audit = splitter.split_with_audit(dataset, 0.6, 0.2, 0.2, seed=10)
print(parts, asdict(audit))
train, valid, test = splitter.train_valid_test_split(
    dataset, frac_train=0.6, frac_valid=0.2, frac_test=0.2, seed=10)
```

The feature matrix above is an index placeholder. Neither features nor response labels enter allocation. Use your own featurization to fit models after splitting. Retain the indices, original ID order, RDKit version, threshold and seed with the model report.

## From molecular records to a defensible partition

```mermaid
flowchart TD
    A[Dataset IDs] --> B[Canonical isomeric SMILES]
    A --> C[Nonempty Murcko scaffolds]
    A --> D[Radius-two Morgan similarities]
    B --> E[Union and find]
    C --> E
    D --> E
    E --> F[Spanning forest]
    F --> G[Whole-component allocation]
    G --> H[Cross-boundary neighbor audit]
```

1. Reject invalid or disconnected molecules before assigning any row. Normalize salts and mixtures upstream under an explicit study policy.
2. Connect canonical duplicates. Optionally connect shared nonempty scaffolds. Acyclic compounds still participate through identity and similarity. The fingerprint includes chirality while the scaffold grouping is insensitive to it.
3. Link every pair meeting the inclusive Tanimoto threshold. Save only successful union edges. The witness forest records one sufficient path between connected records and omits redundant edges.
4. Greedily assign groups to the largest deficits. Reserve a group for each still-empty active partition. A whole-group move is allowed only if it reduces the squared count error and keeps all requested partitions nonempty. Seeded restarts explore alternative orderings.
5. The audit makes a second similarity pass and records each molecule’s nearest neighbor outside its assigned partition. The value is absent when there is no outside molecule.

## When the requested sizes are unattainable

The largest component can be bigger than the requested training set. Report realized counts and the largest fractional deviation. The allocator is heuristic. It guarantees group integrity and nonempty active partitions when feasible, without promising an exact size optimum. If there are fewer components than active partitions, the splitter raises an error. Decide whether to alter the scientific question before relaxing the threshold.

The ordinary split uses quadratic pair comparisons for fingerprint links, linear forest storage and a transient row of similarities. Setting the cutoff to None skips similarity links. The optional audit still computes all cross-boundary similarities. This implementation targets small to moderate research datasets.

## Regression checks

```sh
python -m pytest -q deepchem/splits/tests/test_connected_series.py
```

The focused tests include DeepChem dataset partitioning, coupled constraints, zero fractions, deterministic replay, label independence, malformed structures and a randomized allocator check. The method controls only the specified structural relations. Duplicate assay series under unrelated structures can require additional study-specific constraints.
