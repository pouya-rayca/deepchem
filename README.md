# Can a molecular series cross your test boundary?

[DeepChem research fork](https://github.com/deepchem/deepchem) · **ConnectedSeriesSplitter** · [Implementation](deepchem/splits/series.py) · [Integration tests](deepchem/splits/tests/test_connected_series.py) · [Cutoff experiment](RESEARCH.md)

Two train, validation and test assignments both contain six, two and two compounds. The first puts a compound with a training neighbor of similarity 0.4286 on the other side of a boundary. In the second, the closest pair across any boundary scores just 0.1765. A report that lists only the subset sizes would make these experiments look identical.

This downstream extension adds a split method for studies where chemically connected records must move together. It returns an explanation of the grouping, including the individual links that forced each merge. Use the explanation to review the evaluation task before fitting a model.

![At a cutoff of 0.30 the two ethanol records join three additional molecules. The train, validation and test counts remain six, two and two.](deepchem/splits/series-components.svg)

Rows 2 and 3 encode the same molecule with different SMILES. At the lower cutoff, those two rows connect to 6, 7 and 9. The allocator moves all five together. The colored dots identify assignments, while the bracket picks out the connected component in the second row.

## Follow one molecule through the split

Start with the ten-record fixture below. It deliberately contains a duplicate representation, an aromatic scaffold pair and several small acyclic molecules. The features are dummy indices. No endpoint values are needed.

Run this example from the root of **this fork** in an environment that can import DeepChem, NumPy and RDKit. The [upstream installation instructions](#installation) follow the extension notes. If a separate installed copy takes precedence, inspect `dc.__file__` before debugging the splitter.

```python
import numpy as np
import deepchem as dc

ids = [
    "Cc1ccccc1", "Oc1ccccc1", "C(C)O", "CCO", "C1CCCCC1",
    "c1ccncc1", "CCC", "CCN", "COC", "CCCl",
]
dataset = dc.data.NumpyDataset(np.arange(len(ids))[:, None], ids=ids)
splitter = dc.splits.ConnectedSeriesSplitter(similarity_cutoff=0.30)
parts, audit = splitter.split_with_audit(dataset, 0.6, 0.2, 0.2, seed=10)

for name, indices in zip(("train", "valid", "test"), parts):
    print(name, indices)
for link in audit.witnesses:
    print(link.left, link.right, link.rule, link.similarity)
```

With the recorded input order and seed, the allocation is

```text
train [2, 3, 5, 6, 7, 9]
valid [0, 1]
test  [4, 8]
```

Row 2 is ethanol. Canonicalization links it to row 3. Three additional successful unions attach propane, ethylamine and chloroethane through their fingerprint similarities to row 2. A chemically diverse group can arise at a permissive threshold even when no common ring system exists.

```mermaid
graph TD
    A["2 · ethanol"] ---|identity| B["3 · ethanol"]
    A ---|0.4286| C["6 · propane"]
    A ---|0.3333| D["7 · ethylamine"]
    A ---|0.3333| E["9 · chloroethane"]
    F["0 · toluene"] ---|scaffold| G["1 · phenol"]
```

The diagram shows the five successful merges. Three isolated vertices are omitted. An edge explains why two groups had to merge at that moment. The absence of a particular edge from the witness list says nothing about whether that pair also met a rule after the union.

### An assertion worth keeping

```python
from itertools import chain

assert sorted(chain.from_iterable(parts)) == list(range(len(dataset)))
assert len(audit.witnesses) == len(dataset) - len(audit.components)
assert max(audit.nearest_external) < 0.30
owner = {row: split for split, rows in enumerate(parts) for row in rows}
assert all(len({owner[i] for i in group}) == 1 for group in audit.components)
```

Every successful union reduces the number of components by one. Starting with ten singletons and finishing with five components takes exactly five such operations. This is a useful structural check when replacing the implementation with a faster search. The final assertion checks the property the model evaluation depends on directly.

This example has three populated partitions. If only one partition is requested, there is no external neighbor. The corresponding entries can be `None` and should be handled separately from a measured similarity of zero.

## Three rules, one equivalence relation

The splitter forms the union of three kinds of links and then takes its connected components. Each individual rule catches a different way a training set can contain a near-copy of the task intended for testing.

| Link | Trigger | Configuration |
|---|---|---|
| Identity | Equal canonical isomeric SMILES | Always checked |
| Scaffold | Equal, nonempty Bemis–Murcko scaffolds | `scaffold=True` by default |
| Similarity | Morgan fingerprint Tanimoto at or above the threshold | `similarity_cutoff=0.75` by default, `None` disables this rule |

The [chemistry routine](deepchem/splits/series.py) uses 2,048-bit Morgan fingerprints with radius two and chirality enabled. Scaffold grouping uses the scaffold string without chirality. An empty scaffold is skipped. Treating every empty scaffold as the same key would merge all acyclic compounds regardless of similarity.

```mermaid
flowchart TB
    A["One SMILES per dataset ID"] --> B{"Readable single fragment?"}
    B -->|No| C["Stop at the offending row"]
    B -->|Yes| D["Canonical identity"]
    B -->|Yes| E["Nonempty scaffold"]
    B -->|Yes| F["Morgan fingerprint"]
    D --> G["Union matching rows"]
    E --> G
    F --> H["Inclusive similarity test"]
    H --> G
    G --> I["Indivisible components"]
```

Consider a chain in which A and B have the same scaffold, and B and C exceed the fingerprint cutoff. If every qualifying pair must remain together, putting A into training forces B into training, which in turn forces C into training. A and C need never be close by the fingerprint metric. This is why a single representative compound cannot summarize the separation guarantee.

The policy has no built-in notion of the correct parent structure for a mixture. Invalid and disconnected SMILES cause a failure before allocation. If salts, mixtures or replicate records are present, document how parent identity and labels are resolved before constructing the dataset. Keep original identifiers alongside the standardized structures for later review.

## How whole groups find a partition

Allocation operates on component sizes. It never uses the outcome, feature matrix or model predictions. The requested fractions must be finite and nonnegative and sum to one within tolerance. Every partition with a positive fraction needs at least one group.

The initial pass visits large groups first. Each goes to the partition with the largest outstanding count deficit, except when the number of groups left requires reserving them for still-empty partitions. Later restarts perturb the ordering and resolve ties differently. The default allows eight attempts.

```mermaid
flowchart TD
    C["Components and target counts"] --> F{"Enough components?"}
    F -->|No| X["Report infeasibility"]
    F -->|Yes| G["Allocate by count deficit"]
    G --> H["Try strictly improving moves"]
    H --> J{"Best size error so far?"}
    J -->|Yes| K["Keep candidate"]
    J -->|No| L{"More attempts needed?"}
    K --> L
    L -->|Yes| G
    L -->|No| R["Return original row indices"]
```

The local improvement pass scores assignments by the sum of squared deviations from target counts. Moving a group of size $g$ from a partition with surplus $u$ to one with deficit $v$ changes the two relevant terms by

$$
(u-g)^2 + (v-g)^2-u^2-v^2 = 2g(g-u-v).
$$

For example, move a size-two component from a partition three records over target to one record under target. The two squared deviations fall from ten to two. Such a move is allowed only if the source remains populated. The implementation uses a strict improvement tolerance and limits the local search. An exact count match ends the restart search early.

This is a heuristic for balancing counts. It can miss a better combination of simultaneous swaps. If one component alone exceeds the largest requested subset, even an exact optimizer cannot achieve the requested sizes while keeping that group intact.

## Reading the audit before training

| Audit field | Question to ask |
|---|---|
| `components` | How many independent assignment units remain, and which one dominates? |
| `witnesses` | Which rule connected two records? Can a reviewer reconstruct the chain? |
| `nearest_external` | For each original row, how similar is the closest record in a different partition? |
| `sizes` and `requested` | What did the allocator achieve relative to the requested fractions? |
| `largest_deviation` | What is the largest absolute gap in fraction units? |

The nearest external score includes validation-to-test pairs. If your scientific question concerns only proximity to the training set, compute that directional statistic separately. A value below the cutoff certifies separation for the specified fingerprint and link rule. It cannot certify independence of assay batches, a temporal holdout or novelty under a different molecular representation.

For normal training code, `split` returns just the three ordered index lists. The [extension guide](deepchem/splits/SERIES_SPLITS.md) shows the inherited `train_valid_test_split` interface. Preserve the audit from the same configuration, input order and seed used to materialize the datasets.

### What changes with scale?

The pair iterator compares each fingerprint with its predecessors in batches. For $n$ rows, a complete pass evaluates $n(n-1)/2$ pairs. At 10,000 rows that is 49,995,000 pairs. The algorithm avoids retaining a dense square matrix. An enabled similarity rule and the subsequent external-neighbor audit each require a pass. Turning off similarity links still leaves the diagnostic pass in `split_with_audit`.

For a proposed approximate index, validate missing edges against an exact subset. A single missed bridge can separate two large groups. Matching the average nearest-neighbor score would miss that failure.

## Reproducing a reported split

```sh
python -m pytest -q deepchem/splits/tests/test_connected_series.py
```

Record the input order, structure policy, RDKit version, cutoff, scaffold setting, restart count, seed, index lists and audit. The [four-cutoff experiment](RESEARCH.md) is a compact regression case. Choose the structural policy before inspecting downstream test accuracy. Optimizing that choice on test performance would let the evaluation set influence the problem definition.

### Origin of this extension

This is a downstream fork of [deepchem/deepchem](https://github.com/deepchem/deepchem) based on [revision 455d07f3](https://github.com/deepchem/deepchem/commit/455d07f3e17e880a4d980b5b0365e4a02b417e14). The extension was developed with AI assistance. The upstream project retains its authorship and license. Changes here have not been reviewed or endorsed by upstream maintainers.

The original DeepChem documentation begins below.

---

﻿# DeepChem

[![Anaconda-Server Badge](https://anaconda.org/conda-forge/deepchem/badges/version.svg)](https://anaconda.org/conda-forge/deepchem)
[![PyPI version](https://badge.fury.io/py/deepchem.svg)](https://pypi.org/project/deepchem/)
[![Documentation Status](https://readthedocs.org/projects/deepchem/badge/?version=latest)](https://deepchem.readthedocs.io/en/latest/?badge=latest)  
[![Test for DeepChem Core](https://github.com/deepchem/deepchem/workflows/Test%20for%20DeepChem%20Core/badge.svg)](https://github.com/deepchem/deepchem/actions?query=workflow%3A%22Test+for+DeepChem+Core%22)
[![Test for documents](https://github.com/deepchem/deepchem/workflows/Test%20for%20documents/badge.svg)](https://github.com/deepchem/deepchem/actions?query=workflow%3A%22Test+for+documents%22)
[![Test for build scripts](https://github.com/deepchem/deepchem/workflows/Test%20for%20build%20scripts/badge.svg)](https://github.com/deepchem/deepchem/actions?query=workflow%3A%22Test+for+build+scripts%22)
[![codecov](https://codecov.io/gh/deepchem/deepchem/branch/master/graph/badge.svg?token=5rOZB2BY3h)](https://codecov.io/gh/deepchem/deepchem)  

[Website](https://deepchem.io/) | [Documentation](https://deepchem.readthedocs.io/en/latest/) | [Colab Tutorial](https://github.com/deepchem/deepchem/tree/master/examples/tutorials) | [Discussion Forum](https://forum.deepchem.io/) | [Discord](https://discord.gg/cGzwCdrUqS) | [Model Wishlist](https://github.com/deepchem/deepchem/issues/2680) | [Tutorial Wishlist](https://github.com/deepchem/deepchem/issues/2907)

DeepChem aims to provide a high quality open-source toolchain
that democratizes the use of deep-learning in drug discovery,
materials science, quantum chemistry, and biology.

### Table of contents:

- [Requirements](#requirements)
- [Installation](#installation)
  - [Stable version](#stable-version)
  - [Nightly build version](#nightly-build-version)
  - [Docker](#docker)
  - [From source](#from-source)
  - [From source lightweight](#from-source-lightweight)
- [Getting Started](#getting-started)
  - [Discord](#discord)
- [About Us](#about-us)
- [Contributing to DeepChem](/CONTRIBUTING.md)
- [Citing DeepChem](#citing-deepchem)

## Requirements

DeepChem currently supports Python 3.7 through 3.10 and requires these packages on any condition.

- [joblib](https://pypi.python.org/pypi/joblib)
- [NumPy](https://numpy.org/)
- [pandas](http://pandas.pydata.org/)
- [scikit-learn](https://scikit-learn.org/stable/)
- [SciPy](https://www.scipy.org/)
- [rdkit](https://www.rdkit.org/)

### Soft Requirements

DeepChem has a number of "soft" requirements.
If you face some errors like `ImportError: This class requires XXXX`, you may need to install some packages.

Please check [the document](https://deepchem.readthedocs.io/en/latest/requirements.html#soft-requirements) about soft requirements.

## Installation

### Stable version

DeepChem stable version can be installed using pip or conda as

```bash
pip install deepchem
```
or 
```
conda install -c conda-forge deepchem
```

Deepchem provides support for tensorflow, pytorch, jax and each require
a individual pip Installation.

For using models with tensorflow dependencies, you install using

```bash
pip install deepchem[tensorflow]
```
For using models with torch dependencies, you install using

```bash
pip install deepchem[torch]
```
For using models with jax dependencies, you install using

```bash
pip install deepchem[jax]
```
If GPU support is required, then make sure CUDA is installed and then install the desired deep learning framework using the links below before installing deepchem

1. tensorflow - just cuda installed
2. pytorch - https://pytorch.org/get-started/locally/#start-locally
3. jax - https://github.com/google/jax#pip-installation-gpu-cuda

In `zsh` square brackets are used for globbing/pattern matching. This means you
need to escape the square brackets in the above installation. You can do so
by including the dependencies in quotes like `pip install --pre 'deepchem[jax]'`

### Nightly build version
The nightly version is built by the HEAD of DeepChem. It can be installed using

```bash
pip install --pre deepchem
```

### Docker

If you want to install deepchem using a docker, you can pull two kinds of images.  
DockerHub : https://hub.docker.com/repository/docker/deepchemio/deepchem

- `deepchemio/deepchem:x.x.x`
  - Image built by using a conda (x.x.x is a version of deepchem)
  - The x.x.x image is built when we push x.x.x. tag
  - Dockerfile is put in `docker/tag` directory
- `deepchemio/deepchem:latest`
  - Image built from source codes
  - The latest image is built every time we commit to the master branch
  - Dockerfile is put in `docker/nightly` directory

You pull the image like this.

```bash
docker pull deepchemio/deepchem:2.4.0
```

If you want to know docker usages with deepchem in more detail, please check [the document](https://deepchem.readthedocs.io/en/latest/installation.html#docker).

### From source

If you try install all soft dependencies at once or contribute to deepchem, we recommend you should install deepchem from source.

Please check [this introduction](https://deepchem.readthedocs.io/en/latest/installation.html#from-source-with-conda).

## Getting Started

The DeepChem project maintains an extensive collection of [tutorials](https://github.com/deepchem/deepchem/tree/master/examples/tutorials). All tutorials are designed to be run on Google colab (or locally if you prefer). Tutorials are arranged in a suggested learning sequence which will take you from beginner to proficient at molecular machine learning and computational biology more broadly.

After working through the tutorials, you can also go through other [examples](https://github.com/deepchem/deepchem/tree/master/examples). To apply `deepchem` to a new problem, try starting from one of the existing examples or tutorials and modifying it step by step to work with your new use-case. If you have questions or comments you can raise them on our [gitter](https://gitter.im/deepchem/Lobby).

### Supported Integrations

- [Weights & Biases](https://docs.wandb.ai/guides/integrations/other/deepchem): Track your DeepChem model's training and evaluation metrics.

### Discord

The DeepChem [Discord](https://discord.gg/cGzwCdrUqS) hosts a number of scientists, developers, and enthusiasts interested in deep learning for the life sciences. Probably the easiest place to ask simple questions or float requests for new features.

## About Us

DeepChem is managed by a team of open source contributors. Anyone is free to join and contribute!

## Citing DeepChem

If you have used DeepChem in the course of your research, we ask that you cite the "Deep Learning for the Life Sciences" book by the DeepChem core team.

To cite this book, please use this bibtex entry:

```
@book{Ramsundar-et-al-2019,
    title={Deep Learning for the Life Sciences},
    author={Bharath Ramsundar and Peter Eastman and Patrick Walters and Vijay Pande and Karl Leswing and Zhenqin Wu},
    publisher={O'Reilly Media},
    note={\url{https://www.amazon.com/Deep-Learning-Life-Sciences-Microscopy/dp/1492039837}},
    year={2019}
}
```
