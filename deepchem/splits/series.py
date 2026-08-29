"""Molecular series splitting with transitive leakage constraints.

Keep a molecular series on one side of an evaluation boundary even when
different rules connect different members of the series. RDKit is imported
lazily so other DeepChem splitters remain usable without it.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .splitters import Splitter


@dataclass(frozen=True)
class Link:
    """One edge in a spanning forest proving why two components merged."""

    left: int
    right: int
    rule: str
    similarity: Optional[float] = None


@dataclass(frozen=True)
class PartitionAudit:
    """Evidence about realized split sizes and structural separation."""

    sizes: Tuple[int, ...]
    components: Tuple[Tuple[int, ...], ...]
    witnesses: Tuple[Link, ...]
    nearest_external: Tuple[Optional[float], ...]
    requested: Tuple[float, ...]
    largest_deviation: float


class _Forest:
    def __init__(self, n):
        self.parents = list(range(n))
        self.mass = [1] * n
        self.links = []

    def find(self, node):
        while self.parents[node] != node:
            self.parents[node] = self.parents[self.parents[node]]
            node = self.parents[node]
        return node

    def join(self, left, right, rule, value=None):
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        if self.mass[a] < self.mass[b]:
            a, b = b, a
        self.parents[b] = a
        self.mass[a] += self.mass[b]
        self.links.append(Link(left, right, rule, value))

    def components(self):
        members = {}
        for i in range(len(self.parents)):
            members.setdefault(self.find(i), []).append(i)
        return tuple(tuple(m) for m in members.values())


def _chemistry(ids):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True
    )
    records = []
    for i, raw in enumerate(ids):
        mol = Chem.MolFromSmiles(str(raw))
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"unreadable SMILES at index {i}")
        if len(Chem.GetMolFrags(mol)) != 1:
            raise ValueError(f"disconnected SMILES at index {i}")
        records.append(
            (
                Chem.MolToSmiles(mol, isomericSmiles=True),
                MurckoScaffold.MurckoScaffoldSmiles(mol=mol),
                generator.GetFingerprint(mol),
            )
        )
    return records


def _pairs(records):
    """Stream similarities without retaining a square floating point array."""
    from rdkit import DataStructs

    prior = []
    for i, (_, _, fp) in enumerate(records):
        for j, score in enumerate(DataStructs.BulkTanimotoSimilarity(fp, prior)):
            yield j, i, score
        prior.append(fp)


def _connect(records, cutoff, scaffold):
    forest = _Forest(len(records))
    known = {}
    for i, (structure, ring, _) in enumerate(records):
        keys = [("identity", structure)]
        # An empty scaffold denotes absence of a ring, not a shared series.
        if scaffold and ring:
            keys.append(("scaffold", ring))
        for key in keys:
            forest.join(known.setdefault(key, i), i, key[0])
    if cutoff is not None:
        for i, j, score in _pairs(records):
            if score >= cutoff:
                forest.join(i, j, "similarity", score)
    return forest


def _allocate(groups, fractions, seed, restarts):
    """Largest-first initialization plus strictly improving whole-group moves.

    Empty active partitions are prohibited. No labels are inspected. Restarts
    randomize order among comparably sized components and tie resolution.
    """
    active = np.flatnonzero(fractions > 0)
    if len(groups) < len(active):
        raise ValueError(
            f"{len(groups)} connected components cannot fill "
            f"{len(active)} requested partitions"
        )
    rng = np.random.default_rng(seed)
    sizes = np.array([len(g) for g in groups], dtype=int)
    target = sizes.sum() * fractions

    def loss(counts):
        return float(np.sum((counts - target) ** 2))

    best_score = float("inf")
    best = None
    for attempt in range(restarts):
        priority = sizes if attempt == 0 else sizes * rng.uniform(0.7, 1.3, len(groups))
        order = np.argsort(-priority, kind="stable")
        assignment = np.full(len(groups), -1, dtype=int)
        counts = np.zeros(3, dtype=int)
        members = np.zeros(3, dtype=int)
        for step, index in enumerate(order):
            empty = active[members[active] == 0]
            options = empty if len(groups) - step == len(empty) else active
            if attempt:
                options = rng.permutation(options)
            dest = int(options[np.argmax((target - counts)[options])])
            assignment[index] = dest
            counts[dest] += sizes[index]
            members[dest] += 1
        # The decrease criterion is evaluated in count space, not in fractions.
        for _ in range(32):
            changed = False
            for index in order[::-1]:
                src = assignment[index]
                if members[src] <= 1:
                    continue
                dest = active[np.argmax((target - counts)[active])]
                if src == dest:
                    continue
                size = sizes[index]
                if (
                    counts[src] - target[src] + target[dest] - counts[dest]
                    <= size + 1e-10
                ):
                    continue
                assignment[index] = dest
                counts[src] -= size
                counts[dest] += size
                members[src] -= 1
                members[dest] += 1
                changed = True
            if not changed:
                break
        score = loss(counts)
        if score < best_score:
            best_score, best = score, assignment.copy()
        if score < 1e-12:
            break
    return tuple(
        sorted(i for j, group in enumerate(groups) if best[j] == part for i in group)
        for part in range(3)
    )


class ConnectedSeriesSplitter(Splitter):
    """Preserve connected chemical series across train, validation and test.

    Parameters
    ----------
    similarity_cutoff : float or None
        Inclusive Morgan Tanimoto threshold in (0, 1]. None omits fingerprint
        links. Identical canonical structures are always kept together.
    scaffold : bool
        Link molecules with equal nonempty Bemis–Murcko scaffolds.
    restarts : int
        Number of label-blind assignment attempts. Best size fit wins.

    The dataset must contain single-component SMILES in dataset.ids.
    Call split_with_audit to obtain a spanning forest and each compound's
    maximum fingerprint similarity outside its assigned partition.
    """

    def __init__(self, similarity_cutoff=0.75, scaffold=True, restarts=8):
        if similarity_cutoff is not None and not 0 < similarity_cutoff <= 1:
            raise ValueError("similarity_cutoff must lie in (0,1]")
        if type(restarts) is not int or restarts < 1:
            raise ValueError("restarts must be a positive integer")
        self.similarity_cutoff = similarity_cutoff
        self.scaffold = scaffold
        self.restarts = restarts

    def _plan(self, dataset, fractions, seed):
        fractions = np.asarray(fractions, dtype=float)
        if (
            fractions.shape != (3,)
            or not np.isfinite(fractions).all()
            or np.any(fractions < 0)
            or abs(fractions.sum() - 1) > 1e-8
        ):
            raise ValueError("three nonnegative fractions must sum to one")
        if len(dataset.ids) != len(dataset) or len(dataset) == 0:
            raise ValueError("one molecular identifier per row required")
        records = _chemistry(dataset.ids)
        forest = _connect(records, self.similarity_cutoff, self.scaffold)
        parts = _allocate(forest.components(), fractions, seed, self.restarts)
        return parts, records, forest

    def split(
        self,
        dataset,
        frac_train=0.8,
        frac_valid=0.1,
        frac_test=0.1,
        seed=None,
        log_every_n=1000,
    ):
        """Return ordered training, validation and test indices."""
        parts, _, _ = self._plan(dataset, (frac_train, frac_valid, frac_test), seed)
        return parts

    def split_with_audit(
        self, dataset, frac_train=0.8, frac_valid=0.1, frac_test=0.1, seed=None
    ):
        """Compute cross-partition nearest neighbors and check separation."""
        fractions = (frac_train, frac_valid, frac_test)
        parts, records, forest = self._plan(dataset, fractions, seed)
        owner = np.full(len(records), -1)
        for label, rows in enumerate(parts):
            owner[rows] = label
        if (owner == -1).any() or sum(map(len, parts)) != len(records):
            raise RuntimeError("incomplete partition")
        nearest = [None] * len(records)
        for i, j, score in _pairs(records):
            if owner[i] == owner[j]:
                continue
            if self.similarity_cutoff is not None and score >= self.similarity_cutoff:
                raise RuntimeError("fingerprint leakage detected")
            for k in (i, j):
                nearest[k] = max(score, nearest[k] or 0.0)
        sizes = tuple(map(len, parts))
        deviation = max(abs(n / len(records) - f) for n, f in zip(sizes, fractions))
        audit = PartitionAudit(
            sizes,
            forest.components(),
            tuple(forest.links),
            tuple(nearest),
            fractions,
            deviation,
        )
        return parts, audit
