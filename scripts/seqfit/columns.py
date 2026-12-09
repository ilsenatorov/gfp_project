"""The shared alignment frame, mutation extraction and coverage audits.

Every arm needs the same two things from a record: which *alignment column*
each of its substitutions sits in, and what the substitution is.  Columns are
read from the frozen per-protocol ``alignment.json`` -- a cgreGFP-anchored
BLOSUM62 star alignment -- so the frame is the artefact the protocol's
``alignment_sha256`` guarantees, not a file we re-derive.

Mutations are obtained by diffing a record's ``sequence`` against its own
gene's wild type, never by parsing the ``genotype`` string.  The diff is then
checked against the recorded ``n_mutations``, which turns the parser into a
round-trip test on real data.
"""

from __future__ import annotations

import collections
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

from scripts.seqfit.common import load_references

#: A substitution: zero-based position in the gene's own reference, plus residues.
Mutation = collections.namedtuple('Mutation', 'position wt mut column')


@dataclass(frozen=True)
class Frame:
    """An alignment frame plus the references it maps into it."""

    length: int
    mapping: dict[str, tuple[int, ...]]
    references: dict[str, str]
    method: str

    def column(self, gene: str, position: int) -> int:
        return self.mapping[gene][position]

    def reference(self, gene: str) -> str:
        """The gene's wild type, falling back to cgreGFP for pseudo-genes."""
        if gene in self.references:
            return self.references[gene]
        if len(self.mapping[gene]) == len(self.references['cgreGFP']):
            return self.references['cgreGFP']
        raise KeyError(f'No reference for {gene}')

    def extract(self, gene: str, sequence: str) -> list[Mutation]:
        """Substitutions of ``sequence`` against ``gene``'s own wild type."""
        reference = self.reference(gene)
        if len(sequence) != len(reference):
            raise ValueError(
                f'{gene}: sequence length {len(sequence)} != reference {len(reference)}')
        row = self.mapping[gene]
        return [Mutation(i, wt, mut, row[i])
                for i, (wt, mut) in enumerate(zip(reference, sequence)) if wt != mut]

    def rebuild(self, gene: str, mutations: list[Mutation]) -> str:
        """Inverse of :meth:`extract`, for the round-trip assertion."""
        residues = list(self.reference(gene))
        for mutation in mutations:
            if residues[mutation.position] != mutation.wt:
                raise ValueError(f'{gene}: wild type mismatch at {mutation.position}')
            residues[mutation.position] = mutation.mut
        return ''.join(residues)


def load_frame(directory: Path) -> Frame:
    """Read and fully validate a frozen ``alignment.json``."""
    payload = json.loads((directory / 'alignment.json').read_text())
    references = load_references()
    length = int(payload['length'])
    mapping = {gene: tuple(int(c) for c in row)
               for gene, row in payload['mapping'].items()}
    aligned = payload.get('aligned_wildtypes', {})

    for gene, row in mapping.items():
        if len(set(row)) != len(row):
            raise ValueError(f'{gene}: alignment mapping is not injective')
        if any(not 0 <= column < length for column in row):
            raise ValueError(f'{gene}: alignment column out of range')
        if gene in references and len(row) != len(references[gene]):
            raise ValueError(
                f'{gene}: mapping length {len(row)} != reference {len(references[gene])}')
        if gene in aligned and gene in references:
            if aligned[gene].replace('-', '') != references[gene]:
                raise ValueError(f'{gene}: aligned wild type does not match the reference')

    # Every cgre-family landscape shares cgreGFP's frame by construction.
    cgre = mapping.get('cgreGFP')
    for gene, row in mapping.items():
        if gene.startswith('cgre') and row != cgre:
            raise ValueError(f'{gene}: expected cgreGFP\'s frame, got a different mapping')

    return Frame(length=length, mapping=mapping, references=references,
                 method=payload.get('method', 'unknown'))


# --------------------------------------------------------------------------- #
# Coverage audits.  Reported for every fit, never assumed.
# --------------------------------------------------------------------------- #

def column_counts(records: list[dict], frame: Frame) -> collections.Counter:
    """How many source substitutions land in each alignment column."""
    counts: collections.Counter = collections.Counter()
    for record in records:
        for mutation in frame.extract(record['gene'], record['sequence']):
            counts[mutation.column] += 1
    return counts


def pair_counts(records: list[dict], frame: Frame) -> collections.Counter:
    """How often each unordered pair of columns is co-mutated."""
    counts: collections.Counter = collections.Counter()
    for record in records:
        columns = sorted(m.column for m in frame.extract(record['gene'], record['sequence']))
        for a, b in itertools.combinations(columns, 2):
            counts[(a, b)] += 1
    return counts


def column_coverage(target: list[dict], source: collections.Counter,
                    frame: Frame, minimum: int = 1) -> dict:
    """Fraction of target substitution mass sitting on observed columns."""
    total = covered = 0
    for record in target:
        for mutation in frame.extract(record['gene'], record['sequence']):
            total += 1
            covered += source.get(mutation.column, 0) >= minimum
    return dict(target_mutations=total,
                target_mutation_mass_on_source_observed_columns=
                covered / total if total else 0.0)


def pair_coverage(target: list[dict], source: collections.Counter,
                  frame: Frame, minimum: int = 1) -> dict:
    """Fraction of target co-mutated pair mass sitting on observed pairs."""
    total = covered = 0
    for record in target:
        columns = sorted(m.column for m in frame.extract(record['gene'], record['sequence']))
        for pair in itertools.combinations(columns, 2):
            total += 1
            covered += source.get(pair, 0) >= minimum
    return dict(target_pairs=total,
                target_pair_mass_on_source_observed_pairs=
                covered / total if total else 0.0)


def covered_mask(target: list[dict], source: collections.Counter,
                 frame: Frame, minimum: int = 1) -> list[bool]:
    """True where *every* substitution of a target record is on a seen column."""
    out = []
    for record in target:
        mutations = frame.extract(record['gene'], record['sequence'])
        out.append(all(source.get(m.column, 0) >= minimum for m in mutations))
    return out
