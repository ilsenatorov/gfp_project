"""Coordinate frames shared by every gene in the project.

Three numbering systems appear in the inputs.  Their relationship was derived
empirically from the two tables that carry *both* a native and a pseudo
genotype for the same substitution, and verified on 6,552 independent tokens:

    sequence index (0-based into the gene's own reference) == native position
    alignment column (0-based into the T-Coffee row)       == pseudo position

Both published numbering systems are therefore zero-based, which agrees with
``scripts/prepare_data.py`` applying zero-based ``A123B`` substitution tokens.
Nothing here assumes that rule; :func:`audit` re-derives and asserts it.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUTS = Path('/data/users/akolchina/gfp_project_structure_model/inputs')

REFERENCE_FASTA = ROOT / 'data/raw/aa/references/protein_seqs.fa'
ALIGNMENT_FASTA = INPUTS / 'alignments/avGFP_amacGFP_cgreGFP_ppluGFP2__protein_sequences_TCoffee_aligned.fasta'
DDG_TABLE = INPUTS / 'ddG_predictions.csv'
BLACK_DOTS = ROOT / 'data/processed/aa/predictions.csv'

#: Gene name -> its row in the four-protein T-Coffee alignment.
ALIGNED_ROW = {'cgreGFP': 'cgreGFP', 'amacGFP': 'amacGFP',
               'avGFP': 'avGFP', 'ppluGFP': 'ppluGFP2'}

#: Short gene labels used by the black-dot table.
BLACK_DOT_GENE = {'cgre': 'cgreGFP', 'amac': 'amacGFP', 'pplu': 'ppluGFP'}

#: Natural proteins that own a structure and an alignment row.
NATURAL = ('cgreGFP', 'amacGFP', 'ppluGFP', 'avGFP')

GENOTYPE = re.compile(r'^([A-Z])(\d+)([A-Z])$')
ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'


def read_fasta(path: Path) -> dict[str, str]:
    """Read a FASTA file into an ordered ``{name: sequence}`` mapping."""
    sequences: dict[str, str] = {}
    name: str | None = None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith('>'):
            name = line[1:].split()[0]
            if name in sequences:
                raise ValueError(f'Duplicate FASTA record: {name}')
            sequences[name] = ''
        elif name is not None:
            line = line.replace(' ', '')
            if line:
                sequences[name] += line
    if not sequences:
        raise ValueError(f'No FASTA records in {path}')
    return sequences


def load_references() -> dict[str, str]:
    """Project reference sequences, terminal stop codon removed."""
    references = {k: v.rstrip('*') for k, v in read_fasta(REFERENCE_FASTA).items()}
    for gene, sequence in references.items():
        bad = set(sequence) - set(ALPHABET)
        if bad:
            raise ValueError(f'{gene} reference holds non-canonical residues {sorted(bad)}')
    return references


def structure_gene(gene: str) -> str:
    """The protein whose structure and alignment row describe ``gene``.

    Every artificial peak and Mini is a distant cgreGFP genotype of the same
    length, so they all share the cgreGFP structure and alignment row.
    """
    if gene in ALIGNED_ROW:
        return gene
    if gene.startswith('cgre') or gene == 'Minis':
        return 'cgreGFP'
    raise KeyError(f'No structural reference is defined for {gene}')


def parse_genotype(token: str) -> tuple[str, int, str]:
    """Split a single ``A123B`` substitution token into (wt, position, mut)."""
    match = GENOTYPE.match(token.strip())
    if not match:
        raise ValueError(f'Malformed substitution token: {token!r}')
    wt, position, mut = match.groups()
    return wt, int(position), mut


@dataclass(frozen=True)
class Frame:
    """Index maps for one protein that owns an alignment row.

    ``index_to_column`` and ``column_to_index`` are both zero-based.
    """

    gene: str
    sequence: str
    aligned: str
    index_to_column: tuple[int, ...]
    column_to_index: dict[int, int]

    @property
    def length(self) -> int:
        return len(self.sequence)

    def column(self, index: int) -> int:
        """Alignment column of sequence index ``index``."""
        return self.index_to_column[index]


def build_frames() -> dict[str, Frame]:
    """Build a :class:`Frame` for each of the four natural proteins."""
    references = load_references()
    alignment = read_fasta(ALIGNMENT_FASTA)
    widths = {len(row) for row in alignment.values()}
    if len(widths) != 1:
        raise ValueError(f'Alignment rows have differing widths: {sorted(widths)}')

    frames: dict[str, Frame] = {}
    for gene, row_name in ALIGNED_ROW.items():
        if row_name not in alignment:
            raise KeyError(f'Alignment lacks a row named {row_name}')
        row = alignment[row_name]
        if row.replace('-', '') != references[gene]:
            raise ValueError(f'{gene}: aligned row does not ungap to the project reference')
        index_to_column: list[int] = []
        column_to_index: dict[int, int] = {}
        for column, residue in enumerate(row):
            if residue != '-':
                column_to_index[column] = len(index_to_column)
                index_to_column.append(column)
        frames[gene] = Frame(gene=gene, sequence=references[gene], aligned=row,
                             index_to_column=tuple(index_to_column),
                             column_to_index=column_to_index)
    return frames


def _check_pairs(frames: dict[str, Frame], pairs, label: str) -> dict[str, int]:
    """Assert ``native == sequence index`` and ``pseudo == alignment column``."""
    counts: dict[str, int] = {}
    for gene, native_token, pseudo_token in pairs:
        frame = frames[gene]
        wt, index, mut = parse_genotype(native_token)
        pseudo_wt, column, pseudo_mut = parse_genotype(pseudo_token)
        if (wt, mut) != (pseudo_wt, pseudo_mut):
            raise ValueError(f'{label}: {gene} {native_token}/{pseudo_token} disagree on residues')
        if not 0 <= index < frame.length:
            raise ValueError(f'{label}: {gene} {native_token} is outside the reference')
        if frame.sequence[index] != wt:
            raise ValueError(f'{label}: {gene} {native_token} expects {wt} '
                             f'but the reference holds {frame.sequence[index]}')
        if frame.column(index) != column:
            raise ValueError(f'{label}: {gene} {native_token}/{pseudo_token} '
                             f'maps to column {frame.column(index)}, not {column}')
        counts[gene] = counts.get(gene, 0) + 1
    return counts


def ddg_pairs(frames: dict[str, Frame]):
    """Yield verifiable (gene, native, pseudo) triples from the ddG table.

    ``amacV14LGFP`` is a different background and is skipped.  Seven amacGFP
    rows at native position 65 claim a wild-type ``I`` where every reference and
    both alignments hold ``Y``; they contradict the sequence data and are
    reported by :func:`audit` as dropped rather than coerced.
    """
    dropped: list[dict[str, str]] = []
    for row in csv.DictReader(DDG_TABLE.open()):
        gene = row['gene']
        if gene not in frames:
            continue
        try:
            wt, index, _ = parse_genotype(row['aa_genotype_native'])
        except ValueError:
            dropped.append(row)
            continue
        frame = frames[gene]
        if not (0 <= index < frame.length and frame.sequence[index] == wt):
            dropped.append(row)
            continue
        yield gene, row['aa_genotype_native'], row['aa_genotype_pseudo']
    ddg_pairs.dropped = dropped  # type: ignore[attr-defined]


def black_dot_pairs(frames: dict[str, Frame]):
    """Yield (gene, native, pseudo) triples from the designed-variant panel."""
    for row in csv.DictReader(BLACK_DOTS.open()):
        gene = BLACK_DOT_GENE[row['gene']]
        native = row['aa_genotype_native'].split(':')
        pseudo = row['aa_genotype_pseudo'].split(':')
        if len(native) != len(pseudo):
            raise ValueError(f'Black-dot row {row["sq_name"]} has mismatched genotype lengths')
        for native_token, pseudo_token in zip(native, pseudo):
            yield gene, native_token, pseudo_token


def audit() -> dict[str, object]:
    """Re-derive and assert the frame rule.  Raises on any inconsistency."""
    frames = build_frames()
    ddg = list(ddg_pairs(frames))
    dropped = list(getattr(ddg_pairs, 'dropped', []))
    report = {
        'alignment_width': len(next(iter(frames.values())).aligned),
        'lengths': {gene: frame.length for gene, frame in frames.items()},
        'ddg_verified': _check_pairs(frames, ddg, 'ddG'),
        'ddg_dropped': [
            {'gene': row['gene'], 'native': row['aa_genotype_native'],
             'pseudo': row['aa_genotype_pseudo'], 'reason': 'wild-type residue contradicts the reference'}
            for row in dropped],
        'black_dot_verified': _check_pairs(frames, black_dot_pairs(frames), 'black dots'),
        'rule': 'sequence index (0-based) == native position; alignment column (0-based) == pseudo position',
    }
    return report


if __name__ == '__main__':
    import json
    print(json.dumps(audit(), indent=2))
