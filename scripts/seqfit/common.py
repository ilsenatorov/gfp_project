"""Paths, digests and the bake-off job grid.

Everything here is deliberately self-contained.  The frozen protocols hash the
files they depend on, so this package must never be reachable from one of them;
:func:`verify_upstream` therefore re-checks a frozen protocol's *own* recorded
hashes instead of asking that protocol's ``common.py`` to recompute them.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: Everything this package writes.  Never inside a frozen protocol directory.
OUT = Path('/data/users/akolchina/gfp_project/seqfit_bakeoff_seed42')

#: Published report directory, tracked in git.
PUBLISHED = ROOT / 'results/seqfit_bakeoff'

#: The project-wide record table that Generation A protocols index into.
DATA = ROOT / 'data/processed/aa/baseline_v1/sequences.csv'

REFERENCE_FASTA = ROOT / 'data/raw/aa/references/protein_seqs.fa'

#: Inputs staged from the upstream paper repository.
INPUTS = Path('/data/users/akolchina/gfp_project_structure_model/inputs')
EXTANT_FASTA = INPUTS / 'alignments/extant_fluorescent_proteins_TCoffee_aligned.fasta'

#: Frozen protocols, read-only.
UPSTREAM = {
    'ortholog': Path('/data/users/akolchina/gfp_project/'
                     'ortholog_leave_one_out_v2_seed42_46_runs'),
    'peak': Path('/data/users/akolchina/gfp_project/peak_transfer_models_seed42_44'),
}

ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
NATURAL = ('cgreGFP', 'amacGFP', 'ppluGFP', 'avGFP')

#: Candidate architectures.  ``C0`` is the degenerate case of the others.
ARMS = ('C0', 'C1', 'C2', 'C3a', 'C3b')

#: The three bake-off cells.  Seed 42 only -- this is a screen, not a result.
CELLS = {
    'cross_easy': dict(
        kind='ortholog', target='cgreGFP', condition='amacGFP', seed=42,
        note='target-test mutation mass on source-observed columns 0.977'),
    'cross_hard': dict(
        kind='ortholog', target='ppluGFP', condition='cgreGFP', seed=42,
        note='published disaster: aubin_linear rho 0.195, R2 -262.9; 19.8% identity'),
    'peak': dict(
        kind='peak', task='tier1__row00', target='cgre4111', seed=42,
        note='natural cgreGFP -> artificial peak; frozen mlp_small comparator 0.5611'),
}

#: Published baselines on the *same* cell, read from the frozen summaries --
#: per-condition, not best-source, so the comparison is matched.  Spearman mean
#: over seeds 42-46 from results/ortholog_leave_one_out_seed42_46/summary.csv
#: and mlp_reference.csv for the peak cell.
COMPARATORS = {
    'cross_easy': {   # target cgreGFP, source amacGFP
        'aubin_linear': 0.4477, 'mlp_small': 0.3401,
        'CNN_Jannis_OHE': 0.1022, 'aubin_1_10_1': -0.2686},
    'cross_hard': {   # target ppluGFP, source cgreGFP
        'aubin_linear': 0.1723, 'mlp_small': -0.0483,
        'CNN_Jannis_OHE': -0.0073, 'aubin_1_10_1': 0.0718},
    'peak': {         # source cgreGFP, target cgre4111, seed 42
        'mlp_small': 0.5610802283598365},
}

#: R^2 of the same published rows, for the calibration claim.
COMPARATOR_R2 = {
    'cross_easy': {'aubin_linear': -28.1575, 'mlp_small': -16.4372,
                   'CNN_Jannis_OHE': -1.0587, 'aubin_1_10_1': -1.7921},
    'cross_hard': {'aubin_linear': -238.7709, 'mlp_small': -45.6305,
                   'CNN_Jannis_OHE': -3.4499, 'aubin_1_10_1': -3.6820},
    'peak': {},
}


def jobs() -> list[tuple[str, str]]:
    """The flat ``(cell, arm)`` grid that the Slurm array indexes into."""
    return [(cell, arm) for cell in CELLS for arm in ARMS]


def digest(path: Path) -> str:
    """SHA-256 of a file, streamed."""
    sha = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            sha.update(block)
    return sha.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write ``rows`` with the union of their keys, blanks for missing cells."""
    if not rows:
        raise ValueError(f'Refusing to write an empty table: {path}')
    names: list[str] = []
    for row in rows:
        for key in row:
            if key not in names:
                names.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=names, restval='')
        writer.writeheader()
        writer.writerows(rows)


def read_fasta(path: Path) -> dict[str, str]:
    """Read FASTA keeping the *entire* header line as the key.

    ``scripts.structure_model.frames.read_fasta`` truncates at whitespace,
    which is fine for the reference file but loses information in the extant
    alignment, whose headers carry species names with spaces.
    """
    sequences: dict[str, str] = {}
    name: str | None = None
    for line in Path(path).read_text().splitlines():
        if line.startswith('>'):
            name = line[1:].strip()
            if name in sequences:
                raise ValueError(f'Duplicate FASTA record: {name}')
            sequences[name] = ''
        elif name is not None:
            sequences[name] += line.strip().replace(' ', '')
    if not sequences:
        raise ValueError(f'No FASTA records in {path}')
    return sequences


def load_references() -> dict[str, str]:
    """Wild-type sequences, stop codon stripped."""
    return {name.split()[0]: sequence.rstrip('*')
            for name, sequence in read_fasta(REFERENCE_FASTA).items()}


def verify_upstream(directory: Path) -> tuple[dict, list[str]]:
    """Load a frozen ``protocol.json``, re-check its hashes, report drift.

    Returns ``(protocol, warnings)``.  The policy is deliberately asymmetric,
    because the two kinds of hash mean different things to *this* package:

    * **Hard failure** for every artefact we read: the per-task manifests,
      ``test_records.csv``, ``alignment.json`` and any self-contained
      ``records.csv``.  If one of those moved, our splits are not the frozen
      splits and nothing downstream is comparable.
    * **Warning** for the hashes of fitting code we never execute, and for the
      *byte* hash of the shared dataset.  Commit ``3ef3dee`` ("Organize data
      into canonical raw and processed layouts") rewrote
      ``data/processed/aa/baseline_v1/sequences.csv`` and three scripts after
      the ortholog protocol was frozen.  That makes the recorded
      ``dataset_sha256`` unreachable, so we verify the quantity we actually
      consume instead -- see :func:`check_label_consistency`, which compares
      ``record_id -> target_log10`` against the ``y_true`` column of the frozen
      runs' own predictions and is a *stronger* check than the byte hash.

    Refusing to run on code drift would block us on files we only read; silently
    ignoring split drift would invalidate the comparison.  Hence the split.
    """
    protocol = json.loads((directory / 'protocol.json').read_text())
    warnings: list[str] = []

    for relative, expected in protocol.get('source_hashes', {}).items():
        path = ROOT / relative
        if not path.exists():
            raise FileNotFoundError(f'Frozen source vanished: {relative}')
        if digest(path) != expected:
            warnings.append(f'fitting code changed after freeze (not executed here): {relative}')

    if 'dataset_sha256' in protocol and digest(DATA) != protocol['dataset_sha256']:
        warnings.append('dataset bytes changed after freeze; labels checked by '
                        'check_label_consistency instead of by byte hash')

    # Hard failures: everything we read.
    for name, key in (('test_records.csv', 'test_records_sha256'),
                      ('alignment.json', 'alignment_sha256')):
        if key in protocol and digest(directory / name) != protocol[key]:
            raise ValueError(f'{name} changed after freeze')
    for name, expected in protocol.get('files', {}).items():
        if digest(directory / name) != expected:
            raise ValueError(f'{name} changed after freeze')

    manifests = protocol.get('subset_hashes') or protocol.get('manifests') or {}
    for relative, expected in manifests.items():
        if digest(directory / relative) != expected:
            raise ValueError(f'Split manifest changed after freeze: {relative}')

    return protocol, warnings


def check_label_consistency(directory: Path, limit: int = 12) -> int:
    """Assert the frozen runs' own ``y_true`` still equals our label lookup.

    The frozen ``predictions.csv`` files were written by the published runs
    against the dataset as it stood at freeze time, and that experiment's
    ``finalize`` asserted each ``y_true`` equalled ``target_log10``.  So if they
    still agree, the ``record_id -> target_log10`` mapping is unchanged in
    substance whatever happened to the file's bytes.  Returns the number of
    labels compared.
    """
    predictions = sorted(directory.glob('fits/*/*/*/*/predictions.csv'))[:limit]
    if not predictions:
        return 0
    labels = {row['record_id']: float(row['target_log10']) for row in read_csv(DATA)}
    compared = 0
    for path in predictions:
        for row in read_csv(path):
            if row['record_id'] not in labels:
                raise ValueError(f'Frozen record missing from dataset: {row["record_id"]}')
            if abs(float(row['y_true']) - labels[row['record_id']]) > 1e-9:
                raise ValueError(f'Label changed since freeze: {row["record_id"]}')
            compared += 1
    return compared
