"""Constants shared by the structural-feature global epistasis experiment on the four-protein leave-one-out design."""
from scripts.ortholog_holdout.common import (DATA, GENES, ROOT, condition_id, digest, read_csv,  # noqa: F401
                                             sources_for, write_csv)

MODEL = 'ge_structural'
LAMBDAS = (3.0, 10.0, 30.0)  # L2 strength on the free and per-column effects, chosen on source validation
PARENT = ROOT / 'results/ortholog_leave_one_out_seed42_46'
PUBLISHED = ROOT / 'results/ge_structural_ortholog_leave_one_out_seed42_46'
MATRICES = ROOT / 'data/protein_structure/residue_distance_matrices'


def implementation_sources():
    """Hashes of every file whose bytes can change a fit: this package, the parent design it reuses
    (draw logic, alignment, partition loading) and the metric code."""
    here = ROOT / 'scripts/ge_structural'
    files = [here / f'{name}.py' for name in ['common', 'features', 'model', 'prepare', 'run']]
    files += [ROOT / 'scripts' / name for name in ['ortholog_holdout/common.py', 'ortholog_holdout/prepare.py',
                                                   'ortholog_holdout/run.py', 'regression_metrics.py']]
    files += sorted(MATRICES.glob('*.csv'))
    return {str(path.relative_to(ROOT)): digest(path) for path in files}
