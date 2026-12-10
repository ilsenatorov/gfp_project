import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.ge_structural import model as M
from scripts.ge_structural.features import token_features
from scripts.ge_structural.run import fit_job


class GEStructuralTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(0)

    def test_tokenise_shares_tokens_across_proteins_in_the_same_column(self):
        mapping = {'cgreGFP': {5: 0, 9: 1}, 'amacGFP': {7: 0, 12: 2}}
        rows = [{'gene': 'cgreGFP', 'genotype': 'A5D'}, {'gene': 'amacGFP', 'genotype': 'A7D'},
                {'gene': 'cgreGFP', 'genotype': 'wt'}]
        aligned, owner = M.tokenise(rows, mapping)
        self.assertEqual(aligned, ['A0D', 'A0D', 'wt'])
        self.assertEqual(owner['A0D'], ('cgreGFP', 5))  # first occurrence keeps its own structure

    def test_feature_columns_are_one_hot_and_z_scored(self):
        owner = {'A10D': ('cgreGFP', 10), 'V60L': ('cgreGFP', 60)}
        F = token_features(['A10D', 'V60L'], owner, columns=235)
        self.assertEqual(F.shape, (2, 46))
        self.assertAlmostEqual(F[0, 0], 1.0)   # wild-type A one-hot (AAS[0] = 'A')
        self.assertAlmostEqual(F[0, 22], 1.0)  # mutant D one-hot (20 + AAS.index('D') = 22)
        np.testing.assert_allclose(F[:, 40:].mean(0), 0, atol=1e-8)

    def test_recovers_a_known_effect_from_synthetic_data(self):
        import scipy.sparse as sp
        rng = np.random.default_rng(0); n_tok, n = 80, 2000
        w = rng.normal(0, 1, n_tok); r, c = [], []
        for i in range(n):
            for t in rng.choice(n_tok, rng.integers(1, 4), replace=False): r.append(i); c.append(t)
        T = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n_tok))
        phi = T @ w; phi = (phi - phi.mean()) / phi.std()
        y = 1.0 + 2.0 / (1 + np.exp(-(2.0 * phi + 0.3))) + rng.normal(0, 0.05, n)
        u = rng.random(n); tr, va, te = u < .6, (u >= .6) & (u < .8), u >= .8
        F = rng.normal(size=(n_tok, 46))
        m, pred, _ = M.fit(T, y, np.zeros(n, int), tr, va, 1, F, lam=0.03, prior=False)
        self.assertGreater(abs(np.corrcoef(m.effects().detach().numpy(), w)[0, 1]), 0.9)
        self.assertGreater(M.r2(y[te], pred[te]), 0.9)

    def test_predict_refuses_an_out_of_vocabulary_target(self):
        rng = np.random.default_rng(2)
        rel = [':'.join(f'A{p}D' for p in sorted(set(rng.integers(0, 10, rng.integers(1, 3))))) or 'wt' for _ in range(60)]
        T, toks = M.design(rel); y = rng.normal(size=len(rel))
        tr = np.arange(60) < 40; va = ~tr
        m, _, _ = M.fit(T, y, np.zeros(60, int), tr, va, 1, np.zeros((len(toks), 46)), lam=0.3, prior=False)
        import scipy.sparse as sp
        empty = sp.csr_matrix((3, len(toks)))  # several rows, none carrying any mutation token
        with self.assertRaises(AssertionError):
            M.predict(m, empty)

    def test_end_to_end_fit_on_synthetic_two_protein_data(self):
        """fit_job on made-up rows, as scripts.ge_structural.run would call it, with no network and no real GFP data"""
        mapping = {'P1': {i: i for i in range(20)}, 'P2': {i: i for i in range(20)}}
        rng = np.random.default_rng(1); rows = []
        for gene in ('P1', 'P2'):
            for i in range(300):
                muts = sorted(set(rng.integers(0, 20, size=rng.integers(1, 3))))
                genotype = ':'.join(f'A{p}D' for p in muts) or 'wt'
                rows.append(dict(record_id=f'{gene}:{i}', gene=gene, genotype=genotype,
                                 target_log10=float(len(muts)) + rng.normal(0, 0.1)))
        partitions = dict(train=rows[:400], validation=rows[400:520], test=[r for r in rows if r['gene'] == 'P2'][:40])
        alignment = dict(mapping=mapping, length=20)
        import unittest.mock as mock
        with mock.patch('scripts.ge_structural.features.structure', return_value=(np.zeros(20), np.zeros(20))):
            fitted, predictions, history, lam, fit_rows, ids = fit_job(partitions, alignment, ['P1'], seed=0,
                                                                       lambdas=(3.0, 10.0), steps=200)
        self.assertEqual(set(predictions), {'validation', 'test'})
        self.assertTrue(np.isfinite(predictions['test']).all())
        self.assertIn(lam, (3.0, 10.0))
        self.assertEqual(len(history), 2)


if __name__ == '__main__':
    unittest.main()
