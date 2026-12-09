"""Invariants for the sequence-only bake-off package.

These are the first tests over the shared alignment-frame logic in this
repository; ``scripts/structure_model/`` remains untested, so they are written
against ``scripts/seqfit/`` rather than retrofitted there, which keeps the
published structure-model numbers untouched.
"""

from __future__ import annotations

import collections
import itertools
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from scripts.seqfit import arms as A
from scripts.seqfit import context as C
from scripts.seqfit import coupling as K
from scripts.seqfit import effects as E
from scripts.seqfit import features as F
from scripts.seqfit import link
from scripts.seqfit.columns import load_frame
from scripts.seqfit.common import (ALPHABET, DATA, NATURAL, ROOT, UPSTREAM,
                                   load_references, read_csv)

ORTHOLOG = UPSTREAM['ortholog']
PEAK = UPSTREAM['peak']


class FrameTests(unittest.TestCase):
    """The alignment frame is read from a hashed artefact and fully checked."""

    @classmethod
    def setUpClass(cls):
        cls.frames = {'ortholog': load_frame(ORTHOLOG), 'peak': load_frame(PEAK)}
        cls.references = load_references()

    def test_mapping_is_injective_and_round_trips(self):
        for name, frame in self.frames.items():
            for gene, row in frame.mapping.items():
                with self.subTest(frame=name, gene=gene):
                    self.assertEqual(len(set(row)), len(row))
                    inverse = {column: position for position, column in enumerate(row)}
                    for position, column in enumerate(row):
                        self.assertEqual(inverse[column], position)
                    self.assertTrue(all(0 <= c < frame.length for c in row))

    def test_mapping_length_matches_the_reference(self):
        for name, frame in self.frames.items():
            for gene, row in frame.mapping.items():
                if gene in frame.references:
                    with self.subTest(frame=name, gene=gene):
                        self.assertEqual(len(row), len(frame.references[gene]))

    def test_alignment_length_is_read_not_assumed(self):
        """Both frozen frames happen to be 261 wide; assert, never hard-code."""
        for name, frame in self.frames.items():
            payload = json.loads(
                (UPSTREAM[name] / 'alignment.json').read_text())
            self.assertEqual(frame.length, payload['length'])

    def test_every_cgre_landscape_shares_cgreGFP_frame(self):
        frame = self.frames['peak']
        cgre = frame.mapping['cgreGFP']
        family = [g for g in frame.mapping if g.startswith('cgre')]
        self.assertGreater(len(family), 10)
        for gene in family:
            with self.subTest(gene=gene):
                self.assertEqual(frame.mapping[gene], cgre)

    def test_mutation_round_trip_at_every_reference_length(self):
        """Extracting then reapplying substitutions reproduces the sequence."""
        frame = self.frames['ortholog']
        rows = read_csv(DATA)
        by_gene = collections.defaultdict(list)
        for row in rows:
            if row['gene'] in NATURAL:
                by_gene[row['gene']].append(row)
        lengths = {len(self.references[gene]) for gene in NATURAL}
        self.assertEqual(lengths, {222, 235, 238})

        random.seed(42)
        for gene in NATURAL:
            sample = random.sample(by_gene[gene], 300)
            with self.subTest(gene=gene, length=len(self.references[gene])):
                for record in sample:
                    mutations = frame.extract(gene, record['sequence'])
                    self.assertEqual(frame.rebuild(gene, mutations), record['sequence'])
                    for mutation in mutations:
                        self.assertEqual(self.references[gene][mutation.position],
                                         mutation.wt)

    def test_a_single_perturbation_moves_exactly_one_column(self):
        frame = self.frames['ortholog']
        reference = self.references['cgreGFP']
        position = 13
        replacement = 'A' if reference[position] != 'A' else 'G'
        mutated = reference[:position] + replacement + reference[position + 1:]
        mutations = frame.extract('cgreGFP', mutated)
        self.assertEqual(len(mutations), 1)
        self.assertEqual(mutations[0].column, frame.column('cgreGFP', position))


class DescriptorTests(unittest.TestCase):
    """Descriptors must be deterministic, finite and blind to protein identity."""

    @classmethod
    def setUpClass(cls):
        cls.frame = load_frame(ORTHOLOG)
        cls.tensors, cls.manifest = F.build(cls.frame)
        cls.index = {name: i for i, name in enumerate(F.DESCRIPTOR_NAMES)}

    def test_sixteen_named_columns_all_finite(self):
        self.assertEqual(len(F.DESCRIPTOR_NAMES), 16)
        for gene, block in self.tensors.items():
            with self.subTest(gene=gene):
                self.assertEqual(block.shape[1:], (20, 16))
                self.assertTrue(np.isfinite(block).all())

    def test_determinism(self):
        again, _ = F.build(self.frame)
        for gene in self.tensors:
            with self.subTest(gene=gene):
                self.assertTrue(np.array_equal(self.tensors[gene], again[gene]))

    def test_chemistry_block_cannot_encode_protein_identity(self):
        """Identical (wt, mut) pairs get identical chemistry in every protein."""
        chemistry = [self.index[name] for name in
                     ('blosum62', 'd_hydropathy', 'd_volume', 'd_charge',
                      'd_flexibility', 'mut_proline', 'mut_glycine', 'wt_glycine',
                      'd_aromatic')]
        seen: dict[tuple[str, str], np.ndarray] = {}
        for gene, block in self.tensors.items():
            reference = self.frame.reference(gene)
            for position, wt in enumerate(reference):
                for j, mut in enumerate(ALPHABET):
                    key = (wt, mut)
                    row = block[position, j, chemistry]
                    if key in seen:
                        self.assertTrue(np.allclose(seen[key], row, atol=0, rtol=0),
                                        f'{key} differs between proteins')
                    else:
                        seen[key] = row

    def test_pssm_columns_are_populated_for_all_four_proteins(self):
        """Regression test for the extant-MSA lookup defect.

        ``scripts/structure_model/extra_features.py:62`` matches proteins by
        exact ungapped string equality, which fails for amacGFP (present as
        ``GFPxm``, Hamming 3) and avGFP (our reference is the F64L variant), so
        all three PSSM columns are silently zero for half the natural proteins.
        """
        for gene in NATURAL:
            with self.subTest(gene=gene):
                self.assertTrue(self.manifest['pssm_resolved'][gene])
                for name in ('pssm_wt', 'pssm_mut', 'pssm_entropy'):
                    column = self.tensors[gene][:, :, self.index[name]]
                    self.assertGreater(float(np.abs(column).sum()), 0.0,
                                       f'{gene}/{name} is identically zero')
                missing = self.tensors[gene][:, :, self.index['pssm_missing']]
                self.assertEqual(float(missing.sum()), 0.0)

    def test_load_column_is_a_constant_one(self):
        for gene, block in self.tensors.items():
            with self.subTest(gene=gene):
                self.assertTrue(np.all(block[:, :, self.index['load']] == 1.0))


class ArmTests(unittest.TestCase):
    """Each arm's arithmetic, checked against an independent computation."""

    @classmethod
    def setUpClass(cls):
        cls.frame = load_frame(PEAK)
        cls.tensors, _ = F.build(cls.frame)
        rows = [r for r in read_csv(PEAK / 'records.csv')
                if r['gene'] == 'cgreGFP' and r['split'] != 'test']
        random.seed(0)
        cls.records = random.sample(rows, 1500)
        cls.bundle = A.encode(cls.records, cls.frame, cls.tensors)
        cls.y = A.labels(cls.records)

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_summed_load_equals_mutation_count(self):
        summed = self.bundle.summed_z()
        self.assertTrue(np.allclose(summed[:, -1], self.bundle.n_mutations))

    def test_c0_phi_is_exactly_the_linear_form(self):
        arm = A.Additive(self.bundle.n_features).double()
        with torch.no_grad():
            arm.weight.copy_(torch.randn(self.bundle.n_features, dtype=torch.float64))
            arm.bias.copy_(torch.tensor(0.37, dtype=torch.float64))
            phi = arm(A.Arm.batch(self.bundle)).numpy()
        expected = self.bundle.summed_z() @ arm.weight.detach().numpy() + 0.37
        self.assertTrue(np.allclose(phi, expected, atol=1e-12))

    def test_ridge_solves_its_normal_equations(self):
        rng = np.random.default_rng(0)
        x, alpha = rng.normal(size=(200, 6)), 2.5
        y = x @ rng.normal(size=6) + 1.75
        weights, bias = link.fit_ridge(x, y, alpha)
        centre, offset = x.mean(0), y.mean()
        xc, yc = x - centre, y - offset
        residual = (xc.T @ xc + alpha * np.eye(6)) @ weights - xc.T @ yc
        self.assertLess(float(np.abs(residual).max()), 1e-10)
        self.assertAlmostEqual(bias, offset - float(centre @ weights), places=12)

    def test_c1_falls_back_to_the_descriptor_prior_on_unseen_columns(self):
        """A column the source never mutated must get *exactly* the prior.

        Any deviation would mean information reached that column from
        somewhere other than the fitted prior.
        """
        table = E.EffectTable(self.bundle, self.y, kappa=10.0,
                              n_columns=self.frame.length)
        held_out = sorted(table.observed_columns)[:5]
        for column in held_out:
            table.column.pop(column, None)
            table.observed_columns.discard(column)
        for key in [k for k in table.column_mut if k[0] in held_out]:
            table.column_mut.pop(key)
        for key in [k for k in table.column_wt_mut if k[0] in held_out]:
            table.column_wt_mut.pop(key)

        root = self.bundle.z @ table.root_weight + table.root_bias
        looked_up = table.lookup(self.bundle)
        touched = [m for m, c in enumerate(self.bundle.columns.tolist())
                   if c in held_out]
        self.assertGreater(len(touched), 0)
        for m in touched:
            self.assertEqual(looked_up[m], root[m])

    def test_c3a_collapsed_quadratic_equals_the_explicit_pair_sum(self):
        arm = K.RankOneCoupling(self.bundle.n_features, self.frame.length).double()
        with torch.no_grad():
            arm.u.copy_(torch.randn(self.frame.length, dtype=torch.float64))
            arm.weight.zero_()
        with torch.no_grad():
            phi = arm(K.RankOneCoupling.batch(self.bundle)).numpy()
        u = arm.u.detach().numpy()
        grouped: dict[int, list[int]] = collections.defaultdict(list)
        for m, record in enumerate(self.bundle.index.tolist()):
            grouped[record].append(int(self.bundle.columns[m]))
        expected = np.zeros(self.bundle.n_records)
        for record, columns in grouped.items():
            expected[record] = sum(u[a] * u[b] for a, b
                                   in itertools.combinations(sorted(columns), 2))
        self.assertTrue(np.allclose(phi, expected, atol=1e-12))

    def test_c3a_pair_term_vanishes_on_single_mutants(self):
        arm = K.RankOneCoupling(self.bundle.n_features, self.frame.length).double()
        with torch.no_grad():
            arm.u.copy_(torch.randn(self.frame.length, dtype=torch.float64))
            arm.weight.zero_()
            phi = arm(K.RankOneCoupling.batch(self.bundle)).numpy()
        singles = self.bundle.n_mutations <= 1
        self.assertGreater(int(singles.sum()), 0)
        self.assertTrue(np.allclose(phi[singles], 0.0, atol=1e-12))

    def test_c3b_ignores_pairs_below_the_observation_threshold(self):
        vocabulary = K.pair_vocabulary(self.bundle, minimum=K.MIN_PAIR_OBSERVATIONS)
        counts: collections.Counter = collections.Counter()
        grouped: dict[int, list[int]] = collections.defaultdict(list)
        for m, record in enumerate(self.bundle.index.tolist()):
            grouped[record].append(int(self.bundle.columns[m]))
        for columns in grouped.values():
            for pair in itertools.combinations(sorted(columns), 2):
                counts[pair] += 1
        for pair, count in counts.items():
            if count < K.MIN_PAIR_OBSERVATIONS:
                self.assertNotIn(pair, vocabulary)
        for pair in vocabulary:
            self.assertGreaterEqual(counts[pair], K.MIN_PAIR_OBSERVATIONS)

        records, pairs = K.pair_design(self.bundle, vocabulary)
        self.assertEqual(len(records), len(pairs))
        if len(vocabulary):
            self.assertLess(int(pairs.max()), len(vocabulary))

    def test_c2_needs_no_alignment_column(self):
        """C2's window features are a function of position and sequence only."""
        windows = C.windows(self.bundle, self.frame)
        self.assertEqual(windows.shape, (len(self.bundle.index), C.WIDTH))
        self.assertTrue((windows >= 0).all() and (windows <= C.PAD).all())
        reference = self.frame.reference('cgreGFP')
        m = 0
        position = int(self.bundle.positions[m])
        centre = windows[m, C.RADIUS]
        self.assertEqual(ALPHABET[centre], reference[position])


class SigmoidTests(unittest.TestCase):
    """The readout has no clamp, and monotone rescaling cannot change ranks."""

    def setUp(self):
        torch.manual_seed(42)

    def test_readout_stays_inside_the_training_range(self):
        """The sigmoid bounds predictions by construction, with no clamp.

        Extreme inputs saturate, and ``lo + span * sigmoid(-80)`` rounds to
        exactly ``lo`` in float64, so the bound is the closed interval.
        """
        arm = A.Additive(3).double()
        model = link.Readout(arm, lo=1.0, hi=5.0).double()
        batch = dict(summed_z=torch.randn(50, 3, dtype=torch.float64) * 8,
                     n_mutations=torch.ones(50, dtype=torch.float64))
        with torch.no_grad():
            arm.weight.copy_(torch.tensor([3.0, -2.0, 1.0], dtype=torch.float64))
            out = model(batch).numpy()
        self.assertTrue((out >= 1.0).all() and (out <= 5.0).all())

        # Strictly increasing in phi, so ranks are the arm's ranks.
        with torch.no_grad():
            arm.weight.copy_(torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64))
            small = dict(summed_z=torch.tensor([[-1.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]],
                                               dtype=torch.float64),
                         n_mutations=torch.ones(3, dtype=torch.float64))
            values = model(small).numpy()
        self.assertTrue(values[0] < values[1] < values[2])

    def test_constant_labels_are_refused(self):
        arm_factory = lambda: A.Additive(2)
        batch = dict(summed_z=torch.zeros(10, 2, dtype=torch.float64),
                     n_mutations=torch.ones(10, dtype=torch.float64))
        with self.assertRaises(ValueError):
            link.fit(arm_factory, batch, np.ones(10), batch, np.ones(10))


class FreezeSafetyTests(unittest.TestCase):
    """This package must be unable to invalidate any frozen protocol."""

    def test_no_seqfit_file_is_hashed_by_a_frozen_protocol(self):
        base = Path('/data/users/akolchina/gfp_project')
        protocols = sorted(base.glob('*/protocol.json'))
        self.assertGreater(len(protocols), 5)
        for path in protocols:
            payload = json.loads(path.read_text())
            for relative in payload.get('source_hashes', {}):
                with self.subTest(protocol=path.parent.name, source=relative):
                    self.assertNotIn('seqfit', relative)

    def test_frozen_split_manifests_still_verify(self):
        from scripts.seqfit.common import verify_upstream
        for name, directory in UPSTREAM.items():
            with self.subTest(protocol=name):
                protocol, warnings = verify_upstream(directory)
                self.assertIn('seeds', protocol)
                self.assertIsInstance(warnings, list)

    def test_label_lookup_matches_the_frozen_runs(self):
        from scripts.seqfit.common import check_label_consistency
        self.assertGreater(check_label_consistency(ORTHOLOG, limit=2), 1000)


class SentinelTests(unittest.TestCase):
    """A completed fit is a no-op; a fit from another protocol is an error."""

    def test_stale_sentinel_is_rejected(self):
        from scripts.seqfit import bakeoff
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'protocol.json').write_text('{"seed": 42}')
            fit = out / 'fits' / 'cross_easy' / 'C0'
            fit.mkdir(parents=True)
            (fit / 'complete.json').write_text(json.dumps(
                {'protocol_sha256': 'not-the-right-hash'}))
            with mock.patch.object(bakeoff, 'OUT', out):
                with self.assertRaises(ValueError):
                    bakeoff.run(0)

    def test_matching_sentinel_short_circuits(self):
        from scripts.seqfit import bakeoff
        from scripts.seqfit.common import digest
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / 'protocol.json').write_text('{"seed": 42}')
            fit = out / 'fits' / 'cross_easy' / 'C0'
            fit.mkdir(parents=True)
            (fit / 'complete.json').write_text(json.dumps(
                {'protocol_sha256': digest(out / 'protocol.json')}))
            with mock.patch.object(bakeoff, 'OUT', out):
                bakeoff.run(0)   # must return without fitting anything


if __name__ == '__main__':
    unittest.main()


class SaddlePointTests(unittest.TestCase):
    """The multiplicative arms must not be frozen at their initialisation.

    C3a's pairwise gradient is ``S * count_c - u_c * count_c``, identically
    zero when every ``u`` is zero; C2's window parameters are multiplied by
    ``w . z``, whose gradient vanishes when ``w`` is zero.  Both would report
    "the extra term does not help" without ever having been fitted.
    """

    @classmethod
    def setUpClass(cls):
        cls.frame = load_frame(PEAK)
        cls.tensors, _ = F.build(cls.frame)
        rows = [r for r in read_csv(PEAK / 'records.csv')
                if r['gene'] == 'cgreGFP' and r['split'] != 'test']
        random.seed(1)
        cls.records = random.sample(rows, 800)
        cls.bundle = A.encode(cls.records, cls.frame, cls.tensors)
        cls.y = A.labels(cls.records)

    def test_rank_one_coupling_gradient_vanishes_at_the_origin(self):
        """Documents the defect, so a future refactor cannot reintroduce it."""
        arm = K.RankOneCoupling(self.bundle.n_features, self.frame.length).double()
        with torch.no_grad():
            arm.u.zero_()
            arm.weight.zero_()
        phi = arm(K.RankOneCoupling.batch(self.bundle))
        phi.sum().backward()
        self.assertTrue(torch.allclose(arm.u.grad, torch.zeros_like(arm.u.grad)))

    def test_rank_one_coupling_is_perturbed_off_the_saddle(self):
        torch.manual_seed(42)
        arm = K.RankOneCoupling(self.bundle.n_features, self.frame.length).double()
        self.assertGreater(float(arm.u.abs().max()), 0.0)
        phi = arm(K.RankOneCoupling.batch(self.bundle))
        phi.sum().backward()
        self.assertGreater(float(arm.u.grad.abs().max()), 0.0)

    def test_local_context_window_receives_gradient(self):
        torch.manual_seed(42)
        init = link.warm_start(self.bundle.summed_z(), self.y,
                               float(self.y.min()), float(self.y.max()))
        arm = C.LocalContext(self.bundle.n_features, init).double()
        phi = arm(C.LocalContext.batch(self.bundle, self.frame))
        phi.sum().backward()
        self.assertGreater(float(arm.window.grad.abs().max()), 0.0)
        self.assertGreater(float(arm.weight.abs().max()), 0.0)

    def test_warm_start_inverts_the_link(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        phi = link.inverse_link(y, 1.0, 4.0)
        recovered = 1.0 + 3.0 / (1.0 + np.exp(-phi))
        self.assertTrue(np.allclose(recovered, np.clip(y, 1.0 + 3e-6, 4.0 - 3e-6),
                                    atol=1e-5))


class DecisionRuleTests(unittest.TestCase):
    """The pre-registered rule is applied mechanically, not narrated."""

    @staticmethod
    def _row(arm, cell, spearman, params, seconds=1.0):
        return dict(arm=arm, cell=cell, spearman=spearman,
                    n_parameters=params, fit_seconds=seconds)

    def test_cheaper_arm_wins_a_near_tie(self):
        from scripts.seqfit.bakeoff import apply_decision_rule
        rows = [self._row('C0', 'a', 0.55, 17), self._row('C0', 'b', 0.55, 17),
                self._row('C3b', 'a', 0.56, 3000), self._row('C3b', 'b', 0.56, 3000)]
        decision = apply_decision_rule(rows)
        self.assertEqual(decision['leader'], 'C3b')
        self.assertEqual(decision['choice'], 'C0')

    def test_clear_winner_is_not_undercut_by_a_small_arm(self):
        from scripts.seqfit.bakeoff import apply_decision_rule
        rows = [self._row('C0', 'a', 0.30, 17), self._row('C3b', 'a', 0.60, 3000)]
        decision = apply_decision_rule(rows)
        self.assertEqual(decision['choice'], 'C3b')

    def test_variable_arm_size_is_averaged_not_collapsed(self):
        """C3b's size depends on observed pairs and differs per cell.

        Taking a single row's count -- whichever happened to be last -- made the
        tiebreaker compare 28 parameters instead of ~2,000 and silently skip.
        """
        from scripts.seqfit.bakeoff import apply_decision_rule
        rows = [self._row('C0', 'a', 0.55, 17), self._row('C0', 'b', 0.55, 17),
                self._row('C3b', 'a', 0.56, 4000), self._row('C3b', 'b', 0.56, 28)]
        decision = apply_decision_rule(rows)
        self.assertAlmostEqual(decision['parameters']['C3b'], 2014.0)
        self.assertEqual(decision['parameter_range']['C3b'], (28, 4000))
        self.assertEqual(decision['choice'], 'C0')
