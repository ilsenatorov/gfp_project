"""Scientific invariants of the peak characterisation: frames, distances, matching."""
import unittest
from collections import Counter

import numpy as np

from scripts.peak_characterization import geometry as G
from scripts.peak_characterization import matched_transfer as MT
from scripts.peak_characterization import shape as S
from scripts.peak_characterization.landscapes import (
    MAIN, PLATE_FILES, REFERENCE_PLATE, gain_spread, load_all, plate_gains,
    read_controls)


class LandscapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.landscapes = load_all()
        cls.length = len(cls.landscapes['cgreGFP'].wt_sequence)

    def test_every_sequence_matches_its_recorded_mutations(self):
        """local and global mutation sets must regenerate the sequence."""
        cgre = self.landscapes['cgreGFP'].wt_sequence
        for name in MAIN:
            landscape = self.landscapes[name]
            for record in landscape.records[:200]:
                rebuilt = list(cgre)
                for position, residue in record.glob:
                    rebuilt[position] = residue
                self.assertEqual(''.join(rebuilt), record.sequence, name)

    def test_pooled_minis_local_frame_uses_each_mini_own_wild_type(self):
        """Pooled Minis is eleven landscapes; its local loads must stay small."""
        pooled = self.landscapes['Minis']
        self.assertLess(np.median([r.n_local for r in pooled.records]),
                        np.median([r.n_global for r in pooled.records]))

    def test_wild_type_is_the_zero_of_the_relative_scale(self):
        for name in MAIN:
            if name == 'Minis':
                continue
            landscape = self.landscapes[name]
            at_zero = [r for r in landscape.records if not r.local]
            self.assertEqual(len(at_zero), 1, name)
            self.assertAlmostEqual(at_zero[0].rel_wt, 0.0, delta=0.05)

    def test_plate_gain_is_one_scalar_and_the_reference_is_its_own_unit(self):
        controls = read_controls()
        gains, scatter = plate_gains(controls), gain_spread(controls)
        self.assertEqual(len(controls), len(PLATE_FILES))
        self.assertTrue(all(len(v) == 17 for v in controls.values()))
        self.assertAlmostEqual(gains[REFERENCE_PLATE], 0.0)
        for plate in PLATE_FILES:
            self.assertLess(scatter[plate], 0.05, plate)
        self.assertGreater(gains['cgre4111'], 0.4)


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.landscapes = load_all()
        cls.length = len(cls.landscapes['cgreGFP'].wt_sequence)

    def test_sparse_hamming_matches_brute_force(self):
        a, b = self.landscapes['cgre132'], self.landscapes['cgre9708']
        distances = G.cloud_distance_matrix(a, b, self.length)
        rng = np.random.default_rng(0)
        for _ in range(100):
            i = int(rng.integers(len(a.records)))
            j = int(rng.integers(len(b.records)))
            brute = sum(1 for x, y in zip(a.records[i].sequence, b.records[j].sequence)
                        if x != y)
            self.assertEqual(brute, int(distances[i, j]))

    def test_self_distance_is_zero_and_expected_distance_matches_the_matrix(self):
        a = self.landscapes['cgre9708']
        self.assertTrue((np.diag(G.cloud_distance_matrix(a, a, self.length)) == 0).all())
        b = self.landscapes['cgre132']
        matrix = G.cloud_distance_matrix(a, b, self.length)
        self.assertAlmostEqual(G.expected_cloud_distance(a, b),
                               float(matrix.mean()), places=4)

    def test_nearest_neighbour_is_the_row_minimum(self):
        a, b = self.landscapes['cgre132'], self.landscapes['cgre9708']
        matrix = G.cloud_distance_matrix(a, b, self.length)
        np.testing.assert_array_equal(G.nearest_neighbour(a, b, self.length),
                                      matrix.min(axis=0).astype(np.int16))

    def test_rarefaction_cannot_exceed_the_observed_richness(self):
        subs, _ = G.substitution_sets(self.landscapes['cgre132'], 'local')
        mean, _ = G.rarefied_richness(subs, 1000, repeats=20)
        self.assertLess(mean, len(subs))
        self.assertGreater(mean, 0)

    def test_hill_numbers_are_ordered_and_bounded_by_richness(self):
        subs, _ = G.substitution_sets(self.landscapes['cgreGFP'], 'local')
        hill = G.hill_numbers(subs)
        self.assertGreaterEqual(hill['q0'], hill['q1'])
        self.assertGreaterEqual(hill['q1'], hill['q2'])
        self.assertLessEqual(hill['evenness'], 1.0)

    def test_coverage_and_jaccard_are_one_against_self(self):
        subs, _ = G.substitution_sets(self.landscapes['cgre1338'], 'local')
        self.assertAlmostEqual(G.jaccard(subs, subs), 1.0)
        self.assertAlmostEqual(G.coverage(subs, subs), 1.0)


class ShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.landscapes = load_all()

    def test_published_cgreGFP_fragility_is_reproduced(self):
        """eLife 75842 reports 3-4 substitutions for the cgreGFP peak."""
        profile = S.peak_profile(self.landscapes['cgreGFP'])
        self.assertTrue(3.0 <= S.fragility_index(profile) <= 4.0)

    def test_fragility_is_not_reached_for_the_flat_peaks(self):
        for name in ('cgre132', 'cgre9708'):
            profile = S.peak_profile(self.landscapes[name])
            self.assertTrue(np.isnan(S.fragility_index(profile)), name)

    def test_additive_model_is_scored_out_of_sample(self):
        """A cross-validated R2 must sit below the in-sample additive R2."""
        landscape = self.landscapes['cgre132']
        rough = S.roughness_to_slope(landscape)
        self.assertLess(rough['additive_cv_r2'],
                        S.epistasis(landscape)['additive_r2'])
        self.assertGreater(rough['ratio'], 0)

    def test_epistasis_expectation_never_leaves_the_measured_range(self):
        landscape = self.landscapes['cgre9708']
        y = S.fitness(landscape)
        result = S.epistasis(landscape)
        self.assertGreater(result['n'], 0)
        self.assertLessEqual(abs(result['mean_epistasis']), y.max() - y.min())

    def test_gamma_starts_below_one_and_does_not_increase(self):
        rows = S.gamma_decay(self.landscapes['cgreGFP'])
        self.assertTrue(rows)
        values = [r['gamma'] for r in rows]
        self.assertLess(values[0], 1.0)
        self.assertEqual(values, sorted(values, reverse=True))


class MatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.landscapes = load_all()

    def test_matching_gives_every_source_the_same_size_and_histogram(self):
        names = [n for n in MAIN if n != 'cgre132']
        pools = {n: MT.holdout(self.landscapes[n])[1] for n in names}
        keys = MT.load_keys(self.landscapes, MAIN)
        matched = MT.match(keys, pools, seed=42)
        sizes = {len(v) for v in matched.values()}
        self.assertEqual(len(sizes), 1)
        histograms = [Counter(keys[n][matched[n]].tolist()) for n in names]
        for histogram in histograms[1:]:
            self.assertEqual(histogram, histograms[0])

    def test_matched_indices_come_from_the_training_pool_only(self):
        names = [n for n in MAIN if n != 'cgre4111']
        test, pools = {}, {}
        for name in names:
            test[name], pools[name] = MT.holdout(self.landscapes[name])
        matched = MT.match(MT.load_keys(self.landscapes, MAIN), pools, seed=42)
        for name in names:
            self.assertFalse(set(matched[name]) & set(test[name].tolist()), name)

    def test_distance_matching_across_all_sources_is_infeasible(self):
        """The libraries occupy disjoint shells; this is a result, not a bug."""
        names = [n for n in MAIN if n != 'cgre132']
        pools = {n: MT.holdout(self.landscapes[n])[1] for n in names}
        keys = MT.distance_keys(self.landscapes, MAIN, 'cgre132')
        matched = MT.match(keys, pools, seed=42)
        self.assertLess(sum(len(v) for v in matched.values()), 10)

    def test_holdout_is_reproducible_and_partitions_the_landscape(self):
        landscape = self.landscapes['cgre9708']
        test, pool = MT.holdout(landscape)
        again, _ = MT.holdout(landscape)
        np.testing.assert_array_equal(test, again)
        self.assertEqual(len(test) + len(pool), landscape.n)
        self.assertFalse(set(test.tolist()) & set(pool.tolist()))


if __name__ == '__main__':
    unittest.main()
