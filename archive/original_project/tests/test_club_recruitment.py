"""Behavioural checks for the club study's temporal and recruitment safeguards."""
import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.club_recruitment import (
    CFG, FEATURES, activity_scores, training_rows, fit_model, club_candidates,
    pareto_flags,
)
from analysis.scouting_pipeline import matched_selection, CFG as SEARCH_CFG
from panna.scouting import HybridLSH


class ClubRecruitmentTests(unittest.TestCase):
    @staticmethod
    def reference_frame(year=2021, league='A'):
        rows = pd.DataFrame({'competition': league, 'season_start': year,
                             'group': 'CM'}, index=np.arange(20))
        for metric in CFG['role_metrics']:
            rows[metric] = np.arange(20, dtype=float)
        return rows

    def test_activity_percentiles_use_only_their_league_and_year(self):
        current = self.reference_frame()
        baseline = activity_scores(current)
        future = self.reference_frame(year=2022)
        elsewhere = self.reference_frame(league='B')
        for metric in CFG['role_metrics']:
            future[metric] *= 10000
            elsewhere[metric] -= 10000
        combined = activity_scores(pd.concat([current, future, elsewhere], ignore_index=True))
        np.testing.assert_allclose(combined.role_activity.iloc[:20], baseline.role_activity)
        self.assertAlmostEqual(baseline.role_activity.iloc[0], .025)
        self.assertAlmostEqual(baseline.role_activity.iloc[-1], .975)

    def test_changed_position_is_scored_and_missing_is_unknown(self):
        reference = self.reference_frame()
        extra = reference.iloc[[0, 0, 0]].copy().reset_index(drop=True)
        extra['group'] = 'AM'
        for metric in CFG['role_metrics']:
            extra[metric] = [100., -1., 10.]
        extra.loc[2, CFG['role_metrics'][0]] = np.nan
        result = activity_scores(pd.concat([reference, extra], ignore_index=True))
        self.assertEqual(result.role_activity.iloc[20], 1.)
        self.assertEqual(result.role_activity.iloc[21], 0.)
        self.assertTrue(pd.isna(result.role_activity.iloc[22]))
        self.assertTrue(activity_scores(reference.iloc[:19]).role_activity.isna().all())
        sparse_reference = reference.copy()
        sparse_reference.loc[0, CFG['role_metrics'][0]] = np.nan
        self.assertTrue(activity_scores(sparse_reference).role_activity.isna().all())

    def test_training_excludes_current_season_and_unavailable_sporting_labels(self):
        p = pd.DataFrame({
            'player_id': ['observed', 'late', 'current', 'other_role', 'unknown'],
            'group': ['CM', 'CM', 'CM', 'ST', 'CM'],
            'season_start': [2021, 2021, 2023, 2021, 2021],
            'next_role_activity': [.3, .4, .5, .6, np.nan],
            'next_decision_date': pd.to_datetime([
                '2024-07-01', '2024-07-02', '2024-07-01', '2023-07-01', '2023-07-01']),
            'log_value': [10., 11., 12., 13., np.nan],
        })
        selected = training_rows(p, 2023, 'next_role_activity')
        self.assertEqual(selected.player_id.tolist(), ['observed'])
        # Price labels belong to the previous snapshot and do not require a
        # sporting follow-up; current-year and unknown labels still stay out.
        priced = training_rows(p, 2023, 'log_value')
        self.assertEqual(priced.player_id.tolist(), ['observed', 'late'])

    def test_price_prediction_cannot_read_current_price_or_future_outcomes(self):
        rng = np.random.default_rng(42)
        train = pd.DataFrame(rng.normal(size=(60, len(FEATURES))), columns=FEATURES)
        train['competition'] = np.where(np.arange(60) % 2, 'A', 'B')
        train['log_value'] = 12 + .2 * train.age + .4 * train.role_activity
        train['value'] = np.exp(train.log_value)
        train['next_role_activity'] = rng.uniform(size=60)
        model = fit_model(train, 'log_value')
        query = train.iloc[:6].copy()
        before = model.predict(query)
        query['value'] = 1e15
        query['log_value'] = -1e15
        query['next_role_activity'] = 1e15
        query['value_next'] = 1e15
        np.testing.assert_allclose(model.predict(query), before, atol=0, rtol=0)
        names = model.steps[0][1].get_feature_names_out()
        self.assertFalse(any('log_value' in name or 'next_' in name for name in names))

    def test_club_candidates_exclude_teammates_and_enforce_constraints(self):
        d = pd.DataFrame({
            'player_id': ['own1', 'own2', 'eligible1', 'eligible2', 'price', 'age', 'cluster', 'unknown'],
            'team_id': ['buyer', 'buyer'] + ['other'] * 6,
            'event_minutes': [1000.] * 8,
            'value': [1e6, 1e6, .2e6, 1.5e6, 4e6, .2e6, .2e6, .2e6],
            'age': [24., 24., 24., 24., 24., 30., 24., 24.],
            'style_cluster': [0, 0, 0, 0, 0, 0, 1, 0],
            'role_activity': [.5] * 7 + [np.nan],
        })
        # Identical styles ensure every row collides, so eligibility—not a
        # random hash miss—is what determines the returned candidates.
        u = np.tile([1., 0.], (8, 1)).astype(np.float32)
        c = np.tile([2, 1], (8, 1)).astype(np.uint8)
        context = (d, u, c, HybridLSH(u, c, **SEARCH_CFG['lsh']))
        rows, audit = club_candidates(context, 'buyer')
        self.assertEqual(set(rows.player_id), {'eligible1', 'eligible2'})
        self.assertEqual(audit['eligible'], 2)
        self.assertEqual(audit['returned'], 2)
        self.assertEqual(audit['recall50'], 1.)
        cheaper, _ = club_candidates(context, 'buyer', cap=1e6)
        self.assertEqual(cheaper.player_id.tolist(), ['eligible1'])

    def test_pareto_frontier_preserves_ties_and_tradeoffs(self):
        d = pd.DataFrame({'value': [1., 2., .5, 1., 1.],
                          'fit': [.8, .7, .4, .8, .9],
                          'predicted_activity': [.8, .7, .4, .8, .7]})
        np.testing.assert_array_equal(pareto_flags(d), [True, False, True, True, True])

    def test_ranking_can_improve_within_the_same_price_mix_and_spend(self):
        d = pd.DataFrame({'value': np.array([.1, .2, .3, .4, .7, .9, 1.3, 1.7, 2.1, 2.8]) * 1e6,
                          'score': [10, 10, 1, 1, 10, 1, 10, 1, 10, 1]})
        reference = d.iloc[[2, 3, 5, 7, 9]]
        chosen = matched_selection(d, 'score', reference)
        self.assertEqual(set(chosen.index), {0, 1, 4, 6, 8})
        self.assertEqual(len(chosen), CFG['shortlist_size'])
        self.assertLessEqual(chosen.value.sum(), reference.value.sum())
        self.assertGreater(chosen.score.sum(), reference.score.sum())
        bands = np.array(SEARCH_CFG['price_bins_eur'])[1:-1]
        np.testing.assert_array_equal(
            np.bincount(np.digitize(chosen.value, bands, right=True), minlength=5),
            np.bincount(np.digitize(reference.value, bands, right=True), minlength=5))


if __name__ == '__main__':
    unittest.main()
