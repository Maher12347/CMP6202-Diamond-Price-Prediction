"""Checks for the AI-assisted example (ChatGPT, 3 Dec 2026)."""
import unittest
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from analysis import ROOT, GROUP_COLS, SEED, profile_groups, check_disjoint, checked_cv, pipe
from sklearn.linear_model import Ridge

class GroupingTests(unittest.TestCase):
    def test_profile_ignores_price_and_dimensions(self):
        rows = pd.read_csv(ROOT / 'data' / 'diamonds.csv').iloc[[0, 0]].copy()
        rows.iloc[1, rows.columns.get_loc('x')] += 1
        rows.iloc[1, rows.columns.get_loc('price')] += 100
        self.assertEqual(len(set(profile_groups(rows))), 1)

    def test_overlap_rejected(self):
        with self.assertRaises(ValueError):
            check_disjoint([1, 2], [2, 3])

    def test_real_split_and_folds(self):
        raw = pd.read_csv(ROOT / 'data' / 'diamonds.csv')
        clean = raw.drop_duplicates()
        clean = clean[(clean[['x','y','z','carat','price']] > 0).all(axis=1)]
        sample = clean.sample(n=5000, random_state=SEED).reset_index(drop=True)
        X, y = sample.drop(columns='price'), sample.price
        groups = profile_groups(X)
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(X,y,groups))
        check_disjoint(groups[tr], groups[te])
        self.assertEqual(len(tr)+len(te),5000)
        checked_cv(X.iloc[tr],y.iloc[tr],groups[tr])
        estimator = pipe(Ridge()).fit(X.iloc[tr], y.iloc[tr])
        self.assertTrue(np.isfinite(estimator.predict(X.iloc[te])).all())
        self.assertNotIn('price', estimator.named_steps['prep'].feature_names_in_)

if __name__ == '__main__':
    unittest.main()
