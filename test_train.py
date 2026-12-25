"""python -m unittest -v        No Kaggle data needed: the cars here are made up. Takes a few seconds.

Set USED_CARS=path/to/used_cars.csv to compare the features on the real public file too.
"""
import contextlib
import csv
import io
import json
import os
import re
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import train

HERE = Path(__file__).parent
CELLS = json.loads((HERE / 'car-pred.ipynb').read_text('utf-8'))['cells']


def cars(n, seed=0):
    """Made-up rows in the format of used_cars.csv, with the same kinds of gaps and spellings."""
    r = np.random.default_rng(seed)
    pick = lambda *options: r.choice(np.array(options, dtype=object), n)
    year, miles, hp = r.integers(1998, 2025, n), r.integers(100, 200_000, n), r.integers(90, 700, n)
    brand = pick('Ford', 'BMW', 'Bentley', 'GMC', 'Tesla', 'Kia', 'smart')
    price = (2000 + hp * 90 * np.exp((year - 2024) / 9) * r.lognormal(0, .25, n) * np.where(brand == 'Bentley', 5, 1)).astype(int)
    engine = pick('{}.0HP 3.7L V6 Cylinder Engine Gasoline Fuel', '{}.0HP 2.0L 4 Cylinder Engine', '3.5 Liter DOHC', 'Electric Motor', '–',
                  '{}.0HP Electric Motor Electric Fuel System', '6.2L V8 16V GDI OHV Supercharged', '{}.0HP 6.0L W12 Engine')
    return pd.DataFrame({
        'brand': brand, 'model': pick('F-150 XLT', 'M3 Base M3', 'Flying Spur', 'x5', '4Runner', 'É-tron'),
        'model_year': year, 'milage': [f'{m:,} mi.' for m in miles], 'fuel_type': pick('Gasoline', 'E85 Flex Fuel', '–', 'not supported', np.nan),
        'engine': [e.format(h) for e, h in zip(engine, hp)],
        'transmission': pick('6-Speed A/T', '8-Speed Automatic', '6 Speed MT', 'M/T', 'A/T', 'Single-Speed Fixed Gear', '7-Speed DCT Automatic', '–', '2', 'F',
                             '10-Speed Automatic', 'Transmission w/Dual Shift Mode', 'Manual, 6-Spd', '6 Speed At/Mt', '9G-TRONIC'),
        'ext_col': pick('Black', 'Agate Grey Metallic', 'Santorini Black', 'Carpathian', 'Tan', '–'), 'int_col': pick('Black', 'Ebony.', 'Ice / Red', 'Parchment', '–', 'Blk'),
        'accident': pick('None reported', 'At least 1 accident or damage reported', np.nan), 'clean_title': pick('Yes', np.nan), 'price': [f'${p:,}' for p in price]})


def competition(df, ids):
    """The same rows in the format of the competition files: an id, and numbers instead of text."""
    out = df.assign(**{c: df[c].str.replace(r'\D', '', regex=True).astype(int) for c in ('milage', 'price')})
    out.insert(0, 'id', ids)
    return out


def notebook(train_csv, public_csv):
    """Runs the notebook's own cells that load data and build features."""
    ns = {'pd': pd, 'np': np, 're': re, 'Counter': Counter, 'StratifiedKFold': StratifiedKFold}
    files = {'train.csv': train_csv, 'used_cars.csv': public_csv}
    with mock.patch.object(pd, 'read_csv', lambda path: files[Path(path).name].copy()), contextlib.redirect_stdout(io.StringIO()):
        for i in (3, 5, 7, 11):
            exec(''.join(CELLS[i]['source']), ns)
    return ns


class SameAsNotebook(unittest.TestCase):
    def compare(self, raw, first):
        ours = pd.concat([competition(raw[:first], range(first)).drop(columns='id'), competition(raw[first:], range(first, len(raw))).drop(columns='id')], ignore_index=True)
        X, price, _ = train.prepare(ours, ours.head(0))
        ns = notebook(competition(raw[:first], range(first)), raw[first:].reset_index(drop=True))
        self.assertEqual(price.tolist(), ns['df_model']['price_$'].tolist())
        self.assertAlmostEqual(train.expensive_from(price), ns['upper_bound'])
        for col in train.NUMERICAL:
            np.testing.assert_allclose(X[col].astype(float), ns['X'][col].astype(float), err_msg=col)
        for col in train.CATEGORICAL:
            self.assertEqual(X[col].tolist(), ns['X'][col].astype(str).tolist(), col)

    def test_made_up_cars(self):
        raw = cars(1500)
        self.compare(pd.concat([raw, raw.sample(20, random_state=1)], ignore_index=True), 1000)

    @unittest.skipUnless(os.environ.get('USED_CARS'), 'USED_CARS is not set')
    def test_public_file(self):
        self.compare(pd.read_csv(os.environ['USED_CARS']), 3000)


class NewRows(unittest.TestCase):
    def test_new_rows_do_not_change_training_rows(self):
        a, b = (competition(cars(n, seed), range(n)).drop(columns='id') for n, seed in ((400, 1), (200, 2)))
        alone, _, _ = train.prepare(a, b.head(0))
        together, _, new = train.prepare(a, b)
        pd.testing.assert_frame_equal(alone, together)
        self.assertEqual(len(new), 200)
        self.assertFalse(new.isna().any().any())

    def test_new_rows_use_training_codes(self):
        X = pd.DataFrame({c: ['b'] * 5 + ['a'] * 6 + ['rare'] for c in train.CATEGORICAL})
        new = pd.DataFrame({c: ['b', 'never seen', 'rare', 'a'] for c in train.CATEGORICAL})
        X_codes, new_codes = train.to_codes(X, new)
        self.assertEqual(new_codes['brand'].tolist(), [2, 0, 0, 1])
        self.assertEqual(X_codes['brand'].tolist(), [2] * 5 + [1] * 6 + [0])


class WholeRun(unittest.TestCase):
    def test_public_and_competition_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cars(300, 3).to_csv(tmp / 'used_cars.csv', index=False)
            competition(cars(300, 4), range(300)).to_csv(tmp / 'train.csv', index=False)
            competition(cars(50, 5), range(300, 350)).drop(columns='price').to_csv(tmp / 'test.csv', index=False)
            small = {name: (lambda *args, make=getattr(train, name): make(*args).set_params(iterations=30, max_depth=4)) for name in ('classifier', 'catboost')}
            argv = ['train.py', '--data', tmp / 'used_cars.csv', '--competition', tmp, '--folds', '2', '--bags', '1', '--nested', '2', '--out', tmp / 'out']
            with mock.patch.multiple(train, **small), mock.patch.object(sys, 'argv', [str(a) for a in argv]), contextlib.redirect_stdout(io.StringIO()):
                train.main()
            metrics = pd.read_csv(tmp / 'out/metrics.csv').set_index(['scoring', 'model'])
            sent = pd.read_csv(tmp / 'out/submission.csv')
        self.assertEqual(sent['id'].tolist(), list(range(300, 350)))
        self.assertTrue((sent['price'] > 0).all())
        self.assertGreater(metrics.loc[('out-of-fold', 'CatBoost classifier'), 'auc'], .5)
        for scoring in ('out-of-fold', 'unseen'):
            self.assertLess(metrics.loc[(scoring, 'Ridge blend'), 'log_rmse'], metrics.loc[('no model', 'Median price for every car'), 'log_rmse'])


class SavedNumbers(unittest.TestCase):
    def test_every_number_is_printed_in_the_notebook(self):
        with open(HERE / 'results/notebook.csv', encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertGreater(len(rows), 10)
        for row in rows:
            cell = next(c for c in CELLS if c.get('execution_count') == int(row['in']))
            printed = ''.join(''.join(o.get('text', '')) for o in cell['outputs'])
            self.assertRegex(printed, rf'(?<![\d.]){re.escape(row["value"])}(?!\d)', row)


if __name__ == '__main__':
    unittest.main()
