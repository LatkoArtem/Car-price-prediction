"""python -m unittest -v        No Kaggle data needed: the cars here are made up. Takes about a minute.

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

same = np.testing.assert_array_equal      # for long lists: when they differ, assertEqual can take many minutes to describe how
HERE = Path(__file__).parent
CELLS = json.loads((HERE / 'car-pred.ipynb').read_text('utf-8'))['cells']


def cars(n, seed=0):
    """Made-up rows in the format of used_cars.csv, with the same kinds of gaps and spellings."""
    r = np.random.default_rng(seed)
    pick = lambda *options: r.choice(np.array(options, dtype=object), n)
    year, miles = r.integers(1998, 2025, n), r.integers(100, 200_000, n)
    hp = (300 + 40 * r.standard_cauchy(n)).clip(60, 1500).astype(int)      # a few are far from the rest on both sides
    brand = pick('Ford', 'BMW', 'Bentley', 'GMC', 'Tesla', 'Kia', 'smart')
    price = (2000 + hp * 90 * np.exp((year - 2024) / 9) * r.lognormal(0, .25, n) * np.where(brand == 'Bentley', 5, 1)).astype(int)
    engine = pick('{}.0HP 3.7L V6 Cylinder Engine Gasoline Fuel', '{}.0HP 2.0L 4 Cylinder Engine', '3.5 Liter DOHC', 'Electric Motor', '–',
                  '{}.0HP Electric Motor Electric Fuel System', '6.2L V8 16V GDI OHV Supercharged', '{}.0HP 6.0L W12 Engine',
                  '2.0L I4 16V GDI DOHC Turbo', '3.8L H6 24V GDI DOHC Twin Turbo', '{}.0HP 6.0L 12 Cylinder Engine')
    df = pd.DataFrame({
        'brand': brand, 'model': pick('F-150 XLT', 'M3 Base M3', 'Flying Spur', 'x5', '4Runner', 'É-tron'),
        'model_year': year, 'milage': [f'{m:,} mi.' for m in miles], 'fuel_type': pick('Gasoline', 'E85 Flex Fuel', '–', 'not supported', np.nan),
        'engine': [e.format(h) for e, h in zip(engine, hp)],
        'transmission': pick('6-Speed A/T', '8-Speed Automatic', '6 Speed MT', 'M/T', 'A/T', 'Single-Speed Fixed Gear', '7-Speed DCT Automatic', '–', '2', 'F',
                             '10-Speed Automatic', 'Transmission w/Dual Shift Mode', 'Manual, 6-Spd', '6 Speed At/Mt', '9G-TRONIC', 'Automatic, 8-Spd', '7-Speed Manual', 'CVT Transmission'),
        'ext_col': pick('Black', 'Agate Grey Metallic', 'Santorini Black', 'Carpathian', 'Tan', '–'), 'int_col': pick('Black', 'Ebony.', 'Ice / Red', 'Parchment', '–', 'Blk'),
        'accident': pick('None reported', 'At least 1 accident or damage reported', np.nan), 'clean_title': pick('Yes', np.nan), 'price': [f'${p:,}' for p in price]})
    # Rare brands: one has nothing to fill its gaps with, the other has two equally common numbers of gears.
    df.loc[0, ['brand', 'engine', 'transmission']] = 'Fisker', '–', '–'
    df.loc[1:3, 'brand'], df.loc[1:3, 'transmission'] = 'Saab', ['8-Speed A/T', '6-Speed A/T', 'A/T']
    return df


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
        same(price, ns['df_model']['price_$'], 'price')
        self.assertAlmostEqual(train.expensive_from(price), ns['upper_bound'])
        for col in train.NUMERICAL:
            np.testing.assert_allclose(X[col].astype(float), ns['X'][col].astype(float), err_msg=col)
        for col in train.CATEGORICAL:
            same(X[col], ns['X'][col].astype(str), col)
        # The word lists too, because no set of cars has every word. The order of colours matters: the first one found wins.
        self.assertEqual(train.TRANSMISSION, ns['replacements'])
        self.assertIn(f"r'{train.AUTOMATIC}'", ''.join(CELLS[5]['source']))
        self.assertEqual(list(train.EXTERIOR.items()), [(word, color.lower()) for word, color in ns['color_map'].items()])
        self.assertEqual(list(train.INTERIOR.items()), [(word, color.capitalize()) for color, words in ns['color_keywords'].items() for word in words])
        tiers = {3: ns['ultra_luxury_brands'], 2: ns['luxury_brands'], 1: ns['premium_brands']}
        self.assertEqual(train.BRAND_TIER, {brand: tier for tier, brands in tiers.items() for brand in brands})

    def test_made_up_cars(self):
        raw = cars(1500)
        self.compare(pd.concat([raw, raw.sample(20, random_state=1)], ignore_index=True), 1000)

    @unittest.skipUnless(os.environ.get('USED_CARS'), 'USED_CARS is not set')
    def test_public_file(self):
        self.compare(pd.read_csv(os.environ['USED_CARS']), 3000)


class NewRows(unittest.TestCase):
    def test_new_rows_do_not_change_training_rows(self):
        a, b = (competition(cars(n, seed), range(n)).drop(columns='id') for n, seed in ((200, 1), (400, 2)))
        b.loc[200:, ['engine', 'transmission']] = '5.2L V10', '5-Speed A/T'      # so all cars together have other most common values
        alone, _, _ = train.prepare(a, b.head(0))
        together, _, new = train.prepare(a, b)
        pd.testing.assert_frame_equal(alone, together)
        self.assertEqual(len(new), 400)
        self.assertFalse(new.isna().any().any())

    def test_new_rows_use_training_codes(self):
        X = pd.DataFrame({c: ['b'] * 5 + ['a'] * 6 + ['rare'] for c in train.CATEGORICAL})
        new = pd.DataFrame({c: ['b', 'never seen', 'rare', 'a'] for c in train.CATEGORICAL})
        X_codes, new_codes = train.to_codes(X, new)
        self.assertEqual(new_codes['brand'].tolist(), [2, 0, 0, 1])
        self.assertEqual(X_codes['brand'].tolist(), [2] * 5 + [1] * 6 + [0])


class Model:
    """Stands in for the real models. It tells cars apart by mileage and refuses to score a car it was trained on."""
    def __init__(self, seed, device, threads):
        pass

    def fit(self, X, y, eval_set):
        self.trained_on = set(X['milage_mi'])
        return self

    def check(self, X):
        assert self.trained_on.isdisjoint(X['milage_mi']), 'scored a car from its own training data'
        return X['milage_mi'].to_numpy()


class Classifier(Model):
    def predict_proba(self, X):
        p = self.check(X) % 100 / 100
        return np.column_stack([1 - p, p])


class Regressor(Model):
    def fit(self, X, y, eval_set):
        np.testing.assert_allclose(X['price_is_low_feat'], X['milage_mi'] % 100 / 100)
        return super().fit(X, y, eval_set)

    def predict(self, X):
        np.testing.assert_allclose(X['price_is_low_feat'], X['milage_mi'] % 100 / 100)
        return 9 + self.check(X) * self.step % 11 / 10


@mock.patch.multiple(train, classifier=Classifier, **{name: type(name, (Regressor,), {'step': step}) for name, step in (('lgbm5', 2), ('lgbm1', 3), ('catboost', 5))})
class HonestScores(unittest.TestCase):
    """No car may be scored by a model that was trained on it."""
    cars = competition(cars(200, 6), range(200)).drop(columns='id').assign(milage=range(200))

    def test_cross_validation(self):
        result = train.run(self.cars[:150], self.cars[150:], folds=3, bags=2)
        same(result['cars']['milage_mi'], range(150))
        for part in ('oof', 'new'):
            logs = np.log1p(result[part])
            np.testing.assert_allclose(logs['LGBM5'], 9 + (np.arange(150) if part == 'oof' else np.arange(150, 200)) * 2 % 11 / 10)
            blend = sum(weight * logs[name] for name, weight in result['weights'].items())
            self.assertAlmostEqual(np.ptp(logs['Ridge blend'] - blend), 0)
        self.assertEqual(len({round(w, 6) for w in result['weights'].values()}), 3)

    def test_unseen_cars(self):
        unseen = train.nested(self.cars, 4, 3, 1, 'cpu', lambda text: None)
        same(unseen.index, self.cars.index)
        np.testing.assert_allclose(unseen['price_is_low_feat'], self.cars['milage'] % 100 / 100)


class Scores(unittest.TestCase):
    price, p = pd.Series([100, 200, 400, 1000]), pd.Series([110., 200., 300., 400.])

    def test_errors(self):
        got = train.errors(self.price, self.p)
        self.assertAlmostEqual(got['rmse'], (370_100 / 4) ** .5)
        self.assertAlmostEqual(got['mae'], 710 / 4)
        self.assertAlmostEqual(got['median_error_pct'], (10 + 25) / 2)
        self.assertAlmostEqual(got['log_rmse'], (np.log(np.array([111 / 101, 1, 301 / 401, 401 / 1001])) ** 2).mean() ** .5)

    def test_worst_cars(self):
        got = train.worst_cars(pd.DataFrame({'brand': list('abcd')}), self.price, self.p)
        self.assertEqual(got.values.tolist(), [[1, .9727, 58.02, 'd', 1000, 400], [2, .9997, 7.07, 'c', 400, 300], [3, 1, 0, 'a', 100, 110]])

    def test_typical_cars(self):
        got = train.typical_cars(pd.DataFrame({'brand': list('abcd')}), self.price, self.p)
        self.assertEqual(got.values.tolist(), [['a', 100, 110, 10], ['c', 400, 300, 25], ['d', 1000, 400, 60]])


class WholeRun(unittest.TestCase):
    def test_public_and_competition_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            public, rest = cars(300, 3), competition(cars(300, 4), range(300))
            public.to_csv(tmp / 'used_cars.csv', index=False)
            rest.to_csv(tmp / 'train.csv', index=False)
            competition(cars(50, 5), range(300, 350)).drop(columns='price').to_csv(tmp / 'test.csv', index=False)
            small = {name: (lambda *args, make=getattr(train, name): make(*args).set_params(iterations=30, max_depth=4)) for name in ('classifier', 'catboost')}
            argv = ['train.py', '--data', tmp / 'used_cars.csv', '--competition', tmp, '--folds', '2', '--bags', '1', '--nested', '2', '--out', tmp / 'out']
            results, run = [], train.run
            keep = lambda *args: results.append(run(*args)) or results[-1]
            with mock.patch.multiple(train, run=keep, **small), mock.patch.object(sys, 'argv', [str(a) for a in argv]), contextlib.redirect_stdout(io.StringIO()):
                train.main()
            metrics = pd.read_csv(tmp / 'out/metrics.csv').set_index(['scoring', 'model'])
            sent = pd.read_csv(tmp / 'out/submission.csv')
            scored = pd.read_csv(tmp / 'out/oof.csv')
        both = pd.concat([competition(public, range(300)), rest])
        same(sorted(zip(scored['milage_mi'], scored['price'])), sorted(zip(both['milage'], both['price'])))
        same(sent['id'], range(300, 350))
        np.testing.assert_allclose(sent['price'], results[0]['new']['Ridge blend'])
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
