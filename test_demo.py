"""python -m unittest -v test_demo        The browser demo: the JavaScript model against LightGBM, and the files that are shipped. Needs Node."""
import json
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import demo_model as demo
import test_train

HERE = Path(__file__).parent
CAR = ['brand', 'model', 'year', 'miles', 'hp', 'liters', 'cyl', 'fuel', 'manual', 'accident']
NODE = """
import { createModel } from './demo/model.js'
let text = ''
for await (const part of process.stdin) text += part
const { model, cars } = JSON.parse(text), m = createModel(model)
console.log(JSON.stringify(cars.map(car => ({ ...m.predict(car), shap: m.shap(car), explained: m.explain(car) }))))
"""


def javascript(model, cars):
    """What the page would show for these cars: demo/model.js run by Node."""
    rows = json.loads(cars[CAR].to_json(orient='records'))
    run = subprocess.run(['node', '--input-type=module', '-e', NODE], input=json.dumps({'model': model, 'cars': rows}), capture_output=True, text=True, encoding='utf-8', cwd=HERE)
    assert run.returncode == 0, f'node exited with {run.returncode}: {run.stderr}'
    return json.loads(run.stdout)


def compare(got, p, parts, digits):
    for ours, theirs in (('price', 'small'), ('low', 'low'), ('high', 'high')):
        np.testing.assert_allclose([g[ours] for g in got], p[theirs], rtol=digits, atol=.0051, err_msg=ours)
    shap = np.array([g['shap'] for g in got])
    np.testing.assert_array_equal(shap[:, len(demo.CARS)], 0)             # `near` is not an input of the price
    np.testing.assert_allclose(np.delete(shap, len(demo.CARS), axis=1), parts, atol=max(digits, 1e-9) * 10)
    for g in got:
        e = g['explained']
        np.testing.assert_allclose(e['start'] + sum(p['dollars'] for p in e['parts']), g['price'])


class MadeUpCars(unittest.TestCase):
    """Trains on made-up listings with every kind of gap, so the whole way from a listing to JavaScript is checked without the data."""
    @classmethod
    def setUpClass(cls):
        raw = test_train.competition(test_train.cars(900, 11), range(900)).drop(columns='id')
        raw.loc[:40, 'brand'] = 'Never seen'
        cars = demo.read_cars(raw)
        cls.new, cls.known = cars[:300], cars[300:]
        with mock.patch.multiple(demo, PRICE_TREES=60, SPREAD_TREES=30):
            cls.model = demo.fit(cls.known)

    def test_javascript_gives_the_same_numbers_as_lightgbm(self):
        new = demo.fill_gaps(self.new, self.model['known'])
        X = demo.table(new, self.model['level'], self.model['known'], self.model['brands'])
        self.assertTrue(X['hp'].isna().any() and X['brand'].isna().any())
        self.assertGreater(X['near'].nunique(), 3)
        packed = json.loads(json.dumps(demo.pack(self.model)))
        self.assertTrue(any(isinstance(limit, list) for limit in packed['splitValue']))
        parts = self.model['price'].predict(X[demo.CARS].to_numpy(), pred_contrib=True)
        compare(javascript(packed, new), demo.predict(self.model, self.new), parts, 1e-9)

    def test_limits_are_cut_to_the_grid_of_the_inputs(self):
        for feature, limit, want in (('level', -1e-35, -.001), ('level', 1e-35, 0), ('level', -.1225, -.123), ('level', .122, .122), ('miles', 45123.5, 45123), ('liters', 2.4000000000000004, 2.4), ('liters', 2.45, 2.4), ('cyl', 6.0, 6)):
            self.assertEqual(demo.on_grid(feature, limit), want, (feature, limit))

    def test_more_miles_an_accident_or_age_never_raise_the_price(self):
        car = demo.fill_gaps(self.new, self.model['known']).iloc[[5]]
        price = lambda column, values: demo.predict(self.model, pd.concat([car] * len(values), ignore_index=True).assign(**{column: values}))['small'].to_numpy()
        self.assertTrue((np.diff(price('miles', range(0, 200_000, 5000))) <= 1e-6).all())
        self.assertTrue((np.diff(price('year', range(1998, 2025))) >= -1e-6).all())
        self.assertLessEqual(*price('accident', [1, 0]))

    def test_gaps_are_filled_only_from_known_cars(self):
        known = pd.DataFrame({'brand': 'Kia', 'model': 'K5', 'year': [2010, 2020, 2020], 'liters': 2., 'hp': [150., 180, 181], 'cyl': [4., np.nan, 6]})
        new = pd.DataFrame({'brand': 'Kia', 'model': ['K5', 'K5', 'Rio'], 'year': [2019, 2011, 2019], 'liters': 2., 'hp': np.nan, 'cyl': np.nan}, index=[7, 8, 9])
        got = demo.fill_gaps(new, known)
        np.testing.assert_array_equal(got['hp'], [180, 150, np.nan])
        np.testing.assert_array_equal(got['cyl'], [6, 4, np.nan])


class Names(unittest.TestCase):
    def test_split_name(self):
        for brand, text, want in (('Land', 'Rover Range Rover Sport HSE', 'Land Rover|Range Rover Sport'), ('Land', 'Rover LR4 HSE', 'Land Rover|LR4'), ('Tesla', 'Model Y Long Range', 'Tesla|Model Y'),
                                  ('BMW', '335 i xDrive', 'BMW|3 Series'), ('BMW', 'M340 i', 'BMW|3 Series'), ('BMW', 'M3 Base', 'BMW|M3'), ('BMW', 'X5 xDrive40i', 'BMW|X5'), ('Mercedes-Benz', 'AMG GT 53 Base', 'Mercedes-Benz|AMG GT'),
                                  ('Mercedes-Benz', 'G 550 Base', 'Mercedes-Benz|G-Class'), ('Ford', 'Utility Police Interceptor Base', 'Ford|Police Interceptor'), ('Jeep', 'Grand Cherokee L Limited', 'Jeep|Grand Cherokee'), ('Aston', 'Martin DBX Base', 'Aston Martin|DBX')):
            self.assertEqual('|'.join(demo.split_name(brand, text)), want)


FACTS = """
import { readFileSync } from 'node:fs'
import { createModel } from './demo/model.js'
import * as facts from './demo/facts.js'
const read = name => JSON.parse(readFileSync(`demo/${name}.json`)), data = read('cars'), model = createModel(read('model')), every = data.price.map((_, i) => i)
const listing = i => ({ brand: data.brands[data.brand[i]], model: data.models[data.model[i]], year: data.year[i], miles: data.miles[i], engine: data.engine[i], manual: data.manual[i], accident: data.accident[i] })
const predict = car => { const [liters, cyl, hp, fuel] = data.engines[car.engine]; return model.predict({ ...car, liters, cyl, hp, fuel }) }
const sameModel = new Map()
for (const i of every) { const k = `${data.brand[i]} ${data.model[i]}`; sameModel.set(k, [...sameModel.get(k) ?? [], i]) }
const rowsOf = i => sameModel.get(`${data.brand[i]} ${data.model[i]}`)
console.log(JSON.stringify((() => { %s })()))
"""


def facts(code):
    """Runs JavaScript with the page's own functions on the listings of the page."""
    run = subprocess.run(['node', '--input-type=module', '-e', FACTS % code], capture_output=True, text=True, encoding='utf-8', cwd=HERE)
    assert run.returncode == 0, f'node exited with {run.returncode}: {run.stderr}'
    return json.loads(run.stdout)


class WhatThePageSays(unittest.TestCase):
    """demo/facts.js: the sentences about the listings are true for every listing, and odd input does no harm."""
    def test_the_warning_about_all_listings_is_true_for_every_car(self):
        got = facts("""
          const seen = { all: 0, closest: 0, few: 0, usual: 0 }, lies = []
          for (const i of every) for (const miles of [data.miles[i], 45000]) for (const test of [false, true]) {
            const car = { ...listing(i), miles }, rows = rowsOf(i).filter(j => !test || j !== i), range = predict(car), similar = facts.closest(data, rows, car), view = facts.judge(data, rows, similar, car.year, range)
            const out = j => view.above ? data.price[j] > range.high : data.price[j] < range.low, around = rows.filter(j => data.year[j] >= car.year - 3 && data.year[j] <= car.year + 3)
            const all = around.length > 0 && (around.every(j => data.price[j] > range.high) || around.every(j => data.price[j] < range.low))
            seen[view.says]++
            if (all !== (view.says === 'all') || view.count !== around.length || (all && (!around.every(out) || !around.some(j => data.price[j] === view.edge) || around.some(j => data.year[j] < view.years[0] || data.year[j] > view.years[1])))
              || (view.says === 'closest' && !(similar.length === 5 && similar.every(out) && around.some(j => !out(j)))) || (view.says === 'few' && around.length > 4)) lies.push([i, miles, test, view])
          }
          return { seen, lies: lies.slice(0, 5) }""")
        self.assertEqual(got['lies'], [])
        self.assertGreater(min(got['seen'].values()), 10, got['seen'])

    def test_five_dear_neighbours_are_not_all_listings(self):
        got = facts("""
          return [['Ford', 'Bronco', 2022, 15600, [2.7, 6, 315]], ['Chevrolet', 'Suburban', 2014, 100000, [5.3, 8, 320]], ['Bugatti', 'Veyron', 2011, 117000, [8, 16]]].map(([brand, model, year, miles, engine]) => {
            const rows = every.filter(i => listing(i).brand === brand && listing(i).model === model), id = data.engine[rows.find(i => engine.every((v, k) => data.engines[data.engine[i]][k] === v))]
            const car = { brand, model, year, miles, engine: id, manual: 0, accident: 0 }
            return facts.judge(data, rows, facts.closest(data, rows, car), year, predict(car)) })""")
        self.assertEqual([(v['says'], v['above'], v['count']) for v in got], [('closest', True, 25), ('closest', True, 17), ('all', True, 1)])
        self.assertEqual((got[2]['edge'], got[2]['years']), (1950995, [2011, 2011]))

    def test_the_range_stays_readable_on_the_scale(self):
        got = facts("""
          return every.filter(i => data.unseen[i]).map(i => {
            const car = listing(i), range = predict(car), prices = facts.closest(data, rowsOf(i).filter(j => j !== i), car).map(j => data.price[j]), [from, to] = facts.scaleOf(range, [...prices, data.price[i]])
            return [(range.high - range.low) / (to - from), from >= 0 && from <= range.low && to > range.high, prices.every(p => (p >= from && p <= to) || p > to || p < from)] })""")
        self.assertEqual(len(got), 800)
        self.assertGreater(min(share for share, *_ in got), .33)
        self.assertTrue(all(inside for _, inside, _ in got))

    def test_the_chart_leaves_no_listing_out_for_its_mileage(self):
        got = facts("""
          return [every.filter(i => { const near = rowsOf(i).filter(j => Math.abs(data.year[j] - data.year[i]) <= 4).map(j => data.miles[j]); return facts.milesAxis(near) < Math.max(...near) }).length,
            facts.milesAxis([0]), facts.milesAxis([150001]), facts.milesAxis([405000]), facts.priceAxis(80000, [20000, 99000, 1950995]), facts.priceAxis(80000, [101000])]""")
        self.assertEqual(got, [0, 150000, 200000, 450000, {'gap': 25000, 'end': 100000}, {'gap': 20000, 'end': 80000}])

    def test_numbers_are_read_the_way_people_type_them(self):
        want = {'45000': 45000, '45 000': 45000, '45\u00a0000': 45000, '45,000': 45000, '45.000': 45000, '45000.5': 45000, '45,000.7': 45000, '1,234,567': 1234567, '45k': 45000, '45 K': 45000, '45.5k': 45500, '150 тис': 150000, '1,5 тис.': 1500,
                '45 000 миль': 45000, '45k miles': 45000, '0': 0, '2019': 2019, '': None, ' ': None, 'abc': None, '-5000': None, '1e5': None, '.': None, '20 19x': None, '9' * 400: None}
        got = facts(f"return {json.dumps(list(want))}.map(facts.readNumber)")
        self.assertEqual(dict(zip(want, got)), want)

    def test_an_address_brings_back_the_same_car(self):
        got = facts("""
          const same = every.filter(i => { const back = facts.fromLink(data, facts.toLink(listing(i), null)); return back.test === null && JSON.stringify(back.car) === JSON.stringify(listing(i)) }).length, test = every.find(i => data.unseen[i]), known = every.find(i => !data.unseen[i])
          return [same, facts.fromLink(data, facts.toLink({}, test)).test === test, facts.fromLink(data, facts.toLink({}, known)), ...['', '#', '#make=<b>&model=F-150', '#make=constructor', '#listing=-1', '#listing=99999999'].map(hash => facts.fromLink(data, hash)),
            facts.fromLink(data, '#make=Honda&model=Civic&year=old&miles=-5&manual=7')]""")
        self.assertEqual(got[:3], [4009, True, None])
        self.assertEqual(got[3:9], [None] * 6)
        self.assertEqual(got[9], {'test': None, 'car': {'brand': 'Honda', 'model': 'Civic', 'year': 2019, 'miles': 45000, 'manual': 0, 'accident': 0}})


class ShippedFiles(unittest.TestCase):
    """The page is served with exactly the model and the listings that the tables in results/demo/ describe."""
    @classmethod
    def setUpClass(cls):
        read = lambda name: json.loads((HERE / 'demo' / name).read_text('utf-8'))
        cls.model, data = read('model.json'), read('cars.json')
        cls.cars = pd.DataFrame({c: data[c] for c in ('year', 'miles', 'manual', 'accident', 'price', 'unseen')})
        cls.cars['brand'], cls.cars['model'] = ([data[many][i] for i in data[one]] for one, many in (('brand', 'brands'), ('model', 'models')))
        cls.cars[['liters', 'cyl', 'hp', 'fuel']] = [data['engines'][i] for i in data['engine']]
        cls.p, cls.parts = (pd.read_csv(demo.RESULTS / f'{name}.csv').set_index('row') for name in ('predictions', 'contributions'))
        cls.new = cls.cars.loc[cls.p.index]

    def test_the_page_shows_what_lightgbm_predicted_for_800_cars(self):
        self.assertEqual(len(self.new), 800)
        np.testing.assert_array_equal(self.new['price'], self.p['price'])
        got = javascript(self.model, self.new)
        compare(got, self.p, self.parts, 1e-6)
        page = pd.DataFrame(got, index=self.new.index).rename(columns={'price': 'small'})
        saved = pd.read_csv(demo.RESULTS / 'metrics.csv').iloc[0]
        for name, value in demo.score(self.new, page).items():
            self.assertAlmostEqual(value, saved[name], msg=name)
        self.assertEqual([self.model['score'][k] for k in ('cars', 'median', 'inside')], [saved[k] for k in ('cars', 'median_error_pct', 'inside_range_pct')])

    def test_the_set_aside_cars_took_no_part_in_training(self):
        listed = [int(row) for row in (demo.RESULTS / 'holdout.txt').read_text().split()]
        self.assertEqual(self.cars.index[self.cars['unseen'] == 1].tolist(), listed)
        self.assertEqual(sorted(self.p.index), listed)
        known = self.cars[self.cars['unseen'] == 0].groupby(['brand', 'model'])['year'].apply(sorted)
        inside = {(brand, name): years for brand, names in self.model['models'].items() for name, (_, years) in names.items()}
        self.assertEqual(inside, known.to_dict())

    def test_the_picture_for_shared_links_is_there(self):
        page = (HERE / 'demo/index.html').read_text('utf-8')
        name = page.split('property="og:image" content="https://latkoartem.github.io/Car-price-prediction/')[1].split('"')[0]
        self.assertTrue((HERE / 'demo' / name).is_file(), name)

    def test_the_model_is_small(self):
        self.assertLess((HERE / 'demo/model.json').stat().st_size, 800_000)


if __name__ == '__main__':
    unittest.main()
