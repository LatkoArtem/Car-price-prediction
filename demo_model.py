"""The small model of the browser demo: 700 small trees instead of the three models and a classifier of train.py.

    python demo_model.py                        writes demo/model.json, demo/cars.json and the tables in results/demo/
    python demo_model.py --data used_cars.csv   the same without downloading
    python demo_model.py --compare              also scores it on every car, in the same five parts as `train.py --nested 5`

800 cars from results/demo/holdout.txt never take part in training. Every choice was made by cross-validation on the rest.

How a price is made. A LightGBM model gives the logarithm of the price. A second, smaller one gives the size of the error to
expect for such a car. The range is the price plus and minus that error, times two numbers picked so that 80% of the cars
fall inside. All errors used for this come from cross-validation, so no car was judged by a model that had seen it.
"""
import argparse
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from train import PUBLIC_DATA, SEED, errors, expensive_from, read_public

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results' / 'demo'
LEVEL = 0.8              # share of real prices that the range should hold
LEAF = 1e-4              # leaves are whole numbers of this size: 0.01% of a price
MIN_SPREAD = 0.05
CARS = ['level', 'seen', 'brand', 'year', 'miles', 'hp', 'liters', 'cyl', 'manual', 'accident', 'electric', 'hybrid', 'diesel']
FEATURES = CARS + ['near']                                  # `near` is only for the size of the error
GROUPS = {'model': ['level', 'seen', 'brand'], 'year': ['year'], 'miles': ['miles'], 'gearbox': ['manual'], 'accident': ['accident'],
          'engine': ['hp', 'liters', 'cyl', 'electric', 'hybrid', 'diesel']}
COMMON = {'learning_rate': .04, 'bagging_freq': 1, 'bagging_fraction': .8, 'feature_fraction': .7, 'seed': SEED, 'num_threads': 1,
          'deterministic': True, 'force_col_wise': True, 'verbose': -1}
# More miles or an accident never raise the price, a newer year never lowers it.
PRICE = {**COMMON, 'objective': 'huber', 'alpha': .3, 'num_leaves': 12, 'min_data_in_leaf': 8, 'lambda_l2': 3,
         'monotone_constraints': [{'year': 1, 'miles': -1, 'accident': -1}.get(name, 0) for name in CARS]}
SPREAD = {**COMMON, 'objective': 'regression', 'num_leaves': 6, 'min_data_in_leaf': 40, 'lambda_l2': 5}
PRICE_TREES, SPREAD_TREES = 600, 100

# ------------------------------------------------------------------------------------------------ cars
BRANDS = {'Land': 'Land Rover', 'Alfa': 'Alfa Romeo', 'Aston': 'Aston Martin'}
LONG_NAMES = re.compile('|'.join([
    r'Range Rover(?: Sport| Evoque| Velar)?', r'Discovery Sport', r'V8 Vantage', r'Model [3SXY]', r'Grand (?:Cherokee|Wagoneer|Caravan)', r'Santa (?:Fe|Cruz)',
    r'(?:Land|FJ) Cruiser', r'Town Car', r'Town & Country', r'Monte Carlo', r'Continental GTC?', r'Flying Spur', r'Genesis Coupe', r'Transit Connect',
    r'Mustang Mach-E', r'HUMMER EV', r'GR Corolla', r'Carrera GT', r'718 \w+', r'(?:Silverado|Sierra|Ram|Sprinter|ProMaster) \d500', r'Bolt EU?V',
    r'AMG [A-Z]+', r'SLS AMG', r'Camry Solara', r'Type 57', r'New Beetle', r'Golf (?:GTI|R)\b', r'Outlander Sport', r'Ram Van']))


def split_name(brand, model):
    """'Land', 'Rover Range Rover Sport HSE' -> 'Land Rover', 'Range Rover Sport'. The first word alone would call every Tesla 'Model'."""
    brand = BRANDS.get(brand, brand)
    model = re.sub(r'^(Rover|Romeo|Martin|New(?= Compass)) ', '', model)
    if long := LONG_NAMES.match(model):
        return brand, long[0]
    word = 'Police Interceptor' if model.startswith('Utility Police') else model.split()[0]
    if brand == 'BMW' and (series := re.match(r'M?(\d)\d\d', word)):
        word = f'{series[1]} Series'
    if brand == 'Mercedes-Benz' and word in ('CLS', 'GLA', 'G'):
        word += '-Class'
    return brand, word


def read_cars(df):
    engine, gearbox = df['engine'].str.lower(), df['transmission'].str.lower()
    number = lambda *patterns: pd.concat([pd.to_numeric(engine.str.extract(p)[0]) for p in patterns], axis=1).bfill(axis=1).iloc[:, 0]
    names = [split_name(b, m) for b, m in zip(df['brand'], df['model'])]
    electric = engine.str.contains('electric') & ~engine.str.contains('hybrid|/gas|hydrogen')
    return pd.DataFrame({
        'brand': [b for b, _ in names], 'model': [m for _, m in names], 'year': df['model_year'], 'miles': df['milage'],
        'hp': number(r'(\d+)\.\dhp'), 'liters': number(r'(\d\.\d)\d? ?l', r'\b(\d)l\b'),
        'cyl': number(r'(?:\b[vihw]-?|flat |straight )(\d{1,2})\b', r'(\d{1,2}) cylinder'),
        'fuel': df['fuel_type'].replace({'E85 Flex Fuel': 'Flex fuel', 'Plug-In Hybrid': 'Plug-in hybrid', 'not supported': 'Hydrogen', '–': np.nan}).mask(electric, 'Electric').fillna(''),
        'manual': (gearbox.str.contains(r'm/t|\bmt\b|manual') & ~gearbox.str.contains(r'auto|a/t|at/mt')).astype(int),
        'accident': (df['accident'].fillna('').str.startswith('At least')).astype(int),
        'trim': [re.sub(rf'^{re.escape(b.split()[-1])} ', '', m) if b in BRANDS.values() else m for (b, _), m in zip(names, df['model'].str.replace(r' Base$', '', regex=True))],
        'price': df['price']}, index=df.index)


def fill_gaps(cars, known):
    """Cylinders and horsepower missing in a listing, from cars of `known` with the same model and engine size, closest in year."""
    cars = cars.copy()
    for column in ('cyl', 'hp'):
        groups = {key: (g['year'].to_numpy(), g[column].to_numpy()) for key, g in known.dropna(subset=[column, 'liters']).groupby(['brand', 'model', 'liters'])}
        for i in cars.index[cars[column].isna() & cars['liters'].notna()]:
            years, values = groups.get(tuple(cars.loc[i, ['brand', 'model', 'liters']]), ([], []))
            if len(values):
                gap = abs(years - cars.at[i, 'year'])
                cars.at[i, column] = np.floor(np.median(values[gap == gap.min()]))
    return cars


# ------------------------------------------------------------------------------------------------ model
def levels(cars, log_price):
    """How dear each model is beside a car of the same age and mileage, as one number. Models with few cars lean on their make."""
    def usual(d):
        age, miles = (2024 - d['year']).to_numpy(float), d['miles'].to_numpy() / 1e4
        return np.column_stack([np.ones(len(d)), age, age ** 2, np.maximum(0, age - 15), miles, np.sqrt(miles)])
    log_price = np.asarray(log_price)
    rest = pd.Series(log_price - usual(cars) @ np.linalg.lstsq(usual(cars), log_price, rcond=None)[0], index=cars.index)
    make = rest.groupby(cars['brand']).agg(['sum', 'size'])
    make = (make['sum'] / (make['size'] + 3)).round(3)
    model = rest.groupby([cars['brand'], cars['model']]).agg(['sum', 'size'])
    model = ((model['sum'] + 4 * make.reindex(model.index.get_level_values(0)).to_numpy()) / (model['size'] + 4)).round(3)
    return {'brands': make.to_dict(), 'models': model.to_dict()}


def table(cars, level, known, brands):
    """The numbers the trees read. A make they have not met is a gap, so is anything the listing does not say."""
    keys = list(zip(cars['brand'], cars['model']))
    years = {key: g.to_numpy() for key, g in known.groupby(['brand', 'model'])['year']}
    none = np.array([])
    return pd.DataFrame({
        'level': [level['models'].get(k, level['brands'].get(k[0], 0)) for k in keys], 'seen': [len(years.get(k, none)) for k in keys],
        'brand': cars['brand'].map({b: i for i, b in enumerate(brands)}), **{c: cars[c] for c in ('year', 'miles', 'hp', 'liters', 'cyl', 'manual', 'accident')},
        'electric': cars['fuel'].isin(['Electric', 'Hydrogen']), 'hybrid': cars['fuel'].isin(['Hybrid', 'Plug-in hybrid']), 'diesel': cars['fuel'] == 'Diesel',
        'near': [int((abs(years.get(k, none) - y) <= 3).sum()) for k, y in zip(keys, cars['year'])]}, index=cars.index)[FEATURES].astype(float)


def boost(params, X, y, trees):
    return lgb.train(params, lgb.Dataset(X.to_numpy(), np.asarray(y), feature_name=list(X.columns), categorical_feature=['brand']), trees)


def fit_price(cars, log_price, brands):
    """Trains on `cars`. Their own price must not leak into `level`, so there it comes from the other four fifths of them."""
    X = table(cars, levels(cars, log_price), cars, brands)
    for a, b in KFold(5, shuffle=True, random_state=1).split(cars):
        X.loc[X.index[b], 'level'] = table(cars.iloc[b], levels(cars.iloc[a], np.asarray(log_price)[a]), cars, brands)['level']
    X['seen'] -= 1                          # a car does not count itself
    return boost(PRICE, X[CARS], log_price, PRICE_TREES)


def fit(cars):
    """Everything the demo needs, from the listings it may learn from."""
    log_price, brands = np.log(cars['price'].to_numpy()), sorted(cars['brand'].unique())
    miss, X = np.zeros(len(cars)), []
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(cars):
        seen, new = fill_gaps(cars.iloc[a], cars.iloc[a]), fill_gaps(cars.iloc[b], cars.iloc[a])
        X.append(table(new, levels(seen, log_price[a]), seen, brands))
        miss[b] = log_price[b] - fit_price(seen, log_price[a], brands).predict(X[-1][CARS].to_numpy())
    X = pd.concat(X).loc[cars.index]
    size = np.minimum(abs(miss), 1)         # one absurd price must not widen the range of every other car
    guess = np.zeros(len(cars))
    for a, b in KFold(5, shuffle=True, random_state=SEED + 1).split(cars):
        guess[b] = boost(SPREAD, X.iloc[a], size[a], SPREAD_TREES).predict(X.iloc[b].to_numpy())
    share, tail = miss / np.maximum(MIN_SPREAD, guess), min(1, (1 + LEVEL) / 2 * (1 + 1 / len(cars)))
    full = fill_gaps(cars, cars)
    model = {'price': fit_price(full, log_price, brands), 'spread': boost(SPREAD, X, size, SPREAD_TREES), 'level': levels(full, log_price), 'brands': brands,
             'known': full, 'below': round(float(np.quantile(-share, tail)), 3), 'above': round(float(np.quantile(share, tail)), 3)}
    for name in ('price', 'spread'):        # the demo keeps rounded leaves, so the tests and the scores use them too
        for i, tree in enumerate(model[name].dump_model()['tree_info']):
            for leaf in range(tree['num_leaves']):
                model[name].set_leaf_output(i, leaf, round(model[name].get_leaf_output(i, leaf) / LEAF) * LEAF)
    return model


def predict(model, cars):
    X = table(fill_gaps(cars, model['known']), model['level'], model['known'], model['brands'])
    log = model['price'].predict(X[CARS].to_numpy())
    width = np.maximum(MIN_SPREAD, model['spread'].predict(X.to_numpy()))
    return pd.DataFrame({'small': np.exp(log), 'low': np.exp(log - model['below'] * width), 'high': np.exp(log + model['above'] * width)}, index=cars.index)


# ------------------------------------------------------------------------------------------------ files
def on_grid(feature, limit):
    """Inputs are whole numbers, tenths or thousandths, so a limit between two of them can be cut to the lower one.

    LightGBM writes -1e-35 for "less than zero". That has to become the step below zero, not zero.
    """
    scale = {'liters': 10, 'level': 1000}.get(feature, 1)
    lower = float(np.floor(limit * scale + 1e-6))
    limit = (lower - (lower / scale > limit)) / scale
    return int(limit) if limit.is_integer() else limit


def pack(model):
    """Trees as lists of whole numbers. Each split is a number in one shared list of (feature, limit)."""
    splits, out = {}, {}
    for name in ('price', 'spread'):
        nodes, leaves, counts = [], [], []

        def walk(node):
            if 'leaf_index' in node or 'split_feature' not in node:
                nodes.append(-1)
                leaves.append(round(node['leaf_value'] / LEAF))
                counts.append(node.get('leaf_count', 1))
                return
            feature, limit = FEATURES[node['split_feature']], node['threshold']
            if node['decision_type'] == '==':
                limit = tuple(int(code) for code in limit.split('||'))
            else:
                limit = on_grid(feature, limit)
                assert node['missing_type'] == 'NaN' or feature not in ('hp', 'liters', 'cyl'), 'a gap would be read as zero'
            nodes.append(2 * splits.setdefault((node['split_feature'], limit), len(splits)) + (node['default_left'] and node['decision_type'] != '=='))
            walk(node['left_child'])
            walk(node['right_child'])
        for tree in model[name].dump_model()['tree_info']:
            walk(tree['tree_structure'])
        out[name] = {'nodes': nodes, 'leaves': leaves, 'counts': counts}
    known, models = model['known'], {}
    for (brand, name), years in known.groupby(['brand', 'model'])['year']:
        models.setdefault(brand, {})[name] = [model['level']['models'][brand, name], sorted(years.tolist())]
    return {'features': FEATURES, 'inputs': len(CARS), 'groups': GROUPS, 'splitFeature': [f for f, _ in splits], 'splitValue': [v for _, v in splits],
            'leafUnit': LEAF, 'minSpread': MIN_SPREAD, 'below': model['below'], 'above': model['above'], 'makes': model['brands'], 'brands': model['level']['brands'], 'models': models, **out}


def listings(cars, model, holdout):
    """The listings for the page, by columns: names and engines once, then numbers that point at them."""
    cars = fill_gaps(cars, model['known'])
    engine = list(zip(cars['liters'].fillna(0), cars['cyl'].fillna(0).astype(int), cars['hp'].fillna(0).astype(int), cars['fuel']))
    out, whole = {}, lambda v: int(v) if float(v).is_integer() else v
    for column, values, many in (('brand', cars['brand'], 'brands'), ('model', cars['model'], 'models'), ('trim', cars['trim'], 'trims'), ('engine', engine, 'engines')):
        order = {v: i for i, v in enumerate(sorted(set(values)))}
        out[many] = [[whole(v[0]) or None, v[1] or None, v[2] or None, v[3]] if column == 'engine' else v for v in order]
        out[column] = [order[v] for v in values]
    out |= {c: cars[c].tolist() for c in ('year', 'miles', 'manual', 'accident', 'price')}
    return out | {'unseen': cars.index.isin(holdout).astype(int).tolist()}


def score(cars, p):
    off = abs(p['small'] - cars['price'])
    return {'cars': len(cars), 'median_error_pct': round(float((off / cars['price']).median() * 100), 1), 'mae': round(float(off.mean())),
            'inside_range_pct': round(float(cars['price'].between(p['low'], p['high']).mean() * 100), 1),
            'median_range_pct': round(float(((p['high'] - p['low']) / p['small']).median() * 100))}


def compare(raw, cars):
    """The small model beside the large one, whose scores train.py saved: the same five parts, each scored by a model trained on the rest."""
    split = StratifiedKFold(5, shuffle=True, random_state=SEED).split(raw, raw['price'] < expensive_from(raw['price']))
    p = pd.concat([predict(fit(cars.iloc[a]), cars.iloc[b]) for a, b in split]).sort_index()
    large = pd.read_csv(ROOT / 'results' / 'public' / 'metrics.csv').set_index(['scoring', 'model']).loc[('unseen', 'Ridge blend')]
    names = ['median_error_pct', 'mae', 'rmse', 'log_rmse']
    rows = {'Small, demo_model.py': errors(cars['price'], p['small']), 'Large, train.py --nested 5': large, 'Median price for every car': errors(cars['price'], np.full(len(cars), cars['price'].median()))}
    out = pd.DataFrame([{'model': name, 'cars': len(cars), **{n: round(float(e[n]), 4 if n == 'log_rmse' else 1) for n in names}} for name, e in rows.items()])
    out['inside_range_pct'] = [score(cars, p)['inside_range_pct'], np.nan, np.nan]
    return out


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, pd.DataFrame):
        data.to_csv(path, index=False, lineterminator='\n')
    else:
        path.write_text(json.dumps(data, separators=(',', ':'), ensure_ascii=False) + '\n', 'utf-8', newline='\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=PUBLIC_DATA, help='used_cars.csv, a path or an address (default: download it from Kaggle)')
    ap.add_argument('--compare', action='store_true', help='also compare with the large model on every car (a few minutes)')
    a = ap.parse_args()
    raw = read_public(a.data)
    holdout = [int(row) for row in (RESULTS / 'holdout.txt').read_text().split()]

    cars = read_cars(raw)
    known, new = cars.drop(index=holdout), cars.loc[holdout]
    model = fit(known)
    p = predict(model, new)
    limits = [20_000, 40_000]
    price, near = new['price'], table(new, model['level'], model['known'], model['brands'])['near']
    parts = {'all': price > 0, f'under ${limits[0]:,}': price < limits[0], f'${limits[0]:,} to ${limits[1]:,}': price.between(*limits), f'over ${limits[1]:,}': price > limits[1],
             'fewer than 5 similar cars': near < 5, '5 or more similar cars': near >= 5}
    rows = [{'listings': part, **score(new[at], p[at])} for part, at in parts.items()]
    metrics = pd.DataFrame(rows)
    save(RESULTS / 'metrics.csv', metrics)
    save(RESULTS / 'predictions.csv', p.round(2).assign(row=holdout, price=price)[['row', 'price', 'small', 'low', 'high']])

    brief = lambda r: {'cars': r['cars'], 'median': r['median_error_pct'], 'inside': r['inside_range_pct']}
    packed = pack(model) | {'score': {**brief(rows[0]), 'limits': limits, 'tiers': [brief(r) for r in rows[1:4]]}}
    save(ROOT / 'demo' / 'model.json', packed)
    save(ROOT / 'demo' / 'cars.json', listings(cars, model, holdout))
    X = table(fill_gaps(new, model['known']), model['level'], model['known'], model['brands'])
    parts = pd.DataFrame(model['price'].predict(X[CARS].to_numpy(), pred_contrib=True), columns=[*CARS, 'average']).round(6)
    save(RESULTS / 'contributions.csv', parts.assign(row=holdout)[['row', *parts.columns]])
    print(metrics.to_string(index=False))
    print(f'Range: the price minus {model["below"]} and plus {model["above"]} expected errors, on the logarithm of the price')
    for name in ('model.json', 'cars.json'):
        print(f'demo/{name}: {(ROOT / "demo" / name).stat().st_size / 1000:,.0f} kB')
    if a.compare:
        against = compare(raw, cars)
        save(RESULTS / 'against_large.csv', against)
        print(against.to_string(index=False, na_rep=''))


if __name__ == '__main__':
    main()
