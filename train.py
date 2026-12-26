"""Used car prices in two stages. The pipeline of car-pred.ipynb as one script.

    python train.py                                    public data, 10 folds x 3 bags as in the notebook
    python train.py --folds 5 --bags 1 --nested 5      quick run, plus a score on rows the pipeline never saw
    python train.py --competition playground-series-s4e9 --device gpu      full competition data, writes submission.csv

Tables go to the folder given by --out.
"""
import argparse
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold

# 4,009 cars, real and synthetic mixed, CC BY 4.0, downloads without an account. The notebook used the same version.
PUBLIC_DATA = ('https://www.kaggle.com/api/v1/datasets/download/'
               'taeefnajib/used-car-price-prediction-dataset?datasetVersionNumber=1')
SEED = 42
CATEGORICAL = ['brand', 'model_base', 'fuel_type', 'transmission_type', 'ext_main_color', 'int_main_color', 'model_year']
NUMERICAL = ['milage_mi', 'num_of_gears', 'engine_hp', 'engine_liters', 'num_of_cylinders',
             'accident_numeric', 'clean_title_numeric', 'brand_tier', 'car_age']

TRANSMISSION = {r'single-speed': '1-speed', r'9g-tronic': '9-speed', r'6 speed mt': '6-speed m/t',
                r'manual, 6-spd': '6-speed m/t', r'\bat/mt\b': 'a/t m/t'}
AUTOMATIC = r'a/t|automatic|auto|at|steptronic|w/dual shift|w/cmdshft|drivelogic|overdrive|cvt|variable'
EXTERIOR = {'black': 'black', 'white': 'white', 'gray': 'gray', 'grey': 'gray', 'silver': 'silver', 'blue': 'blue',
            'red': 'red', 'green': 'green', 'gold': 'gold', 'brown': 'brown', 'orange': 'orange', 'beige': 'beige',
            'yellow': 'yellow', 'purple': 'purple', 'cream': 'beige', 'tan': 'beige'}
INTERIOR = {word: color for color, words in {
    'Black': 'black ebony onyx blk beluga', 'White': 'white ice pearl', 'Gray': 'gray grey graphite ash charcoal slate',
    'Silver': 'silver quarzit', 'Blue': 'blue navy cobalt rhapsody', 'Red': 'red pimento hotspur garnet sakhir',
    'Green': 'green agave cypress saiga', 'Gold': 'gold', 'Brown': 'brown chestnut mocha walnut cocoa saddle',
    'Beige': 'beige parchment camel ivory macchiato', 'Orange': 'orange tangerine', 'Yellow': 'yellow',
    'Purple': 'purple'}.items() for word in words.split()}
BRAND_TIER = {brand: tier for tier, brands in {
    3: ['Aston Martin', 'Bentley', 'Bugatti', 'Ferrari', 'Lamborghini', 'Maybach', 'McLaren', 'Rolls-Royce', 'Karma'],
    2: ['Acura', 'Alfa Romeo', 'Audi', 'BMW', 'Cadillac', 'Genesis', 'INFINITI', 'Jaguar', 'Land Rover', 'Lexus',
        'Lincoln', 'Maserati', 'Mercedes-Benz', 'Porsche', 'Tesla', 'Volvo', 'Polestar', 'Lucid'],
    1: ['Buick', 'GMC', 'MINI', 'Hummer']}.items() for brand in brands}


# ------------------------------------------------------------------------------------------------ data
def read_public(path):
    """used_cars.csv keeps prices and mileage as text: "$10,300", "51,000 mi."."""
    df = pd.read_csv(path, compression='infer' if str(path).endswith(('.csv', '.zip')) else 'zip')
    for col in ('milage', 'price'):
        df[col] = df[col].str.replace(r'\D', '', regex=True).astype('int64')
    return df


def first_match(text, words, default):
    return next((value for word, value in words.items() if word in text), default) if isinstance(text, str) else default


def extract(df):
    """Features that need only the row itself."""
    gearbox = df['transmission'].str.lower().replace(TRANSMISSION, regex=True)
    engine = df['engine'].str.lower()
    cylinders = engine.str.extract(r'((?:v|i|h|w|flat)\d{1,2}|\d{1,2}[ -]cylinder)')[0]
    number = lambda text, pattern: pd.to_numeric(text.str.extract(pattern)[0])
    out = pd.DataFrame({
        'brand': df['brand'],
        'model_base': df['model'].str.lower().str.strip().str.extract(r'^([a-z0-9-]+)')[0],
        'fuel_type': df['fuel_type'].replace({'–': 'Unknown', 'not supported': 'Unknown'}).fillna('Unknown'),
        'transmission_type': np.select([gearbox.str.contains('m/t|manual', na=False), gearbox.str.contains(AUTOMATIC, na=False)],
                                       ['Manual', 'Automatic'], 'Unknown'),
        'ext_main_color': df['ext_col'].str.lower().map(lambda x: first_match(x, EXTERIOR, 'other')),
        'int_main_color': df['int_col'].str.lower().map(lambda x: first_match(x, INTERIOR, 'Other')),
        'model_year': df['model_year'],
        'milage_mi': df['milage'],
        'num_of_gears': number(gearbox, r'(\d{1,2})[ -]?(?:speed|spd)'),
        'engine_hp': number(engine, r'(\d{1,4}\.\d)hp'),
        'engine_liters': number(engine, r'(\d\.\d)[ ]?(?:l|liter)'),
        'num_of_cylinders': number(cylinders, r'(\d+)'),
        'accident_numeric': (df['accident'] != 'None reported').astype(int),
        'clean_title_numeric': (df['clean_title'] != 'Yes').astype(int),
        'brand_tier': df['brand'].map(BRAND_TIER).fillna(0).astype(int),
        # The notebook counts from 2024 for training rows and from 2025 for the test file. Here it is 2024 for both.
        'car_age': 2024 - df['model_year'],
    })
    return out[NUMERICAL + CATEGORICAL]


def usual(s):
    s = s.dropna()
    return Counter(s).most_common(1)[0][0] if len(s) else np.nan


def usual_smallest(s):
    return s.mode().iloc[0] if s.notna().any() else np.nan


def trimmed_mean(s):
    q1, q3 = s.quantile(.25), s.quantile(.75)
    return s[s.between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))].mean()


def fill_gaps(df, train):
    """Fill missing values with statistics of the rows marked in `train`, so a new row never affects them."""
    df = df.copy()
    typical = lambda col, keys, stat: df[col].where(train).groupby([df[k] for k in keys]).transform(stat)

    df['transmission_type'] = df['transmission_type'].replace('Unknown', np.nan)
    df['transmission_type'] = df['transmission_type'].fillna(typical('transmission_type', ['brand'], usual)).fillna('Unknown')

    df['engine_liters'] = df['engine_liters'].fillna(typical('engine_liters', ['brand'], 'mean').round(1))
    df['engine_liters'] = df['engine_liters'].fillna(df.loc[train, 'engine_liters'].mean())

    df['num_of_cylinders'] = df['num_of_cylinders'].fillna(typical('num_of_cylinders', ['brand'], 'mean'))
    df['num_of_cylinders'] = df['num_of_cylinders'].fillna(df.loc[train, 'num_of_cylinders'].mode()[0]).round().astype('int64')

    mean_hp = df.loc[train, 'engine_hp'].mean()
    df['engine_hp'] = df['engine_hp'].fillna(typical('engine_hp', ['brand'], trimmed_mean)).fillna(mean_hp).round().astype(int)

    df['num_of_gears'] = df['num_of_gears'].fillna(typical('num_of_gears', ['brand', 'transmission_type'], usual_smallest))
    df['num_of_gears'] = df['num_of_gears'].fillna(df.loc[train, 'num_of_gears'].mode()[0]).astype(int)

    df[CATEGORICAL] = df[CATEGORICAL].astype(str).replace('nan', 'Unknown')
    return df


def prepare(train, new):
    """Returns features and prices of the training rows without repeats, and features of the new rows."""
    both = pd.concat([extract(train), extract(new)], ignore_index=True)
    both = fill_gaps(both, np.arange(len(both)) < len(train))
    X, y = both[:len(train)], train['price'].reset_index(drop=True)
    keep = ~X.assign(price=y).duplicated()
    return X[keep].reset_index(drop=True), y[keep].reset_index(drop=True), both[len(train):].reset_index(drop=True)


def to_codes(X, new, rare=5):
    """Categories as numbers. Values seen fewer than `rare` times, or never seen, become 0.

    Two repairs to the notebook. It numbers the test file separately, so one number could mean two brands: here both use the
    training codes. And it shifts the codes by one before it looks for rare ones, so it zeroes their neighbours instead.
    """
    X, new = X.copy(), new.copy()
    for col in CATEGORICAL:
        count = X[col].value_counts()
        code = {value: i for i, value in enumerate(sorted(count.index), 1) if count[value] >= rare}
        X[col], new[col] = (d[col].map(code).fillna(0).astype(int) for d in (X, new))
    return X, new


# ------------------------------------------------------------------------------------------------ models
# Parameters are the ones in the notebook. `Bayesian` is what CatBoost picks on a GPU, on a CPU it has to be asked for.
def classifier(seed, device, threads):
    return CatBoostClassifier(early_stopping_rounds=50, use_best_model=True, cat_features=CATEGORICAL, min_data_in_leaf=16,
                              learning_rate=0.03355, random_strength=11.66, l2_leaf_reg=17.70, max_depth=10, subsample=0.9479,
                              border_count=130, bootstrap_type='Bernoulli', task_type=device.upper(), thread_count=threads,
                              random_state=seed, verbose=False, allow_writing_files=False)


def lgbm5(seed, device, threads):
    return LGBMRegressor(objective='regression_l1', metric='rmse', n_estimators=2000, early_stopping_round=50,
                         learning_rate=0.023997170627003427, num_leaves=227, max_bin=16821, subsample=0.9729362350115525,
                         colsample_bytree=0.7007843685843634, min_child_samples=80, n_jobs=threads, verbose=-1, random_state=seed,
                         deterministic=True, force_col_wise=True)


def lgbm1(seed, device, threads):
    return LGBMRegressor(objective='regression_l1', metric='rmse', n_estimators=2000, early_stopping_round=50,
                         learning_rate=0.01823700419414591, num_leaves=416, subsample=0.9716914679695505,
                         colsample_bytree=0.7110963652306839, min_child_samples=61, reg_alpha=6.341258689888004e-05,
                         reg_lambda=0.00341440289172701, n_jobs=threads, verbose=-1, random_state=seed,
                         deterministic=True, force_col_wise=True)


def catboost(seed, device, threads):
    return CatBoostRegressor(loss_function='RMSE', learning_rate=0.03355311405703999, min_data_in_leaf=16,
                             l2_leaf_reg=17.703146378123996, random_strength=11.663619399375248, max_depth=10, border_count=130,
                             bootstrap_type='Bayesian', bagging_temperature=24.032067560148384, iterations=20000,
                             early_stopping_rounds=25, cat_features=CATEGORICAL, task_type=device.upper(), thread_count=threads,
                             random_state=seed, verbose=False, allow_writing_files=False)


def expensive_from(price):
    """Prices from this value up are outliers: the third quartile plus 1.5 interquartile ranges."""
    q1, q3 = price.quantile(.25), price.quantile(.75)
    return q3 + 1.5 * (q3 - q1)


def run(train, new, folds, bags, device='cpu', log=lambda text: None):
    """Trains both stages on `train`. Returns true prices, out-of-fold predictions and predictions for `new`."""
    X, price, X_new = prepare(train, new)
    low = (price < expensive_from(price)).astype(int)
    log_price = np.log1p(price)

    # Small data keeps one core busy per model, so on a CPU the folds train side by side. A GPU takes one model at a time.
    cores = os.cpu_count() or 1
    jobs = 1 if device == 'gpu' else min(folds * bags, cores)
    plan = [(seed, a, b) for seed in range(SEED, SEED + bags)
            for a, b in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, low)]

    def cross_fit(name, make, X, X_new, target):
        def one(step):
            seed, a, b = step
            model = make(seed, device, max(1, cores // jobs)).fit(X.iloc[a], target.iloc[a], eval_set=[(X.iloc[b], target.iloc[b])])
            predict = (lambda d: model.predict_proba(d)[:, 1]) if hasattr(model, 'predict_proba') else model.predict
            return b, predict(X.iloc[b]), predict(X_new) if len(X_new) else 0

        oof, out = np.zeros(len(X)), np.zeros(len(X_new))
        with ThreadPoolExecutor(jobs) as pool:
            for b, seen, new in pool.map(one, plan):
                oof[b] += seen / bags
                out += new / len(plan)
        log(f'  {name}: {len(plan)} models trained')
        return oof, out

    p, p_new = cross_fit('stage one, CatBoost classifier', classifier, X, X_new, low)
    X, X_new = X.assign(price_is_low_feat=p), X_new.assign(price_is_low_feat=p_new)
    X_codes, X_new_codes = to_codes(X, X_new)
    as_category = lambda d: d.astype(dict.fromkeys(CATEGORICAL, 'category'))
    X, X_new = as_category(X), as_category(X_new)
    parts = {'LGBM5': cross_fit('LGBM5', lgbm5, X_codes, X_new_codes, log_price),
             'LGBM1': cross_fit('LGBM1', lgbm1, X, X_new, log_price),
             'CatBoost': cross_fit('CatBoost', catboost, X, X_new, log_price)}

    oof, out = (pd.DataFrame({name: part[i] for name, part in parts.items()}) for i in (0, 1))
    ridge = RidgeCV(alphas=np.logspace(-3, 2, 50)).fit(oof, log_price)
    oof['Ridge blend'] = ridge.predict(oof)
    out['Ridge blend'] = ridge.predict(out) if len(out) else []
    dollars = lambda d: np.expm1(d).clip(lower=0)
    return {'price': price, 'oof': dollars(oof).assign(price_is_low_feat=p), 'new': dollars(out).assign(price_is_low_feat=p_new),
            'weights': dict(zip(parts, ridge.coef_)), 'expensive_from': expensive_from(price),
            'cars': X[['brand', 'model_base', 'model_year', 'milage_mi']]}


# ------------------------------------------------------------------------------------------------ scores
def errors(price, p):
    return {'rmse': root_mean_squared_error(price, p), 'mae': mean_absolute_error(price, p), 'median_error_pct': (abs(p - price) / price).median() * 100,
            'log_rmse': root_mean_squared_error(np.log1p(price), np.log1p(p))}


def score(price, predictions, scoring, limit):
    rows = [{'scoring': scoring, 'model': 'CatBoost classifier', 'auc': roc_auc_score(price < limit, predictions['price_is_low_feat'])}]
    return rows + [{'scoring': scoring, 'model': name, **errors(price, p)} for name, p in predictions.drop(columns='price_is_low_feat').items()]


def worst_cars(cars, price, p):
    """What part of the whole squared error comes from the 1, 2, 3... worst predictions, and the RMSE of all the other cars.

    The car, its price and its prediction are of the last one in the group.
    """
    part = ((p - price) ** 2).sort_values(ascending=False).cumsum()
    sizes = [n for n in (1, 2, 3, 5, 10, 20, 50) if n < len(part)]
    at = part.index[[n - 1 for n in sizes]]
    out = cars.loc[at].assign(price=price[at], predicted=p[at].round().astype(int))
    out.insert(0, 'worst_cars', sizes)
    out.insert(1, 'share_of_squared_error', (part[at] / part.iloc[-1]).round(4))
    out.insert(2, 'rmse_of_the_rest', (((part.iloc[-1] - part[at]) / (len(part) - np.array(sizes))) ** .5).round(2))
    return out


def typical_cars(cars, price, p):
    """Three ordinary predictions: 25%, 50% and 75% of all cars have a smaller error than these."""
    error = (abs(p - price) / price * 100).sort_values(kind='stable')
    at = error.index[[len(error) * quarter // 4 for quarter in (1, 2, 3)]]
    return cars.loc[at].assign(price=price[at], predicted=p[at].round().astype(int), error_pct=error[at].round(1))


def nested(train, outer, folds, bags, device, log):
    """Every row is predicted by a full pipeline, both stages and Ridge, that was trained without it."""
    out = []
    split = StratifiedKFold(outer, shuffle=True, random_state=SEED).split(train, train['price'] < expensive_from(train['price']))
    for i, (a, b) in enumerate(split, 1):
        log(f'Unseen part {i} of {outer}')
        out.append(run(train.iloc[a], train.iloc[b], folds, bags, device)['new'].set_index(train.index[b]))
    return pd.concat(out).sort_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=PUBLIC_DATA, help='used_cars.csv, a path or an address (default: download it from Kaggle)')
    ap.add_argument('--competition', type=Path, help='folder with train.csv and test.csv of playground-series-s4e9, added to --data')
    ap.add_argument('--folds', type=int, default=10)
    ap.add_argument('--bags', type=int, default=3, help='how many times to repeat the folds with another seed')
    ap.add_argument('--nested', type=int, default=0, metavar='N', help='also hide 1/N of the rows from the whole pipeline, N times')
    ap.add_argument('--device', choices=['cpu', 'gpu'], default='cpu', help='for CatBoost. LightGBM always uses the CPU')
    ap.add_argument('--out', type=Path, default=Path('out'))
    a = ap.parse_args()
    say = lambda text: print(text, flush=True)

    train = read_public(a.data)
    test = train.head(0)
    if a.competition:
        train = pd.concat([pd.read_csv(a.competition / 'train.csv').drop(columns='id'), train], ignore_index=True)
        test = pd.read_csv(a.competition / 'test.csv')
    say(f'{len(train):,} cars with a price, {len(test):,} without. {a.folds} folds x {a.bags} bags on {a.device}.')

    result = run(train, test, a.folds, a.bags, a.device, say)
    price, limit = result['price'], result['expensive_from']
    say(f'{len(price):,} cars after removing repeats. Expensive means ${limit:,.0f} or more: {(price >= limit).sum():,} cars.')
    say('Ridge weights: ' + ', '.join(f'{k} {v:.4f}' for k, v in result['weights'].items()))
    rows = score(price, result['oof'], 'out-of-fold', limit)
    if a.nested:
        unseen = nested(train, a.nested, a.folds, a.bags, a.device, say)
        rows += score(train['price'], unseen, 'unseen', limit)
    rows.append({'scoring': 'no model', 'model': 'Median price for every car', **errors(price, np.full(len(price), price.median()))})

    a.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows, columns=['scoring', 'model', 'rmse', 'mae', 'median_error_pct', 'log_rmse', 'auc'])
    table = table.round({'rmse': 2, 'mae': 2, 'median_error_pct': 1, 'log_rmse': 4, 'auc': 4})
    table.to_csv(a.out / 'metrics.csv', index=False, lineterminator='\n')
    worst = worst_cars(result['cars'], price, result['oof']['Ridge blend'])
    worst.to_csv(a.out / 'worst_cars.csv', index=False, lineterminator='\n')
    typical = typical_cars(result['cars'], price, result['oof']['Ridge blend'])
    typical.to_csv(a.out / 'typical_cars.csv', index=False, lineterminator='\n')
    result['cars'].join(result['oof']).assign(price=price).round(4).to_csv(a.out / 'oof.csv', index=False, lineterminator='\n')
    if a.competition:
        pd.DataFrame({'id': test['id'], 'price': result['new']['Ridge blend']}).to_csv(a.out / 'submission.csv', index=False, lineterminator='\n')
    say(table.to_string(index=False, na_rep=''))
    say('Squared error of the blend in its worst cars: ' + ', '.join(f'worst {n} {s:.0%}' for n, s in zip(worst['worst_cars'], worst['share_of_squared_error'])))
    say(typical.to_string(index=False))
    say(f'Saved to {a.out}')


if __name__ == '__main__':
    main()
