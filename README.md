<p>
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/header.webp">
  <img src="assets/header-motion.webp" alt="Used Car Prices: a car drawn in rows of light with the project's own code" width="100%">
</picture>
</p>

Predicts the price of a used car from its listing: brand, model, year, mileage, engine, gearbox, colours and history. Made for the Kaggle competition [Regression of Used Car Prices](https://www.kaggle.com/competitions/playground-series-s4e9). A small public dataset is enough to run it, without an account.

| **13.6%** | **$73,225** | **192,428** |
|---|---|---|
| median error on the public dataset, 48.3% if every car gets the median price | RMSE in the original run on Kaggle, cross-validation | rows in the original run, about 98% of them synthetic |

The first number is from a run you can repeat, [results/public/metrics.csv](results/public/metrics.csv). The other two are saved outputs of [car-pred.ipynb](car-pred.ipynb), and [results/notebook.csv](results/notebook.csv) lists each with its cell. RMSE counts large misses most. On the public dataset 87% of the squared error comes from three cars out of 4,009: two supercars and one listing whose price is most likely wrong. So RMSE says little about an ordinary car.

**Most cars in the original run are not real listings.** Kaggle [generated the competition rows](https://www.kaggle.com/competitions/playground-series-s4e9/data) with a deep learning model trained on the public dataset. That is 188,533 of 192,542 rows, counted before repeats were removed. The other 4,009 are the public dataset itself, and [its author says](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset) that it mixes real and synthetic cars, without marking which are which. How well the model does on real listings alone has not been checked.

<img src="assets/divider.webp" alt="" width="100%">

## What it predicts

| Car | Price | Prediction |
|---|---|---|
| Mercedes-Benz AMG, 2020, 6,600 miles | $128,900 | $121,198, off by 6.0% |
| Chevrolet Tahoe, 2021, 41,050 miles | $62,900 | $54,324, off by 13.6% |
| RAM 1500, 2021, 70,968 miles | $34,000 | $42,607, off by 25.3% |

These are ordinary cars of the public dataset, not the best ones: a quarter of all predictions is closer than the first, half is closer than the second, and a quarter is further off than the third. The three models that made each price were not trained on that car. [results/public/typical_cars.csv](results/public/typical_cars.csv)

## How it works

```mermaid
flowchart LR
  A["Listing"]:::warm --> B["16 features"]:::soft --> C["Low or high price?"]:::soft --> D["3 models"]:::soft --> E["Price"]:::cool ~~~ F[" "]:::gap
  classDef warm fill:#0C0F18,stroke:#FF4A1C,color:#F4F6FF
  classDef soft fill:#0C0F18,stroke:#FFB35C,color:#F4F6FF
  classDef cool fill:#0C0F18,stroke:#2F6BFF,color:#F4F6FF
  classDef gap fill:none,stroke:none
```

A listing has 11 fields. They become 16 features, half of them read from free text such as `300.0HP 3.7L V6 Cylinder Engine`.

A few cars cost many times more than the rest. So a CatBoost classifier first estimates the probability that the price is under a limit, the third quartile plus 1.5 interquartile ranges. The limit is worked out from the data: $99,250 in the original run, $99,175 on the public dataset. That probability becomes one more feature, `price_is_low_feat`, for three regressors that learn the logarithm of the price: two LightGBM models and one CatBoost. Every car gets it from classifiers that were not trained on that car. Ridge regression then blends the three.

## Three cars out of 4,009 make 87% of the squared error

<img src="assets/squared-error.webp" alt="Share of the squared error in the worst predictions: 1 car 52%, 2 cars 73%, 3 cars 87%, 5 cars 88%, 10 cars 92%, 20 cars 95%, 50 cars 97%" width="100%">

Share of the whole squared error, %, in the 1, 2, 3, 5, 10, 20 and 50 worst predictions. Public dataset, [results/public/worst_cars.csv](results/public/worst_cars.csv). The steps on the axis are not to scale.

**The first one is most likely a wrong price in the dataset.** It is a Maserati Quattroporte of 2005 with 32,000 miles, listed for $2,954,083. Two such cars of 2006 are listed for $16,500 and $18,000 ([all Quattroportes](results/public/quattroporte.txt)), and the model says $20,247. Without this one listing the same predictions have an RMSE of 44,333 instead of 64,124. The dataset does not say whether this row is real or synthetic. It stays in the data, as in the original run, and a run with it removed has not been made.

The other two are supercars that the model really misses: a Bugatti Veyron for $1,950,995, predicted at $81,900, and a Porsche Carrera GT for $1,599,000, predicted at $126,529. RMSE mostly measures these three. For half of the cars the prediction is within 13.6% of the price.

## Results

LGBM5 and LGBM1 are two LightGBM models with different parameters: the first gets brand, model and the other categories as numbers, the second as categories. A bag is one repeat of all folds with another seed.

**Original run**, competition and public data together, 192,428 rows, about 98% of them synthetic, 10 folds x 3 bags:

| Model | RMSE, $ | MAE, $ | Weight in the blend | Cell |
|---|---|---|---|---|
| LGBM5 | 73,441.26 | 16,897.67 | 0.6785 | In [17] |
| LGBM1 | 73,561.18 | not printed | 0.1876 | In [12] |
| CatBoost | 73,358.82 | not printed | 0.1575 | In [18] |
| **Ridge blend** | **73,225.27** | **16,937.70** | | In [31] |

The blend is 0.2% better than CatBoost alone, and its MAE is slightly worse than that of LGBM5. The three models make almost the same predictions, with correlations from 0.9913 to 0.9963 (chart under In [25]), so there is little to gain from mixing them. The first stage has an AUC of 0.8877 (In [8]). That is the chance that a random car under $99,250 gets a higher probability than a random car above it.

**Run you can repeat**, public dataset only, 5 folds x 1 bag, [results/public/metrics.csv](results/public/metrics.csv):

| Model | RMSE, $ | MAE, $ | Median error | RMSE on unseen cars, $ | MAE on unseen cars, $ |
|---|---|---|---|---|---|
| LGBM5 | 64,717.61 | 10,098.97 | 14.2% | 64,648.20 | 9,953.37 |
| LGBM1 | 64,509.55 | 9,945.52 | 13.7% | 64,508.34 | 9,789.52 |
| CatBoost | 65,415.99 | 11,321.87 | 16.4% | 65,403.73 | 11,210.27 |
| **Ridge blend** | **64,124.44** | **9,868.00** | **13.6%** | **64,153.23** | **9,763.29** |
| Median price for every car | 79,859.30 | 27,040.10 | 48.3% | | |

The first three columns are scored as in the notebook. For the last two a fifth of the cars was hidden from the whole pipeline, five times, with `--nested 5`. The first stage, with the limit at $99,175, has an AUC of 0.9854, and 0.9839 on unseen cars.

## Run it

Python 3.12, no Kaggle account.

```bash
git clone https://github.com/LatkoArtem/Car-price-prediction
cd Car-price-prediction
python -m venv .venv
source .venv/bin/activate      # Windows: source .venv/Scripts/activate
pip install -r requirements.txt
python train.py --folds 5 --bags 1
```

It downloads the [Used Car Price Prediction Dataset](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset) by Taeef Najib (4,009 cars, real and synthetic, CC BY 4.0), trains 20 models and writes the tables to `out/`. That took 13 minutes on a busy 12-thread laptop CPU ([output](results/public/run.txt)). Adding `--nested 5`, which fills the last two columns above, repeats the work five more times. If the download fails, save `used_cars.csv` from that page and add `--data used_cars.csv`. All options: `python train.py --help`.

Tests use made-up cars and take about a minute. They also run the feature cells of the notebook and check that `train.py` builds the same features:

```bash
python -m unittest -v
```

**The full competition data** needs a free Kaggle account and [accepted rules](https://www.kaggle.com/competitions/playground-series-s4e9/rules). The rules do not allow passing the files on, so they are not here.

```bash
pip install kaggle
kaggle auth login              # opens a browser, asks you to sign in
kaggle competitions download -c playground-series-s4e9
python -m zipfile -e playground-series-s4e9.zip playground-series-s4e9
python train.py --competition playground-series-s4e9 --device gpu      # writes out/submission.csv
```

The tests run `--competition` on made-up files of the same format, on the CPU. The real files have not been tried, so it is not known how long they take. `--device gpu` needs an NVIDIA card and moves only CatBoost to it. On the small dataset it does not pay off: two folds took 18 minutes with an RTX 3050 and 6 minutes without it ([output](results/public/gpu.txt)).

## How the script differs from the notebook

The notebook is kept as a record of the original run. Its comments and printed text are in Ukrainian, and one printed line says four models where there are three. "Run All" stops at In [10], a cell with the stray word `fffj`, and the paths work only on Kaggle. `train.py` has the same features and model parameters, and repairs four things, so its numbers on the full data will not be exactly the same:

- The age of a car was counted from 2024 for training and from 2025 for the test file.
- Categories for LGBM5 were numbered separately in the test file, so one number could mean two brands.
- Rare categories were meant to become 0, but the codes had already moved by one, so their neighbours became 0.
- Gaps in the test file were filled with overall averages, not with averages of the brand as in training.

## What it does not do yet

- **It has not been checked on real listings alone.** The competition rows are generated, and the public dataset mixes real and synthetic cars without marking them. So neither the 13.6% nor the RMSE says how far off the model is on cars that are really for sale.
- **The cross-validation is not fully clean.** Ridge is trained and scored on the same predictions. Early stopping looks at the fold that is then scored. The stage-one probabilities used to train the regressors come from classifiers that also saw prices from the scored fold, so a little information can leak. On the public dataset this changed little: the blend has an RMSE of 64,124 this way and 64,153 on unseen cars. On the competition data it was not measured.
- **There is no command that prices a single listing.** New cars are priced only in bulk, from a file in the format of the competition's `test.csv`.
- **It is not known how much the first stage helps.** There is no saved run without it.
- **The search for parameters cannot be repeated from here.** The Optuna code is in In [16], but the lines that start the search are commented out and its results were not saved. It scores each regressor on one fold only.
- **It misses rare expensive cars** and gives one number, without a range.
- Trained models are not published.

## License

[MIT](LICENSE) for the code. The data belongs to its authors.
