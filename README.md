<p>
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/header.webp">
  <img src="assets/header-motion.webp" alt="Used Car Prices: a car drawn in rows of light with the project's own code" width="100%">
</picture>
</p>

Predicts the price of a used car from its listing: brand, model, year, mileage, engine, gearbox, colours and history. Made for the Kaggle competition [Regression of Used Car Prices](https://www.kaggle.com/competitions/playground-series-s4e9). A small public dataset is enough to run it, without an account.

| **$73,225** | **0.8877** | **192,428** |
|---|---|---|
| RMSE of the final blend, cross-validation | AUC of the first stage, cross-validation | cars in training |

These are the saved outputs of the original run on Kaggle in [car-pred.ipynb](car-pred.ipynb). [results/notebook.csv](results/notebook.csv) lists every number with its cell. The author's private leaderboard score is 63,159.07806. Nothing in this repository can confirm it, and it is measured on other cars, so do not compare the two.

<img src="assets/divider.webp" alt="" width="100%">

## How it works

```mermaid
flowchart LR
  A["Listing<br/>11 fields"]:::warm --> B["Features<br/>16, most from text"]:::soft --> C["Stage one<br/>is it under $99,250?"]:::soft --> D["Stage two<br/>2 LightGBM, 1 CatBoost"]:::soft --> E["Price<br/>Ridge blends three"]:::cool ~~~ F[" "]:::gap
  classDef warm fill:#0C0F18,stroke:#FF4A1C,color:#F4F6FF
  classDef soft fill:#0C0F18,stroke:#FFB35C,color:#F4F6FF
  classDef cool fill:#0C0F18,stroke:#2F6BFF,color:#F4F6FF
  classDef gap fill:none,stroke:none
```

A few cars cost many times more than the rest. So a CatBoost classifier first estimates the probability that a car is not one of them, which here means a price under $99,250: the third quartile plus 1.5 interquartile ranges. That probability becomes one more feature, `price_is_low_feat`, for three regressors that learn the logarithm of the price. For a training car it always comes from a classifier that was not trained on that car. Ridge regression then blends the three.

## Three cars out of 4,009 make 87% of the squared error

<img src="assets/squared-error.webp" alt="Share of the squared error in the worst predictions: 1 car 52%, 2 cars 73%, 3 cars 87%, 5 cars 88%, 10 cars 92%, 20 cars 95%, 50 cars 97%" width="100%">

Share of the whole squared error, %, in the 1, 2, 3, 5, 10, 20 and 50 worst predictions. Public dataset, [results/public/worst_cars.csv](results/public/worst_cars.csv). The steps on the axis are not to scale.

The worst one is listed for $2,954,083 and the model says $20,247. RMSE mostly measures a handful of such cars. For half of the cars the prediction is within 13.6% of the price.

## Results

**Original run**, competition and public data together, 10 folds x 3 bags:

| Model | RMSE, $ | MAE, $ | Weight in the blend | Cell |
|---|---|---|---|---|
| LGBM5 | 73,441.26 | 16,897.67 | 0.6785 | In [17] |
| LGBM1 | 73,561.18 | not printed | 0.1876 | In [12] |
| CatBoost | 73,358.82 | not printed | 0.1575 | In [18] |
| **Ridge blend** | **73,225.27** | **16,937.70** | | In [31] |

The blend is 0.2% better than CatBoost alone, and its MAE is slightly worse than that of LGBM5. The three models make almost the same predictions, with correlations from 0.9913 to 0.9963 (chart under In [25]), so there is little to gain from mixing them.

**Run you can repeat**, public dataset only, 5 folds x 1 bag, [results/public/metrics.csv](results/public/metrics.csv):

| Model | RMSE, $ | MAE, $ | Median error | RMSE on unseen cars, $ | MAE on unseen cars, $ |
|---|---|---|---|---|---|
| LGBM5 | 64,717.61 | 10,098.97 | 14.2% | 64,648.20 | 9,953.37 |
| LGBM1 | 64,509.55 | 9,945.52 | 13.7% | 64,508.34 | 9,789.52 |
| CatBoost | 65,415.99 | 11,321.87 | 16.4% | 65,403.73 | 11,210.27 |
| **Ridge blend** | **64,124.44** | **9,868.00** | **13.6%** | **64,153.23** | **9,763.29** |
| Median price for every car | 79,859.30 | 27,040.10 | 48.3% | | |

The first three columns are scored as in the notebook. For the last two a fifth of the cars was hidden from the whole pipeline, five times, with `--nested 5`. The first stage has an AUC of 0.9854, and 0.9839 on unseen cars.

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

It downloads the [Used Car Price Prediction Dataset](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset) by Taeef Najib (4,009 cars, CC BY 4.0), trains 20 models and writes the tables to `out/`. That took 10 minutes on a busy 12-thread laptop CPU ([output](results/public/run.txt)). Adding `--nested 5`, which fills the last two columns above, repeats the work five more times. If the download fails, save `used_cars.csv` from that page and add `--data used_cars.csv`. All options: `python train.py --help`.

Tests use made-up cars and take a few seconds. They also run the feature cells of the notebook and check that `train.py` builds the same features:

```bash
python -m unittest -v
```

**The full competition data** needs a free Kaggle account and [accepted rules](https://www.kaggle.com/competitions/playground-series-s4e9/rules). The rules do not allow passing the files on, so they are not here.

```bash
pip install kaggle
kaggle competitions download -c playground-series-s4e9
python -m zipfile -e playground-series-s4e9.zip playground-series-s4e9
python train.py --competition playground-series-s4e9 --device gpu      # writes out/submission.csv
```

This command has been checked only on made-up files of the same format, not on the real ones. `--device gpu` needs an NVIDIA card. On the small dataset it was slower than the CPU.

## How the script differs from the notebook

The notebook is kept as a record of the original run. "Run All" stops at In [10], a cell with the stray word `fffj`, and the paths work only on Kaggle. `train.py` has the same features and model parameters, and repairs four things, so its numbers on the full data will not be exactly the same:

- The age of a car was counted from 2024 for training and from 2025 for the test file.
- Categories for LGBM5 were numbered separately in the test file, so one number could mean two brands.
- Rare categories were meant to become 0, but the codes had already moved by one, so their neighbours became 0.
- Gaps in the test file were filled with overall averages, not with averages of the brand as in training.

## What it does not do yet

- **The cross-validation is not fully clean.** Ridge is trained and scored on the same predictions. Early stopping looks at the fold that is then scored. The probability for a training car comes from a classifier that has seen prices from the scored fold. On the public dataset this changed little: the blend has an RMSE of 64,124 this way and 64,153 on unseen cars. On the competition data it was not measured.
- **It is not known how much the first stage helps.** There is no saved run without it.
- **The search for parameters cannot be repeated from here.** The Optuna code is in In [16], commented out, without its results. It scored the regressors on one fold.
- **It misses rare expensive cars** and gives one number, without a range.
- Trained models are not published.

## License

[MIT](LICENSE) for the code. The data belongs to its authors.
