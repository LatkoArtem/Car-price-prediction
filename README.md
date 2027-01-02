<p>
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/header.webp">
  <img src="assets/header-motion.webp" alt="Used Car Prices: a car drawn in rows of light with the project's own code" width="100%">
</picture>
</p>

Pick a used car and get its price, a range around it and the reasons. The model learned from 4,009 listings with prices in US dollars, and it runs in your browser, without a server.

**[Open the live demo](https://latkoartem.github.io/Car-price-prediction/)**, in English or Ukrainian.

<img src="assets/screens/price.webp" alt="On the left a form with a 2019 Ford F-150, 45,000 miles. On the right its price in large type, $39,900, a bar with the range from $33,400 to $47,800 and a list of what moved the price" width="100%">

| **12.1%** | **80.1%** | **54 kB** |
|---|---|---|
| median error on 4,009 cars, each priced by a model that had not seen it. If every car gets the median price, it is 48.3% | of asking prices are inside the range, on 800 cars set aside before this model was trained | to download the model, 164 kB unpacked. The listings beside it take 68 kB more |

> [!NOTE]
> This is a study project, not an appraisal. The data is from September 2023 and holds asking prices, not sale prices. [Its author mixed real listings with synthetic ones](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset) and did not mark which are which, so the error on real listings alone is unknown.

<img src="assets/divider.webp" alt="" width="100%">

## What you can do with it

- Change the make, model, year, mileage, engine, gearbox or accidents, and the price follows at once. The form offers only what the data has: a model never gets an engine it was not listed with.
- See what moved the price: how many dollars the mileage, the year or an accident added or took away. The count starts at $29,600, the model's average answer before it knows the car. The model averages logarithms, so this is less than the average price, $44,600.
- Follow the price along the mileage for three model years, among the listings of the same model.
- Press "Test it on a listing it never saw". It picks one of the 800 cars set aside before training and shows the estimate beside what the seller asked.
- Send a link. The address of the page keeps the car, or the listing of the test.

When a model has fewer than five listings within three years of the chosen one, the page says so. When every one of them asks more than the range, or every one asks less, the price turns grey and the page tells what they ask.

<img src="assets/screens/chart.webp" alt="A chart of the price of a Jeep Wrangler against its mileage: a blue line for the chosen year with a shaded range, two dashed lines for an older and a newer year, and grey dots for the listings" width="100%">

## The small model against the large one

The large model is the pipeline of the original project: a classifier and three regressors, then a blend. One LightGBM model from it alone took 33 MB as a file, too much for a page. The demo uses 700 small trees instead. Both were scored on the same cars in the same five parts, always on cars they had not seen:

| Model | Median error | Mean error | RMSE |
|---|---|---|---|
| **Small, in the browser** | **12.1%** | **$8,772** | **$63,490** |
| Large, `train.py` | 13.3% | $9,763 | $64,153 |
| Median price for every car | 48.3% | $27,040 | $79,859 |

The line of the large model is a run with `--nested 5`, which hides the scored cars from every stage. The plain run below also prints a score, on predictions that helped to choose the blend: 13.6%, $9,868 and $64,124 ([both runs](results/README.md#results)).

Two things to keep in mind. The settings of the small one were chosen on 3,209 of these cars, which helps it a little; the 800 cars below are free of that. And being small is not what makes it closer, most likely it is the names. The large one takes the first word of a model name, so every Tesla is a "Model" and every Land Rover is a "Rover". When the small one gets only the first word too, its error in cross-validation goes from 12.2% to 13.0% ([what was tried](results/README.md#how-the-small-model-was-chosen)). The large one with full names has not been tried.

**How often the range is right.** The aim was 80%. These are the 800 cars that took no part in training or in any choice:

| Asking price | Cars | Median error | Inside the range | Width of the range |
|---|---|---|---|---|
| Under $20,000 | 246 | 16.5% | 81.7% | 69% of the price |
| $20,000 to $40,000 | 265 | 10.2% | 80.8% | 41% |
| Over $40,000 | 289 | 10.4% | 78.2% | 39% |
| **All** | **800** | **11.8%** | **80.1%** | **44%** |

The numbers are in [results/demo](results/demo), and `python demo_model.py` makes them again.

## How it works

```mermaid
flowchart LR
  A["Listing"]:::warm --> B["13 features"]:::soft --> C["600 trees: price"]:::soft --> E["Price and range"]:::cool
  B --> D["100 trees: usual error"]:::soft --> E ~~~ F[" "]:::gap ~~~ G[" "]:::gap
  classDef warm fill:#0C0F18,stroke:#FF4A1C,color:#F4F6FF
  classDef soft fill:#0C0F18,stroke:#FFB35C,color:#F4F6FF
  classDef cool fill:#0C0F18,stroke:#2F6BFF,color:#F4F6FF
  classDef gap fill:none,stroke:none
```

- **Price.** LightGBM learns the logarithm of the price. More miles or an accident can never raise it, and a newer year can never lower it.
- **Range.** A second set of trees learns how large the error usually is for such a car. Cross-validated errors then tell how many of these to add on each side so that 80% of the cars fit (conformal prediction). Three separate models for the 10%, 50% and 90% quantiles were tried too: they needed a wider range for the same 80%.
- **Reasons.** TreeSHAP splits the logarithm of the price between the features, and the split is turned into dollars that add up to the price.
- **The same numbers everywhere.** [demo/model.js](demo/model.js) is about 140 lines without libraries. A test runs it on the 800 cars and compares every price, range and reason with LightGBM. Another one goes through all 4,009 listings and checks what the page is about to say about each: how many listings of the same model there are within three years, from which years, and whether they ask more or less than the range.

## The original run

The project began as an entry to the Kaggle competition [Regression of Used Car Prices](https://www.kaggle.com/competitions/playground-series-s4e9). The notebook [car-pred.ipynb](car-pred.ipynb) has an RMSE of **$73,225.27** in cross-validation on 192,428 rows. About 98% of those rows [were generated by Kaggle](https://www.kaggle.com/competitions/playground-series-s4e9/data) from the same 4,009 cars, so this number cannot be compared with the ones above.

RMSE counts large misses most. On the public cars 87% of the squared error comes from three cars, and the worst one is most likely a wrong price in the data. The tables, this story and the differences between the notebook and `train.py` are in [results/README.md](results/README.md).

## Run it

The page needs no build, only a local server:

```bash
git clone https://github.com/LatkoArtem/Car-price-prediction
cd Car-price-prediction
python -m http.server 4190 --directory demo      # http://localhost:4190
```

To train the models, use Python 3.12. The data downloads without a Kaggle account:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: source .venv/Scripts/activate
pip install -r requirements.txt
python demo_model.py                 # the small model: writes demo/model.json and results/demo/, about a minute
python train.py --folds 5 --bags 1   # the large one: writes tables to out/, about 13 minutes, with --nested 5 about an hour
```

`python demo_model.py --compare` also scores the small model on all 4,009 cars again. It does not run the large one: its line comes from the saved [results/public/metrics.csv](results/public/metrics.csv). If the download fails, save `used_cars.csv` from [the dataset page](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset) and add `--data used_cars.csv`.

The tests use made-up cars and the files of the demo. They need Node for the JavaScript part. If Chrome is installed, they also open the page in both languages:

```bash
python -m unittest -v
```

## What it does not do yet

- **It misses rare expensive cars.** A Bugatti Veyron listed for $1,950,995 gets an estimate under $100,000. The page warns about it, but only because the listing is there to compare with.
- **It does not know the trim or the condition.** An F-150 XL and an F-150 Limited with the same engine get the same price.
- **Half of the cars have few neighbours.** 382 of the 800 test cars have fewer than five listings of the same model within three years in the training data. Their median error is 14.9%, against 9.9% for the rest.
- **Prices are from 2023** and are not updated.

## License

[MIT](LICENSE) for the code. The listings are from the [Used Car Price Prediction Dataset](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset) by Taeef Najib, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); `demo/cars.json` holds a shortened copy. The Inter Tight font is under the [SIL Open Font License](demo/fonts/LICENSE).
