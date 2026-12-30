# Optiver Realized Volatility Prediction

A single LightGBM model that predicts short-term stock volatility from order book and trade data,
for the Kaggle competition
[Optiver Realized Volatility Prediction](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction).

**Private score: 0.21881** (RMSPE, lower is better)

This was a **late submission**, made after the competition closed. The score corresponds to roughly the
top 100 of about 4,000 teams on the final private leaderboard. It is not an official placement.

## The task

For 112 stocks, take 10 minutes of order book and trade data and predict the realized volatility of the
**next** 10 minutes. The training set has 428,932 (stock, time window) rows. The metric is the root mean
squared percentage error:

$$\text{RMSPE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(\frac{y_i-\hat{y}_i}{y_i}\right)^2}$$

## How it works

```
book + trade files  ->  one row per (stock, time window)  ->  features  ->  5-fold LightGBM  ->  submission.csv
```

**Realized volatility** is the square root of the sum of squared log returns of a price. The price used is
the **WAP** (weighted average price), which weights the best bid and ask by the size on the other side.

### Features

| Group | What it holds |
|---|---|
| `base` | whole-window statistics of prices, spreads, sizes and trades |
| `win__` | volatility, spread, depth and trading activity over the last 600, 450, 300, 150 and 100 seconds |
| `liq__` | WAP over both book levels, liquidity, trade volume per liquidity |
| `mkt__` | what all stocks were doing in the same time window |
| `stk__` | how unusual this window is for this stock |
| `clu__` | what similar stocks (KMeans clusters) were doing in the same time window |
| `new__` | realized absolute variation, order book dispersion, spread/max/min across stocks |

### Modelling choices

- **Ratio target.** The model predicts `next volatility / current volatility`, then multiplies back.
- **Sample weights** make the squared-error loss equal to squared percentage error.
- **Folds are grouped by time window**, so one window is never in both training and validation.
- **No target in the features.** Cross-stock features are built from the inputs only.
- **Test predictions** are the average of the five fold models.

## Run it on Kaggle

1. Open the [competition page](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction)
   and accept the rules (needed to access the data).
2. Go to **Code > New Notebook**, then **File > Import Notebook** and upload
   `notebooks/lgbm-optiver-liquidity-features.ipynb`.
3. Under **Add Input**, add the competition data if it is not already there.
4. In the settings, set **Accelerator: None** and turn **Internet off**.
5. Click **Save Version > Save & Run All**. Expect it to take around an hour.
6. When it finishes, open the version's **Output** and submit `submission.csv`.

The notebook finds the data folder by itself. The test data visible before submission has only 3 rows;
Kaggle swaps in the full hidden test set when it scores.

## Run it on your own machine (optional)

The competition data is not included here. With the
[Kaggle API](https://github.com/Kaggle/kaggle-api) set up, run these from the repository folder:

```bash
pip install -r requirements.txt
kaggle competitions download -c optiver-realized-volatility-prediction
unzip optiver-realized-volatility-prediction.zip -d input/optiver-realized-volatility-prediction
jupyter lab notebooks/
```

The full dataset is several gigabytes, and training takes a while on a laptop.

## Experiments

The switches are at the top of the notebook. Change one, rerun, and compare the out-of-fold RMSPE.

| Question | Change |
|---|---|
| What do the liquidity features add? | remove `"liq"` from `USE_GROUPS` |
| What do the cross-stock features add? | remove `"mkt"`, `"stk"`, `"clu"` |
| Does the ratio target help? | `RATIO_TARGET = False` |
| Is the model too simple or too complex? | `num_leaves` 63 or 255 |

## Limitations

### What didn't work

- Many domain-specific features, such as a beta coefficient
- TabNet: results were not bad, but training took too long
- Training a neural network on the residual (target minus the current window's realized volatility)
- Dimensionality reduction features

### Ideas I didn't have time to try

- A 300-second model: split the training windows into two halves, predict the second half's realized
  volatility from the first, then use this as a meta-feature or as data augmentation
- Ensembling with LSTMs and RNNs that work without hand-made features
- An auto-encoder

## Repository layout

```
.
├── notebooks/
│   └── lgbm-optiver-liquidity-features.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Credits

- The WAP extension, liquidity and volume-per-liquidity ideas come from
  [Jacoby Jaeger's write-up](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/jacoby-jaeger-15th-place-interesting-features-no-p).
  The implementation here is separate.
- The ratio target also follows his approach.
- Realized absolute variation, order book dispersion and the extra market summaries were inspired by
  another public Kaggle notebook.
