# GBP/USD Next-Day Exchange Rate Forecasting

Four neural networks (feedforward, LSTM, GRU and a dense regression network) trained to predict the next
day's GBP/USD opening price from the previous 30 days, and tested against the simplest possible
benchmark: tomorrow's price equals today's. **None of the four beat that benchmark**, which is the
main finding.

**Tools:** Python (TensorFlow / Keras, scikit-learn, pandas, Matplotlib).
Built for the Classical Machine Learning module of my MSc Data Science at Kingston University (2025).
This repo reruns the coursework's four model designs with two fixes (see below), over 3 random seeds each.

![Next-day forecasts against actual, test period](images/test-forecasts.png)

## The question

Can a sequence model forecast tomorrow's GBP/USD rate better than assuming no change? A treasury or FX
operations team would only use a model that beats that benchmark.

## Data

1,200 daily GBP/USD opening prices, 3 August 2020 to 12 January 2025 (supplied with the coursework,
in `data/`). There is no Sunday price, and a 210-day gap with no data from August 2023 to March 2024.

![Price history and split](images/price-and-split.png)

## Method

| Step | What happens |
|---|---|
| Split | In time order: 840 days to train (to 20 Apr 2023), 180 to validate, 180 to test (from 16 Jun 2024). No shuffling, so the models never see the future |
| Scaling | Min-max scaling fitted on the **training data only** |
| Windows | Each input is the last 30 opening prices; the target is the next one. 150 test forecasts |
| Models | Feedforward (64-32), 2-layer LSTM (50 units), 2-layer GRU (50 units), dense regression (128-64 with dropout); Adam, learning rate 0.001, 20 epochs, batch 16 |
| Repeats | Each model trained with 3 seeds; scores are the average |
| Benchmark | Naive forecast: tomorrow = today |

## Results (test set, average of 3 seeds)

| Model | MAE | MAE (pips) | RMSE | R² |
|---|---|---|---|---|
| **Naive (tomorrow = today)** | **0.0040** | **39.7** | **0.0054** | **0.960** |
| GRU | 0.0046 | 45.6 | 0.0060 | 0.951 |
| Feedforward NN | 0.0064 | 64.1 | 0.0081 | 0.910 |
| LSTM | 0.0072 | 71.6 | 0.0091 | 0.887 |
| Dense regression | 0.0284 | 284.4 | 0.0299 | -0.230 |

![Error by model](images/error-by-model.png)

- **The naive forecast was best**, with an average error of 39.7 pips. The GRU came closest at 45.6 pips,
  15% worse.
- The LSTM and GRU forecasts trail the actual price by about a day (see the chart above): they mostly
  learn to repeat the last price, smoothed, which is why they cannot beat repeating it exactly.
- High R² here is not evidence of skill: any forecast close to yesterday's price scores well on a price
  series, so models should be judged against the naive benchmark, not R² alone.
- Results were stable across seeds (MAE standard deviation under 2 pips for the LSTM and GRU).

**So what.** Price history alone does not give a next-day edge on GBP/USD. A useful model would need
other inputs (interest rate differentials, economic releases) or a different target, such as the
direction of the move or volatility.

## Fixes made to the coursework code

1. **Data leakage.** The original fitted the scaler on the full dataset, test period included. It is now
   fitted on training data only.
2. **Dense regression output.** The original applied dense layers to each of the 30 time steps, giving 30
   outputs per window instead of one forecast. It now flattens the window first.

The naive benchmark and the 3-seed averaging were also added.

## How to run

```
pip install tensorflow scikit-learn pandas matplotlib
python src/forecast.py
```

Writes `results.csv` and the charts in `images/`. Training takes a few minutes on a CPU.

## Limitations

- The validation window spans the 210-day data gap, so some validation windows join prices months apart.
- Only one feature (the opening price) and one horizon (next day) were tested.

## Credits

Original coursework completed as a team of 4 MSc students at Kingston University.
