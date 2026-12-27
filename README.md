# Can machine learning forecast bad days on the ASX?

**Question:** How much could a A$100,000 portfolio of eight ASX companies lose on a really bad day, and does machine learning forecast it better than standard methods?

**Short answer:** Over the whole period, the portfolio lost more than A$2,731 on about 1 day in 100. A standard statistical model, GARCH, forecast this better than my machine learning model.

## Results

Tested on 5,056 trading days from 2007 to 2026. About 51 misses were expected. A miss is a day when the loss went past the model's limit.

| Model | Misses | Worst year | Penalty score (lower is better) |
| --- | --- | --- | --- |
| **GARCH** | **73** | **7** | **32.6** |
| Machine learning | 96 | 20 | 34.7 |
| Machine learning without the VIX | 97 | 19 | 37.0 |
| Historical simulation | 78 | 14 | 42.7 |

All the models had more misses than expected, so they underestimated the risk.

![Misses each year for the three models](misses_by_year.png)

![VaR limits during the COVID crash](covid_crash.png)

## Data

6,826 trading days from 2000 to 2026, from Yahoo Finance. The portfolio is split equally between CBA, Macquarie, BHP, Rio Tinto, CSL, Wesfarmers, Woolworths and Telstra. I removed 39 fake trading days, probably caused by public holidays.

## Models

- **Historical simulation** uses the worst 1% of the last 500 days.
- **GARCH** adjusts its limit every day to match how volatile the market is.
- **Machine learning** (gradient boosting) learns patterns from six clues, including the VIX, and is retrained every year.

## How I tested them

Each forecast only used data up to the day before, so the models could never see the day they were predicting. This is called walk-forward testing.

## What surprised me

I expected machine learning to beat GARCH because it could learn from years of data. But it had seen few crashes early on, and 34 of its 96 misses came in 2007 and 2008.

## Limits

- I chose companies that are big today, so the results leave out companies that failed (survivorship bias).
- There were few really bad days for machine learning to learn from.

## Run it yourself

Open `market_risk_var.ipynb` in Google Colab and choose **Runtime > Run all**. It takes a few minutes. Prices are downloaded again each time, so the machine learning results can move by a miss or so.

Built with Python, pandas, arch, scikit-learn and matplotlib, as a learning project with guidance from an AI assistant (Claude). This is not financial advice.
