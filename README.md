# Customer Segmentation & Energy Forecasting

Two machine learning projects: **unsupervised clustering** to segment customers, and **time-series forecasting** of monthly energy consumption.

| | Notebook | Techniques |
|---|---|---|
| A | [Customer segmentation](A_customer_segmentation.ipynb) | K-Means, hierarchical clustering, Gaussian Mixture, silhouette analysis |
| B | [Energy forecasting](B_energy_forecasting.ipynb) | Holt-Winters exponential smoothing, SARIMA, grid search, residual diagnostics |

## Part A: Customer segmentation

![Customer segments](images/customer_segments.png)

200 customers were clustered on age, income, spending score and an engineered **spend-to-income ratio**.

- **Feature sets compared by silhouette score.** Income and spending alone separate best, but adding age splits the large middle group into young and older customers, who need different marketing.
- **k = 6, chosen by silhouette score.** K-Means, hierarchical (Ward) and Gaussian Mixture models were compared. K-Means scored best, and hierarchical clustering largely agreed with it (adjusted Rand index 0.83), so the segments are stable rather than a quirk of one algorithm.
- **Priority segment: Affluent savers** (17% of customers). Their income matches the Premium spenders', but they spend about a fifth as much, which makes them the biggest untapped revenue in the data.

## Part B: Energy forecasting

Monthly gas, electricity and water consumption from 1990 to 2023, with each model tested on the last 60 months.

**Data issues found and fixed:**
- **Dates are day/month/year.** Parsed with the default format, 363 of the 397 months turn into interpolated filler. The format is now set explicitly.
- **From May 2017, the water series is an exact copy of its 1990 values,** so water is modelled only up to April 2017.
- **A few physically implausible spikes are interpolated,** e.g. gas at double its normal level, or water at a tenth of it.

**Method:**
- Chronological train / validation / test split, never shuffled.
- Grid searches over 11 Holt-Winters and 72 SARIMA configurations per series, tuned on the validation set.
- A seasonal naive baseline to beat.
- Ljung-Box residual checks, and a 60-month forecast into the future.

**Results on the 60-month test set:**

| Series | Best model | Test MAPE | Seasonal naive |
|---|---|---|---|
| Electricity | Holt-Winters (multiplicative seasonality) | **2.9%** | 3.5% |
| Gas | SARIMA(2,0,0)(0,0,1)₁₂ | 18.5% | 18.4% |
| Water | Simple exponential smoothing | 45.3% | 43.2% |

![Test forecasts](images/test_forecasts.png)

- **Electricity is very predictable.** It has a strong double yearly peak (January and July–August), which Holt-Winters tracks with under 3% error, 18% better than the baseline.
- **Gas and water have no dependable seasonality,** and their level shifts every few years, so no model beats "same as last year". The notebook explains why, rather than overfitting to make the numbers look better.
- **Letting the ADF test choose the differencing mattered.** Always differencing twice made SARIMA extrapolate a false drift, with a test error of 69% on water.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook
```

The SARIMA grid search in Part B takes a few minutes.

## Data

- `customers.csv`: 200 mall customers (age, gender, annual income, spending score from 1 to 100)
- `energy_consumption.csv`: monthly gas (tons), electricity (MWh) and water (tons) consumption, Jan 1990 – Jan 2023

## Context

This was an AI & Machine Learning (ST1511) assignment in the Diploma in Applied AI & Analytics at Singapore Polytechnic. The notebooks have been reworked for this repository.

**Tools:** Python · pandas · scikit-learn · statsmodels · Matplotlib · Seaborn
