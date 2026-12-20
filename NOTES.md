# Factor-Tilted ETF Portfolio Construction: detailed notes

## What it is
Builds and compares monthly-rebalanced portfolios of four US factor ETFs (VLUE value, QUAL quality, MTUM momentum, USMV low volatility) against SPY as the market-cap benchmark. Portfolios: equal-weight blend, inverse-volatility blend, equal-risk-contribution (ERC) blend, and a "factor-timed" variant (top 2 of 4 ETFs by trailing 12-month return in excess of SPY). Includes Fama-French 5 + momentum attribution, sub-period checks and a bootstrap test on the Sharpe difference vs SPY.

## Results
| | Ann. return | Vol | Sharpe | Max DD | Tracking err. | Info ratio | Turnover/yr |
|---|---|---|---|---|---|---|---|
| SPY | 14.0% | 14.8% | 0.834 | -23.9% | - | - | 0 |
| Equal-wt blend | 13.3% | 14.3% | 0.813 | -23.8% | 3.8% | -0.18 | 0.16 |
| Inv-vol blend | 13.0% | 13.9% | 0.817 | -23.6% | 3.6% | -0.28 | 0.49 |
| ERC blend | 12.9% | 13.9% | 0.809 | -23.7% | 3.6% | -0.29 | 0.20 |
| Factor-timed top 2 | 15.0% | 15.3% | 0.866 | -22.5% | 6.4% | +0.15 | 3.11 |

- Best/worst calendar years: SPY best 2019 (+31.2%), worst 2022 (-18.2%). Equal-wt blend best 2019 (+29.2%), worst 2022 (-15.5%). Timed best 2026 YTD (+34.0%, partial), worst 2022 (-14.0%). (Full table in `results_calendar_years.csv`.)
- Sub-periods (annualized return, EW blend / SPY): 2015-2019 12.0% / 11.6%; 2020 12.8% / 18.3%; 2022 -15.5% / -18.2%. Timed: 12.4%, 20.7%, -14.0%. Sharpe 2015-19: blends ~1.01-1.02 vs SPY 0.90.
- Bootstrap (circular blocks of 6 months, 5,000 draws) Sharpe difference vs SPY, 95% CI: EW -0.02 [-0.17, +0.13]; InvVol -0.02 [-0.16, +0.12]; ERC -0.03 [-0.17, +0.12]; Timed +0.03 [-0.19, +0.23]. Every interval contains zero.
- Attribution, FF5+MOM, Newey-West (6 lags), excess returns: EW alpha -0.4%/yr (t=-0.43), Mkt beta 0.96, HML +0.09 (t=2.1), CMA +0.09, MOM +0.13 (t=5.8), R2 0.95. Timed alpha +0.5%/yr (t=0.35), MOM +0.26 (t=4.8), R2 0.89.
- Intended tilts: MTUM loads MOM 0.45 (t=7.7); VLUE loads HML 0.42 (t=7.2); QUAL loads RMW 0.17 (t=4.2); USMV has market beta 0.72 and RMW 0.27 (t=4.4). So single ETFs did deliver their intended exposures, but the blend's total factor loadings are small (HML 0.09, RMW -0.03, MOM 0.13) because each ETF's tilt is diluted and partly offsets (MTUM and VLUE carry negative RMW).
- Monthly return correlation with SPY: QUAL 0.98, VLUE 0.87, MTUM 0.85, USMV 0.87.

## Tech
Python (pandas, numpy, scipy, statsmodels, matplotlib, yfinance); portfolio construction (inverse-vol, ERC via SLSQP); backtesting without look-ahead; transaction-cost and turnover accounting; Fama-French factor regressions with HAC standard errors; block bootstrap; sub-period analysis.

## Limitations

