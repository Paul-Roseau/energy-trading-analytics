# Energy options: results

European options on a Brent futures contract, Black-76. Example case: futures at 70.00 USD/bbl, 3 months to expiry, volatility 30%, rate 4%.

## Prices and greeks (desk units)

| Strike | Call | Put | Call delta | Put delta | Gamma | Vega (per vol point) | Call theta (per day) | Put theta (per day) |
|---|---|---|---|---|---|---|---|---|
| 60 | 10.660 | 0.759 | 0.856 | -0.134 | 0.0205 | 0.075 | -0.0112 | -0.0123 |
| 65 | 6.947 | 1.997 | 0.708 | -0.282 | 0.0320 | 0.118 | -0.0186 | -0.0191 |
| 70 | 4.143 | 4.143 | 0.525 | -0.465 | 0.0375 | 0.138 | -0.0222 | -0.0222 |
| 75 | 2.261 | 7.211 | 0.347 | -0.643 | 0.0349 | 0.128 | -0.0209 | -0.0203 |
| 80 | 1.134 | 11.035 | 0.205 | -0.785 | 0.0270 | 0.099 | -0.0162 | -0.0151 |

Prices in USD/bbl; delta and gamma per USD/bbl move of the futures price. Gamma and vega are the same for the call and the put.

Put-call parity, C - P = e^(-rT) (F - K): largest gap 1.1e-14 USD/bbl.

![Call value and delta](figures/call_value_delta.png)

## Implied volatility

Black-76 prices of 242 options (strikes 50 to 90 USD/bbl, maturities 1 month to 2 years, volatilities 15%, 30% and 60%, calls and puts with a time value of at least 0.01 USD/bbl) inverted back to volatility: largest error 3.3e-09 vol points. Newton converged in 242 cases out of 242, in 5.0 iterations on average (9 at most); the bisection fallback was not needed on this grid.

Example: a 75 call quoted 2.261 USD/bbl implies a volatility of 30.00%.

## Average price option (APO)

Call on the arithmetic average of 63 daily futures fixings over 3 months, strike 70 USD/bbl, volatility 30%, 100,000 paths.

| Method | Price (USD/bbl) | Standard error | 95% interval |
|---|---|---|---|
| Plain Monte Carlo | 2.4344 | 0.0120 | [2.4109, 2.4578] |
| Geometric control variate | 2.4218 | 0.0002 | [2.4213, 2.4223] |
| Geometric average call (closed form) | 2.3555 |  |  |
| European call (Black-76) | 4.1433 |  |  |

The control variate (beta 1.024) divides the standard error by 51, the same precision as 2,628 times more paths. Averaging lowers the effective volatility: the APO costs 42% less than the European call.

![APO convergence](figures/apo_convergence.png)

## Barrier option

Down-and-out call of the original script: spot 100, strike 100, barrier 85, rate 5%, volatility 20%, 1 year, barrier checked at each of the 252 daily closes.

| Method | Price | Standard error |
|---|---|---|
| Monte Carlo, daily monitoring (100,000 paths) | 10.0743 | 0.0471 |
| Closed form, continuous monitoring | 9.9493 |  |
| Closed form, Broadie-Glasserman-Kou correction | 10.0322 |  |
| European call, no barrier | 10.4506 |  |

Checked continuously, the barrier knocks the option out more often than at daily closes, so the continuous formula (9.949) understates the daily-monitored price (10.074 by Monte Carlo). Moving the barrier to 84.38 instead of 85 gives 10.032, within 0.9 standard error of the Monte Carlo price, with no simulation.
