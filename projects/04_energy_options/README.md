# Energy Options Pricing

**Black-76 pricing, desk greeks and implied volatility for Brent futures options, with Monte Carlo pricing of average price and barrier options**

## Overview

Crude oil options are written on **futures contracts**. A futures contract costs nothing to carry, so the pricing model is **Black-76**: the Black-Scholes formula applied to the futures price, discounted at the risk-free rate.

The core idea is to:

> **Price options on futures in desk units, and check every price against a second method: put-call parity, a closed form or a simulation.**

The project provides:

* Black-76 prices and greeks in desk units (delta per USD/bbl, vega per vol point, theta per day)
* An implied volatility solver tested on 242 options
* An average price option (APO) priced by Monte Carlo with a geometric control variate
* A down-and-out barrier call: daily-monitored Monte Carlo against two closed forms

![Call value and delta](figures/call_value_delta.png)

---

## Data

* **No market data**: all inputs are set at the top of [`energy_options.py`](energy_options.py)
* **Example case**: Brent futures at 70.00 USD/bbl, 3 months to expiry, volatility 30%, rate 4% (continuous compounding), strikes 60 to 80 USD/bbl
* **Barrier case**: inputs of the original script (spot 100, strike 100, barrier 85, rate 5%, volatility 20%, 1 year)

---

## Methodology

### 1. Black-76

* `C = e^(−rT) [F N(d1) − K N(d2)]`, with `d1 = [ln(F/K) + σ²T/2] / (σ√T)` and `d2 = d1 − σ√T`
* Same as Black-Scholes with a dividend yield equal to the rate (q = r)
* Greeks per USD/bbl of futures (delta, gamma), per vol point (vega), per calendar day (theta) and per rate point (rho)

### 2. Implied Volatility

* Newton-Raphson, started at the inflection point of the price as a function of volatility (Manaster and Koehler, 1982), or at the Brenner-Subrahmanyam approximation at the money
* Bisection fallback if Newton leaves [0.0001%, 500%] or fails to converge
* In-the-money options inverted through put-call parity: their time value is the price of the out-of-the-money option with the same strike
* Relative tolerance on the price: a deep out-of-the-money option is worth almost nothing

### 3. Average Price Option (APO)

* Call on the arithmetic average of 63 daily futures fixings: no closed form
* Monte Carlo on lognormal futures paths (100,000 paths)
* Control variate: the call on the geometric average of the same paths has a closed form, the geometric average being lognormal

### 4. Down-and-Out Barrier Call

* Monte Carlo with the barrier checked at each of the 252 daily closes, as in the original script
* Closed form for a barrier monitored continuously (Merton, 1973; Reiner and Rubinstein, 1991)
* Broadie-Glasserman-Kou (1997) correction for daily monitoring: the same formula with the barrier moved to `B exp(−0.5826 σ √Δt)`

---

## Key Results

### Prices and Greeks (futures 70 USD/bbl, 3 months, volatility 30%)

| Strike | Call | Put | Call delta | Gamma | Vega (per vol point) | Call theta (per day) |
|---|---|---|---|---|---|---|
| 60 | 10.660 | 0.759 | 0.856 | 0.0205 | 0.075 | -0.0112 |
| 65 | 6.947 | 1.997 | 0.708 | 0.0320 | 0.118 | -0.0186 |
| 70 | 4.143 | 4.143 | 0.525 | 0.0375 | 0.138 | -0.0222 |
| 75 | 2.261 | 7.211 | 0.347 | 0.0349 | 0.128 | -0.0209 |
| 80 | 1.134 | 11.035 | 0.205 | 0.0270 | 0.099 | -0.0162 |

* At the money, the call and the put are worth the same (4.143 USD/bbl): on a futures contract, parity gives `C − P = e^(−rT) (F − K) = 0`
* Put-call parity holds to 1.1e-14 USD/bbl on the five strikes

### Implied Volatility

* 242 options (strikes 50 to 90 USD/bbl, maturities 1 month to 2 years, volatilities 15%, 30% and 60%, calls and puts): largest error **3.3e-09 vol points**
* Newton converged in every case, in 5.0 iterations on average (9 at most)

### Average Price Option (63 daily fixings, strike 70 USD/bbl)

| Method | Price (USD/bbl) | Standard error |
|---|---|---|
| Plain Monte Carlo | 2.4344 | 0.0120 |
| Geometric control variate | 2.4218 | 0.0002 |
| Geometric average call (closed form) | 2.3555 | |
| European call (Black-76) | 4.1433 | |

> The control variate divides the standard error by 51: the same precision as 2,628 times more paths.

* Averaging lowers the effective volatility: the APO costs 42% less than the European call

![APO convergence](figures/apo_convergence.png)

### Down-and-Out Barrier Call (spot 100, strike 100, barrier 85)

| Method | Price |
|---|---|
| Monte Carlo, daily monitoring (100,000 paths) | 10.074 (standard error 0.047) |
| Closed form, continuous monitoring | 9.949 |
| Closed form, Broadie-Glasserman-Kou correction | 10.032 |
| European call, no barrier | 10.451 |

* A barrier monitored continuously knocks the option out more often, so the continuous formula understates the daily-monitored price
* With the barrier moved to 84.38, the closed form gives 10.032, within 0.9 standard error of the Monte Carlo price, with no simulation

---

## Limitations & Considerations

* Flat volatility: no smile or skew across strikes and maturities
* Premiums discounted as if paid upfront. Listed ICE Brent options are American-style with futures-style margining: with no premium paid upfront, the fair value is the undiscounted Black-76 price and early exercise is never optimal
* Lognormal futures prices: no jumps, no negative prices
* APO priced before the averaging period starts (no fixing known yet); barrier formula written for a barrier below the strike, on a spot without dividends

---

## Running the Project

```bash
python projects/04_energy_options/energy_options.py
```

Outputs:

* `figures/`: charts
* [`results.md`](results.md): all tables at full precision

The [`original/`](original) folder keeps the first versions of these pricers, written in June 2026: Black-Scholes on a spot with greeks, implied volatility, and Monte Carlo pricers for European, Asian and barrier calls. `energy_options.py` adapts them to futures: Black-76 is their Black-Scholes with q = r.
