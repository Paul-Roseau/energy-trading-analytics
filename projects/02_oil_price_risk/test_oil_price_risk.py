"""Tests des modèles de risque du Brent : calibration GBM et OU, VaR, backtests et données"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2, norm

import oil_price_risk as opr


def rendements_student(graine=1, nb=600):
    """Rendements à queues épaisses (Student à 4 degrés de liberté), échelle de 1 %"""
    rng = np.random.default_rng(graine)
    return pd.Series(rng.standard_t(4, nb) * 0.01, index=pd.bdate_range("2022-01-03", periods=nb))


# ============================================================================
# CALIBRATION GBM ET ORNSTEIN-UHLENBECK
# ============================================================================

def test_gbm_calibration_is_exact_without_noise():
    # croissance de 0,04 % par jour, aucune volatilité
    prix = 70 * np.exp(0.0004 * np.arange(500))
    mu, sigma = opr.calibrer_gbm(prix)
    assert mu == pytest.approx(0.0004 * 252)
    assert sigma == pytest.approx(0.0, abs=1e-12)


def test_gbm_calibration_recovers_simulated_parameters():
    # 100 000 jours simulés, soit environ 400 ans : l'erreur type du drift reste de 0,35 / racine(400)
    prix = opr.simuler_gbm(0.08, 0.35, 70.0, 100_000, 1, graine=3)[:, 0]
    mu, sigma = opr.calibrer_gbm(prix)
    erreur_type = 0.35 / np.sqrt(100_000 / 252)
    assert sigma == pytest.approx(0.35, rel=0.01)
    assert abs(mu - 0.08) < 3 * erreur_type


def test_ou_calibration_recovers_simulated_parameters():
    x = opr.simuler_ou(2.0, 75.0, 12.0, 75.0, 50_000, 1, graine=5)[:, 0]
    kappa, theta, sigma = opr.calibrer_ou(x)
    assert kappa == pytest.approx(2.0, rel=0.15)
    assert theta == pytest.approx(75.0, abs=1.5)
    assert sigma == pytest.approx(12.0, rel=0.02)


# ============================================================================
# VALUE AT RISK
# ============================================================================

def test_ewma_volatility_starts_from_sample_variance_and_converges():
    r = rendements_student()
    vol = opr.vol_ewma(r, 0.94)
    assert vol.iloc[:30].isna().all()
    assert vol.iloc[30] == pytest.approx(r.iloc[:30].std(ddof=1))
    # rendements constants de 1 % : la volatilité converge vers 1 %
    constante = opr.vol_ewma(pd.Series(np.full(600, 0.01)), 0.94)
    assert constante.iloc[-1] == pytest.approx(0.01)


def test_historical_var_is_the_quantile_of_the_previous_window():
    r = rendements_student()
    var_long, var_short = opr.var_historique(r, 0.99, fenetre=250)
    assert var_long.iloc[:250].isna().all()
    passe = r.iloc[50:300]                         # les 250 rendements avant le jour 300
    assert var_long.iloc[300] == pytest.approx(-np.quantile(passe, 0.01))
    assert var_short.iloc[300] == pytest.approx(np.quantile(passe, 0.99))


def test_historical_var_ignores_the_return_of_the_day():
    r = rendements_student()
    krach = r.copy()
    krach.iloc[300] = -1.0
    reference, _ = opr.var_historique(r, 0.99)
    apres_krach, _ = opr.var_historique(krach, 0.99)
    assert apres_krach.iloc[300] == reference.iloc[300]
    assert apres_krach.iloc[301] > reference.iloc[301]


# ============================================================================
# BACKTESTS
# ============================================================================

def test_kupiec_accepts_the_expected_number_of_exceedances():
    assert opr.test_kupiec(1000, 10, 0.01) == pytest.approx(1.0)


def test_kupiec_rejects_too_many_exceedances():
    assert opr.test_kupiec(1000, 25, 0.01) < 0.05


def test_kupiec_with_no_exceedance_over_a_year():
    # aucun dépassement en 250 jours à 99 % : LR = -2 x 250 x ln(0,99), soit 5,03
    assert opr.test_kupiec(250, 0, 0.01) == pytest.approx(chi2.sf(-2 * 250 * np.log(0.99), 1))


def test_christoffersen_separates_clustered_from_isolated_exceedances():
    # 10 dépassements sur 1 000 jours dans les deux cas, donc le même test de Kupiec
    isoles = np.zeros(1000, dtype=int)
    isoles[np.arange(50, 1000, 100)] = 1
    par_paires = np.zeros(1000, dtype=int)
    for debut in np.arange(50, 1000, 200):
        par_paires[debut:debut + 2] = 1
    assert isoles.sum() == par_paires.sum() == 10
    assert opr.test_christoffersen(isoles) > 0.05
    assert opr.test_christoffersen(par_paires) < 0.001


def test_correct_var_passes_both_backtests():
    # rendements normaux de 2 % par jour et VaR à 99 % exacte
    r = pd.Series(np.random.default_rng(8).normal(0.0, 0.02, 5000))
    var = pd.Series(norm.ppf(0.99) * 0.02, index=r.index)
    res = opr.backtest_var(r, var, var, 0.99)
    for cote in ("long", "short"):
        assert res[f"taux_{cote}"] == pytest.approx(0.01, abs=0.003)
        assert res[f"kupiec_{cote}"] > 0.05
        assert res[f"indep_{cote}"] > 0.05


# ============================================================================
# DONNÉES
# ============================================================================

def test_brent_prices_cover_the_study_period():
    brent = opr.charger_brent()
    assert brent.index[0] == pd.Timestamp("2021-01-04")
    assert brent.index[-1] == pd.Timestamp("2025-12-31")
    assert len(brent) == 1_263
    assert brent.index.is_monotonic_increasing and brent.index.is_unique
    assert brent.notna().all()
