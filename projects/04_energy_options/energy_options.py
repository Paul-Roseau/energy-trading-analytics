import os
import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


# ============================================================================
# PARAMÈTRES
# ============================================================================
# Options européennes sur un future Brent, évaluées avec Black-76 : c'est le
# Black-Scholes des scripts d'origine avec q = r, le future ne coûtant rien à porter.
# Example case : future à 70 USD/bbl, échéance 3 mois, volatilité 30 %.

DOSSIER = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(DOSSIER, "figures")

FUTURE = 70.0                 # USD/bbl
STRIKES = [60.0, 65.0, 70.0, 75.0, 80.0]
ECHEANCE = 0.25               # années
VOL = 0.30                    # volatilité annuelle
TAUX = 0.04                   # taux sans risque, composé en continu
JOURS_PAR_AN = 365            # thêta par jour calendaire

# Option asiatique (APO) : moyenne arithmétique des fixings quotidiens du future sur 3 mois
NB_FIXINGS = 63               # jours de bourse
NB_TRAJECTOIRES = 100_000
GRAINE = 42

# Option à barrière : cas d'exemple du script d'origine, call down-and-out sur un spot sans dividende
SPOT_B = 100.0
STRIKE_B = 100.0
BARRIERE = 85.0
TAUX_B = 0.05
VOL_B = 0.20
ECHEANCE_B = 1.0
NB_DATES_B = 252              # surveillance quotidienne
BETA_BGK = 0.5826             # -zeta(1/2) / racine(2 pi), Broadie, Glasserman et Kou (1997)

# Couleurs des graphiques
FOND = "#fcfcfb"
ENCRE = "#0b0b0b"
ENCRE_2 = "#52514e"
GRIS = "#898781"
AXE = "#c3c2b7"
GRILLE = "#e1e0d9"
BLEU = "#2a78d6"
ORANGE = "#eb6834"
VERT = "#1baf7a"

plt.rcParams.update({
    "figure.facecolor": FOND, "axes.facecolor": FOND, "savefig.facecolor": FOND,
    "font.size": 10, "text.color": ENCRE,
    "axes.edgecolor": AXE, "axes.linewidth": 0.8, "axes.labelcolor": ENCRE_2,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRILLE, "grid.linewidth": 0.6,
    "xtick.color": AXE, "ytick.color": AXE, "xtick.labelcolor": ENCRE_2,
    "ytick.labelcolor": ENCRE_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": ENCRE_2,
    "savefig.dpi": 160,
})


# ============================================================================
# BLACK-76
# ============================================================================

def verifier_type(option_type):
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type doit valoir 'call' ou 'put', pas {option_type!r}")


def d1_d2(F, K, T, sigma):
    s = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * s ** 2) / s
    return d1, d1 - s


def black76(F, K, T, r, sigma, option_type="call"):
    """Prix d'une option européenne sur future (Black, 1976)"""
    verifier_type(option_type)
    actu = np.exp(-r * T)
    if T <= 0 or sigma <= 0:                      # échéance atteinte ou vol nulle : valeur intrinsèque
        return actu * max(F - K if option_type == "call" else K - F, 0.0)
    d1, d2 = d1_d2(F, K, T, sigma)
    if option_type == "call":
        return actu * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return actu * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def grecques(F, K, T, r, sigma, option_type="call"):
    """Grecques en unités desk : delta et gamma par USD/bbl de future, vega par point de vol,
    thêta par jour calendaire, rho par point de taux"""
    prix = black76(F, K, T, r, sigma, option_type)
    actu = np.exp(-r * T)
    signe = 1.0 if option_type == "call" else -1.0
    if T <= 0 or sigma <= 0:
        dans_la_monnaie = signe * (F - K) > 0
        # valeur intrinsèque actualisée : seul l'escompte fait varier le prix avec le temps
        return {"price": prix, "delta": signe * actu * dans_la_monnaie, "gamma": 0.0, "vega": 0.0,
                "theta": r * prix / JOURS_PAR_AN, "rho": -T * prix / 100}
    d1, _ = d1_d2(F, K, T, sigma)
    densite = norm.pdf(d1)
    racine = np.sqrt(T)
    delta = actu * norm.cdf(d1) if option_type == "call" else -actu * norm.cdf(-d1)
    gamma = actu * densite / (F * sigma * racine)
    vega = F * actu * densite * racine
    theta = r * prix - F * actu * densite * sigma / (2 * racine)     # -dV/dT à future fixé, par an
    return {"price": prix, "delta": delta, "gamma": gamma, "vega": vega / 100,
            "theta": theta / JOURS_PAR_AN, "rho": -T * prix / 100}


# ============================================================================
# VOLATILITÉ IMPLICITE
# ============================================================================

def vol_implicite(prix, F, K, T, r, option_type="call", tol=1e-10, details=False):
    """Volatilité implicite : Newton-Raphson, puis bissection si Newton sort de l'intervalle
    [0,0001 %, 500 %] ou ne converge pas. Départ au point d'inflexion du prix en fonction de la vol
    (Manaster-Koehler), ou à l'approximation de Brenner-Subrahmanyam à la monnaie.
    Précision relative sur le prix : une option très en dehors de la monnaie vaut presque zéro."""
    verifier_type(option_type)
    actu = np.exp(-r * T)
    plancher = actu * max(F - K if option_type == "call" else K - F, 0.0)
    plafond = actu * (F if option_type == "call" else K)
    if T <= 0 or not plancher < prix < plafond:
        raise ValueError(f"prix {prix:.6f} hors des bornes d'arbitrage ]{plancher:.6f}, {plafond:.6f}[")
    # une option dans la monnaie est inversée par l'option hors de la monnaie de même strike
    # (parité call-put) : sa valeur temps porte toute l'information sur la volatilité
    if plancher > 0:
        prix = prix - plancher
        option_type = "put" if option_type == "call" else "call"
    bas, haut = 1e-6, 5.0
    if F != K:
        sigma = np.sqrt(2 * abs(np.log(F / K)) / T)
    else:
        sigma = np.sqrt(2 * np.pi / T) * prix / (actu * F)
    sigma = min(max(sigma, 0.01), 3.0)
    for iteration in range(1, 51):
        ecart = black76(F, K, T, r, sigma, option_type) - prix
        if abs(ecart) <= tol * prix:
            return (sigma, "Newton", iteration) if details else sigma
        vega = F * actu * norm.pdf(d1_d2(F, K, T, sigma)[0]) * np.sqrt(T)
        suivant = sigma - ecart / vega if vega > 0 else -1.0
        if not bas < suivant < haut:
            break
        sigma = suivant
    # bissection : le prix croît avec la volatilité
    for iteration in range(1, 201):
        milieu = 0.5 * (bas + haut)
        if black76(F, K, T, r, milieu, option_type) > prix:
            haut = milieu
        else:
            bas = milieu
        if haut - bas < tol:
            break
    sigma = 0.5 * (bas + haut)
    return (sigma, "bisection", iteration) if details else sigma


# ============================================================================
# MONTE CARLO : OPTION ASIATIQUE (APO)
# ============================================================================

def trajectoires(S0, T, sigma, b, nb_pas, nb, rng):
    """Trajectoires lognormales aux dates T/nb_pas, ..., T ; b = coût de portage (0 pour un future, r pour un spot)"""
    dt = T / nb_pas
    z = rng.standard_normal((nb, nb_pas))
    return S0 * np.exp(np.cumsum((b - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z, axis=1))


def call_geometrique(F, K, T, r, sigma, nb_fixings):
    """Call sur la moyenne géométrique de fixings discrets d'un future : formule fermée, la moyenne étant lognormale"""
    t = T * np.arange(1, nb_fixings + 1) / nb_fixings
    moyenne = np.log(F) - 0.5 * sigma ** 2 * t.mean()
    variance = sigma ** 2 * np.minimum.outer(t, t).sum() / nb_fixings ** 2
    s = np.sqrt(variance)
    d1 = (moyenne + variance - np.log(K)) / s
    return np.exp(-r * T) * (np.exp(moyenne + 0.5 * variance) * norm.cdf(d1) - K * norm.cdf(d1 - s))


def apo_monte_carlo(F, K, T, r, sigma, nb_fixings=NB_FIXINGS, nb=NB_TRAJECTOIRES, graine=GRAINE, lot=20_000):
    """Call sur la moyenne arithmétique des fixings d'un future (APO) : Monte Carlo simple, puis avec la
    moyenne géométrique des mêmes trajectoires comme variable de contrôle"""
    rng = np.random.default_rng(graine)
    actu = np.exp(-r * T)
    arithmetique, geometrique = [], []
    for debut in range(0, nb, lot):
        chemins = trajectoires(F, T, sigma, 0.0, nb_fixings, min(lot, nb - debut), rng)
        arithmetique.append(actu * np.maximum(chemins.mean(axis=1) - K, 0.0))
        geometrique.append(actu * np.maximum(np.exp(np.log(chemins).mean(axis=1)) - K, 0.0))
    y, x = np.concatenate(arithmetique), np.concatenate(geometrique)
    exact = call_geometrique(F, K, T, r, sigma, nb_fixings)
    beta = np.cov(y, x)[0, 1] / x.var(ddof=1)
    z = y - beta * (x - exact)                    # même espérance que y, variance bien plus faible
    racine_n = np.sqrt(len(y))
    return {"mc": y.mean(), "se_mc": y.std(ddof=1) / racine_n, "cv": z.mean(), "se_cv": z.std(ddof=1) / racine_n,
            "beta": beta, "geometrique": exact, "tirages": (y, z)}


# ============================================================================
# OPTION À BARRIÈRE
# ============================================================================

def call_down_and_out(S, K, B, T, r, sigma):
    """Call down-and-out sur un spot sans dividende, barrière surveillée en continu et sous le strike
    (Merton, 1973 ; Reiner et Rubinstein, 1991)"""
    if B >= S:
        return 0.0
    if B > K:
        raise ValueError("formule écrite pour une barrière sous le strike")
    s = sigma * np.sqrt(T)
    lam = (r + 0.5 * sigma ** 2) / sigma ** 2
    y = np.log(B ** 2 / (S * K)) / s + lam * s
    down_and_in = (S * (B / S) ** (2 * lam) * norm.cdf(y)
                   - K * np.exp(-r * T) * (B / S) ** (2 * lam - 2) * norm.cdf(y - s))
    return black76(S * np.exp(r * T), K, T, r, sigma, "call") - down_and_in


def call_down_and_out_discret(S, K, B, T, r, sigma, nb_dates):
    """Barrière surveillée à nb_dates dates : formule continue avec la barrière éloignée d'un facteur
    exp(-0,5826 sigma racine(dt)) (Broadie, Glasserman et Kou, 1997)"""
    return call_down_and_out(S, K, B * np.exp(-BETA_BGK * sigma * np.sqrt(T / nb_dates)), T, r, sigma)


def barriere_monte_carlo(S, K, B, T, r, sigma, nb_dates=NB_DATES_B, nb=NB_TRAJECTOIRES, graine=GRAINE, lot=20_000):
    """Call down-and-out surveillé à nb_dates dates, simulé comme dans le script d'origine, avec erreur standard"""
    rng = np.random.default_rng(graine)
    gains = []
    for debut in range(0, nb, lot):
        chemins = trajectoires(S, T, sigma, r, nb_dates, min(lot, nb - debut), rng)
        vivant = chemins.min(axis=1) > B
        gains.append(np.exp(-r * T) * np.where(vivant, np.maximum(chemins[:, -1] - K, 0.0), 0.0))
    g = np.concatenate(gains)
    return g.mean(), g.std(ddof=1) / np.sqrt(len(g))


# ============================================================================
# GRAPHIQUES
# ============================================================================

def graphique_valeur_delta():
    """Valeur et delta d'un call à la monnaie selon le future, pour trois échéances"""
    futures = np.linspace(40, 100, 241)
    echeances = [(1 / 12, "1 month", BLEU), (0.25, "3 months", ORANGE), (1.0, "1 year", VERT)]
    fig, (haut, bas) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, gridspec_kw={"hspace": 0.12})
    for T, nom, couleur in echeances:
        g = [grecques(F, 70.0, T, TAUX, VOL, "call") for F in futures]
        haut.plot(futures, [x["price"] for x in g], color=couleur, lw=1.8, label=nom)
        bas.plot(futures, [x["delta"] for x in g], color=couleur, lw=1.8)
    haut.plot(futures, np.maximum(futures - 70.0, 0.0), color=GRIS, lw=1.0, ls="--", label="Payoff at expiry")
    for ax in (haut, bas):
        ax.axvline(70.0, color=GRIS, lw=0.8, ls=":")
    haut.set_ylabel("Call value (USD/bbl)")
    bas.set_ylabel("Delta")
    bas.set_xlabel("Futures price (USD/bbl)")
    bas.set_ylim(0, 1.02)
    haut.set_title(f"Black-76 call struck at 70 USD/bbl, volatility {VOL:.0%}")
    haut.legend(loc="upper left")
    fig.savefig(os.path.join(FIG_DIR, "call_value_delta.png"), bbox_inches="tight")
    plt.close(fig)


def graphique_convergence(tirages, prix):
    """Prix de l'APO selon le nombre de trajectoires, avec l'intervalle à 95 %"""
    n = np.arange(1, len(tirages[0]) + 1)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for serie, nom, couleur in [(tirages[0], "Plain Monte Carlo", BLEU),
                                (tirages[1], "Geometric control variate", ORANGE)]:
        moyenne = np.cumsum(serie) / n
        variance = (np.cumsum(serie ** 2) - n * moyenne ** 2) / np.maximum(n - 1, 1)
        demi = 1.96 * np.sqrt(np.maximum(variance, 0.0) / n)
        visible = n >= 500
        ax.plot(n[visible], moyenne[visible], color=couleur, lw=1.6, label=nom)
        ax.fill_between(n[visible], (moyenne - demi)[visible], (moyenne + demi)[visible],
                        color=couleur, alpha=0.15, lw=0)
    ax.axhline(prix, color=GRIS, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Number of paths")
    ax.set_ylabel("APO price (USD/bbl)")
    ax.set_title("Average price call on Brent futures: Monte Carlo estimate and 95% interval")
    ax.legend(loc="upper right")
    fig.savefig(os.path.join(FIG_DIR, "apo_convergence.png"), bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# RÉSULTATS
# ============================================================================

def tableau(entetes, lignes):
    """Tableau markdown"""
    texte = "| " + " | ".join(entetes) + " |\n|" + "---|" * len(entetes) + "\n"
    for ligne in lignes:
        texte += "| " + " | ".join(str(c) for c in ligne) + " |\n"
    return texte


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    res = "# Energy options: results\n\n"
    res += f"European options on a Brent futures contract, Black-76. Example case: futures at " \
           f"{FUTURE:.2f} USD/bbl, {ECHEANCE * 12:.0f} months to expiry, volatility {VOL:.0%}, " \
           f"rate {TAUX:.0%}.\n\n"

    # Prix et grecques le long des strikes
    res += "## Prices and greeks (desk units)\n\n"
    lignes = []
    for K in STRIKES:
        c = grecques(FUTURE, K, ECHEANCE, TAUX, VOL, "call")
        p = grecques(FUTURE, K, ECHEANCE, TAUX, VOL, "put")
        lignes.append([f"{K:.0f}", f"{c['price']:.3f}", f"{p['price']:.3f}", f"{c['delta']:.3f}",
                       f"{p['delta']:.3f}", f"{c['gamma']:.4f}", f"{c['vega']:.3f}",
                       f"{c['theta']:.4f}", f"{p['theta']:.4f}"])
    res += tableau(["Strike", "Call", "Put", "Call delta", "Put delta", "Gamma",
                    "Vega (per vol point)", "Call theta (per day)", "Put theta (per day)"], lignes)
    res += "\nPrices in USD/bbl; delta and gamma per USD/bbl move of the futures price. Gamma and vega " \
           "are the same for the call and the put.\n\n"

    # Parité call-put : C - P = e^(-rT) (F - K)
    ecarts = [black76(FUTURE, K, ECHEANCE, TAUX, VOL, "call") - black76(FUTURE, K, ECHEANCE, TAUX, VOL, "put")
              - np.exp(-TAUX * ECHEANCE) * (FUTURE - K) for K in STRIKES]
    res += f"Put-call parity, C - P = e^(-rT) (F - K): largest gap {max(abs(e) for e in ecarts):.1e} " \
           f"USD/bbl.\n\n"

    graphique_valeur_delta()
    res += "![Call value and delta](figures/call_value_delta.png)\n\n"

    # Volatilité implicite : aller-retour prix -> volatilité sur une grille d'options
    res += "## Implied volatility\n\n"
    erreurs, methodes, iterations = [], {"Newton": 0, "bisection": 0}, []
    for K in np.arange(50.0, 95.0, 5.0):
        for T in (1 / 12, 0.25, 0.5, 1.0, 2.0):
            for v in (0.15, 0.30, 0.60):
                for typ in ("call", "put"):
                    prix = black76(FUTURE, K, T, TAUX, v, typ)
                    valeur_temps = prix - np.exp(-TAUX * T) * max(FUTURE - K if typ == "call" else K - FUTURE, 0.0)
                    if valeur_temps < 0.01:          # sans valeur temps, la vol n'est pas identifiable
                        continue
                    sigma, methode, n = vol_implicite(prix, FUTURE, K, T, TAUX, typ, details=True)
                    erreurs.append(abs(sigma - v))
                    methodes[methode] += 1
                    iterations.append(n)
    res += f"Black-76 prices of {len(erreurs)} options (strikes 50 to 90 USD/bbl, maturities 1 month to 2 years, " \
           f"volatilities 15%, 30% and 60%, calls and puts with a time value of at least 0.01 USD/bbl) inverted " \
           f"back to volatility: largest error {max(erreurs) * 100:.1e} vol points. Newton converged in " \
           f"{methodes['Newton']} cases out of {len(erreurs)}, in {np.mean(iterations):.1f} iterations on average " \
           f"({max(iterations)} at most); the bisection fallback was not needed on this grid.\n\n"
    exemple = black76(FUTURE, 75.0, ECHEANCE, TAUX, VOL, "call")
    res += f"Example: a 75 call quoted {exemple:.3f} USD/bbl implies a volatility of " \
           f"{vol_implicite(exemple, FUTURE, 75.0, ECHEANCE, TAUX, 'call'):.2%}.\n"

    # Option asiatique : APO sur le future, moyenne des fixings quotidiens sur 3 mois
    res += "\n## Average price option (APO)\n\n"
    apo = apo_monte_carlo(FUTURE, FUTURE, ECHEANCE, TAUX, VOL)
    europeen = black76(FUTURE, FUTURE, ECHEANCE, TAUX, VOL, "call")
    res += f"Call on the arithmetic average of {NB_FIXINGS} daily futures fixings over {ECHEANCE * 12:.0f} months, " \
           f"strike {FUTURE:.0f} USD/bbl, volatility {VOL:.0%}, {NB_TRAJECTOIRES:,} paths.\n\n"
    lignes = [["Plain Monte Carlo", f"{apo['mc']:.4f}", f"{apo['se_mc']:.4f}",
               f"[{apo['mc'] - 1.96 * apo['se_mc']:.4f}, {apo['mc'] + 1.96 * apo['se_mc']:.4f}]"],
              ["Geometric control variate", f"{apo['cv']:.4f}", f"{apo['se_cv']:.4f}",
               f"[{apo['cv'] - 1.96 * apo['se_cv']:.4f}, {apo['cv'] + 1.96 * apo['se_cv']:.4f}]"],
              ["Geometric average call (closed form)", f"{apo['geometrique']:.4f}", "", ""],
              ["European call (Black-76)", f"{europeen:.4f}", "", ""]]
    res += tableau(["Method", "Price (USD/bbl)", "Standard error", "95% interval"], lignes)
    res += f"\nThe control variate (beta {apo['beta']:.3f}) divides the standard error by " \
           f"{apo['se_mc'] / apo['se_cv']:.0f}, the same precision as {(apo['se_mc'] / apo['se_cv']) ** 2:,.0f} " \
           f"times more paths. Averaging lowers the effective volatility: the APO costs " \
           f"{1 - apo['cv'] / europeen:.0%} less than the European call.\n\n"
    graphique_convergence(apo["tirages"], apo["cv"])
    res += "![APO convergence](figures/apo_convergence.png)\n\n"

    # Option à barrière : call down-and-out du script d'origine
    res += "## Barrier option\n\n"
    mc, se = barriere_monte_carlo(SPOT_B, STRIKE_B, BARRIERE, ECHEANCE_B, TAUX_B, VOL_B)
    continu = call_down_and_out(SPOT_B, STRIKE_B, BARRIERE, ECHEANCE_B, TAUX_B, VOL_B)
    bgk = call_down_and_out_discret(SPOT_B, STRIKE_B, BARRIERE, ECHEANCE_B, TAUX_B, VOL_B, NB_DATES_B)
    sans_barriere = black76(SPOT_B * np.exp(TAUX_B * ECHEANCE_B), STRIKE_B, ECHEANCE_B, TAUX_B, VOL_B, "call")
    decalee = BARRIERE * np.exp(-BETA_BGK * VOL_B * np.sqrt(ECHEANCE_B / NB_DATES_B))
    res += f"Down-and-out call of the original script: spot {SPOT_B:.0f}, strike {STRIKE_B:.0f}, barrier " \
           f"{BARRIERE:.0f}, rate {TAUX_B:.0%}, volatility {VOL_B:.0%}, {ECHEANCE_B:.0f} year, barrier checked " \
           f"at each of the {NB_DATES_B} daily closes.\n\n"
    lignes = [[f"Monte Carlo, daily monitoring ({NB_TRAJECTOIRES:,} paths)", f"{mc:.4f}", f"{se:.4f}"],
              ["Closed form, continuous monitoring", f"{continu:.4f}", ""],
              ["Closed form, Broadie-Glasserman-Kou correction", f"{bgk:.4f}", ""],
              ["European call, no barrier", f"{sans_barriere:.4f}", ""]]
    res += tableau(["Method", "Price", "Standard error"], lignes)
    res += f"\nChecked continuously, the barrier knocks the option out more often than at daily closes, so the " \
           f"continuous formula ({continu:.3f}) understates the daily-monitored price ({mc:.3f} by Monte Carlo). " \
           f"Moving the barrier to {decalee:.2f} instead of {BARRIERE:.0f} gives {bgk:.3f}, within " \
           f"{abs(bgk - mc) / se:.1f} standard error of the Monte Carlo price, with no simulation.\n"

    with open(os.path.join(DOSSIER, "results.md"), "w", encoding="utf-8") as fichier:
        fichier.write(res)
    print("Résultats écrits dans results.md, graphique dans figures/")


if __name__ == "__main__":
    main()
