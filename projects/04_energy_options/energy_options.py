import os
import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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
    res += "![Call value and delta](figures/call_value_delta.png)\n"

    with open(os.path.join(DOSSIER, "results.md"), "w", encoding="utf-8") as fichier:
        fichier.write(res)
    print("Résultats écrits dans results.md, graphique dans figures/")


if __name__ == "__main__":
    main()
