"""Tests du calculateur de stockage : cas d'exemple, coût de portage, taux neutre et contraintes de cuve"""
import pytest

import storage_calculator as sc


@pytest.fixture
def cas():
    return sc.charger_cas(sc.CAS_PAR_DEFAUT)


def test_example_case_matches_published_results(cas):
    cargaison, cuve, marche = cas
    nets = [sc.evaluer(cargaison, cuve, marche, mois)["net_pnl"] for mois in (0, 1, 2)]
    assert nets == pytest.approx([-75_000, -191_309, -421_617], abs=0.5)


def test_selling_now_carries_no_storage_cost(cas):
    cargaison, cuve, marche = cas
    r = sc.evaluer(cargaison, cuve, marche, 0)
    assert r["storage_cost"] == r["financing_cost"] == r["insurance_cost"] == r["roll_cost"] == 0.0
    # vente à M1 - 1,25 = 698,75 contre un achat à 698 ; couverture M1 rachetée à 700 contre 698
    assert r["physical_pnl"] == pytest.approx(0.75 * cargaison["mass_mt"])
    assert r["hedge_pnl"] == pytest.approx(-2.0 * cargaison["mass_mt"])


@pytest.mark.parametrize("mois", [1, 2])
def test_neutral_financing_rate_makes_storing_worth_selling(cas, mois):
    cargaison, cuve, marche = cas
    taux = sc.taux_financement_neutre(cargaison, cuve, marche, mois)
    stocker = sc.evaluer(cargaison, cuve, dict(marche, financing_rate=taux), mois)["net_pnl"]
    vendre = sc.evaluer(cargaison, cuve, marche, 0)["net_pnl"]
    assert stocker == pytest.approx(vendre)


def test_carry_cost_adds_one_month_of_costs_per_month(cas):
    cargaison, cuve, marche = cas
    portage = [sc.cout_portage(cargaison, cuve, marche, mois) for mois in (0, 1, 2)]
    un_mois = portage[2] - portage[1]
    assert portage[0] == 0.0
    # le roll de la couverture n'est payé qu'une fois
    assert portage[1] == pytest.approx(un_mois + marche["hedge_cost_per_mt"])


def test_extension_spread_is_one_month_of_carry_plus_the_premium(cas):
    cargaison, cuve, marche = cas
    un_mois = sc.cout_portage(cargaison, cuve, marche, 2) - sc.cout_portage(cargaison, cuve, marche, 1)
    prime = sc.volume_m3(cargaison) * cuve["extension_premium_per_m3"] / cargaison["mass_mt"]
    assert sc.spread_option_extension(cargaison, cuve, marche) == pytest.approx(un_mois + prime)


def test_storage_is_billed_on_the_whole_tank_when_required(cas):
    cargaison, cuve, marche = cas
    volume = cargaison["mass_mt"] / cargaison["density_kg_per_l"]          # m3 à 15°C
    assert sc.evaluer(cargaison, cuve, marche, 1)["storage_cost"] == pytest.approx(
        volume * cuve["rate_per_m3_month"])
    cuve_entiere = dict(cuve, charge_full_capacity=True)
    assert sc.evaluer(cargaison, cuve_entiere, marche, 1)["storage_cost"] == pytest.approx(
        cuve["capacity_m3"] * cuve["rate_per_m3_month"])


def test_cargo_larger_than_the_tank_cannot_be_stored(cas):
    cargaison, cuve, marche = cas
    petite_cuve = dict(cuve, capacity_m3=50_000)
    with pytest.raises(ValueError, match="ne rentre pas"):
        sc.evaluer(cargaison, petite_cuve, marche, 1)
    # vendre tout de suite reste possible
    assert sc.evaluer(cargaison, petite_cuve, marche, 0)["net_pnl"] == pytest.approx(-75_000)
