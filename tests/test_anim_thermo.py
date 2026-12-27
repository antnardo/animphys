"""L'animation de thermodynamique : elle se construit, avance, et retrouve l'effusivité."""

import numpy as np
import pytest

from animphys.thermo import MATERIAUX, TemperatureContact, effusivite, temperature_contact


def test_une_animation_avance_sans_erreur():
    anim = TemperatureContact().run(montrer=False)
    for _ in range(3):
        anim.image()
    assert anim.t > 0
    assert len(anim.interface) == 3


def test_un_materiau_inconnu_est_refuse():
    with pytest.raises(ValueError, match="Matériau inconnu"):
        TemperatureContact(materiau2="béton")


def test_l_effusivite_de_la_peau():
    lam, rho, c = MATERIAUX["peau"]
    assert effusivite("peau") == pytest.approx(np.sqrt(lam * rho * c))
    assert 1000 < effusivite("peau") < 1300


@pytest.mark.parametrize("objet", ["bois", "acier", "polystyrène"])
def test_le_contact_prend_la_moyenne_des_temperatures_ponderee_par_les_effusivites(objet):
    """Deux corps semi-infinis : l'interface est à (E1 T1 + E2 T2)/(E1 + E2), aussitôt et
    durablement. Ce n'est vrai qu'avec le raccord des flux λ ∂T/∂x, que l'étirement de ξ
    apporte : sans lui, Diffusion1D raccorderait D ∂T/∂x."""
    anim = TemperatureContact(materiau2=objet).run(montrer=False)
    for _ in range(100):
        anim.image()
    attendue = temperature_contact("peau", 33, objet, 20)
    assert anim.interface[0] == pytest.approx(attendue, abs=0.2)  # à t = 0,05 s
    assert np.allclose(anim.interface[9:], attendue, rtol=0, atol=0.005)  # dès t = 0,5 s


def test_peau_et_bois_au_contact_des_la_premiere_image():
    anim = TemperatureContact().run(montrer=False)
    anim.image()
    assert anim.interface == pytest.approx([temperature_contact("peau", 33, "bois", 20)], abs=0.01)


def test_l_energie_se_conserve_tant_que_la_chaleur_n_atteint_pas_les_bords():
    """Ce que la main perd, l'objet le gagne. Dans la coordonnée ξ, ρc dx = (ρc)_1 dξ
    des deux côtés, et les nœuds sont équidistants : l'énergie totale est la somme des
    températures, au même poids."""
    anim = TemperatureContact(materiau1="peau", materiau2="acier").run(montrer=False)
    T_init = anim.T.copy()
    for _ in range(200):
        anim.image()
    ecart = anim.T - T_init
    perdu = -np.sum(ecart[anim.x < 0])
    assert perdu > 0
    assert np.sum(ecart) == pytest.approx(0, abs=1e-6 * perdu)
