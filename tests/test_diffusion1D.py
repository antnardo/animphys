import numpy as np
import pytest

from animphys.calculs.diffusion1D import Diffusion1D


def solveur(
    N=101,
    xtot=1.0,
    dt=1e-3,
    coef=None,
    type0="dirichlet",
    lim0=0.0,
    type1="dirichlet",
    lim1=0.0,
    S=None,
    U0=None,
    memoire=True,
):
    diffusion = Diffusion1D(N, xtot, memoire=memoire)
    diffusion.config(
        dt=dt, coef=coef or [[xtot, 1.0]], type0=type0, lim0=lim0, type1=type1, lim1=lim1, S=S
    )
    diffusion.set_initial_conditions(np.zeros(N) if U0 is None else U0, ti=0)
    return diffusion


@pytest.mark.parametrize("D", [0.1, 1.0])
@pytest.mark.parametrize("xtot", [1.0, 0.004])
def test_mode_propre_decroit_avec_le_coefficient_de_diffusion(D, xtot):
    # sin(πx/L)·exp(−Dπ²t/L²) : le facteur 2 d'avant octobre 2026 doublait le taux.
    x = np.linspace(0, xtot, 101)
    t = 0.1 * xtot**2 / D
    diffusion = solveur(xtot=xtot, dt=t / 200, coef=[[xtot, D]], U0=np.sin(np.pi * x / xtot))
    attendu = np.sin(np.pi * x / xtot) * np.exp(-D * np.pi**2 * t / xtot**2)
    np.testing.assert_allclose(diffusion(t), attendu, atol=2e-4)


def test_regime_permanent_entre_deux_milieux_conserve_le_flux():
    D1, D2 = 1.0, 0.25
    diffusion = solveur(
        coef=[[0.5, D1], [1.0, D2]], lim0=310.0, lim1=280.0, dt=0.01, U0=np.full(101, 295.0)
    )
    T_interface = (D1 * 310 + D2 * 280) / (D1 + D2)
    x = diffusion.x
    attendu = np.where(
        x <= 0.5,
        310 + (T_interface - 310) * x / 0.5,
        T_interface + (280 - T_interface) * (x - 0.5) / 0.5,
    )
    np.testing.assert_allclose(diffusion(20), attendu, atol=1e-6)


def test_interface_placee_en_fraction_de_xtot():
    xtot = 4e-3
    diffusion = solveur(
        N=41, xtot=xtot, coef=[[xtot / 4, 1e-7], [xtot, 1e-6]], lim0=1.0, lim1=0.0, dt=1.0
    )
    profil = diffusion(200)
    pentes = np.diff(profil) / diffusion.dx
    # Pente plus raide dans le milieu le moins diffusif, à gauche du nœud 10 = xtot/4.
    assert pentes[:10] == pytest.approx(np.full(10, pentes[0]))
    assert pentes[0] == pytest.approx(10 * pentes[-1])


def test_deux_milieux_isoles_conservent_la_quantite_totale():
    U0 = np.where(np.arange(101) < 50, 1.0, 0.0)
    diffusion = solveur(
        coef=[[0.5, 1.0], [1.0, 0.1]], type0="neumann", type1="neumann", U0=U0, dt=1e-4
    )
    x = diffusion.x
    assert np.trapezoid(diffusion(0.1), x) == pytest.approx(np.trapezoid(U0, x), rel=1e-12)


def test_contact_de_deux_milieux_prend_aussitot_sa_temperature():
    # même capacité des deux côtés : (√D1 T1 + √D2 T2)/(√D1 + √D2), indépendante du temps
    U0 = np.where(np.arange(401) < 200, 1.0, 0.0)
    U0[200] = 0.5
    diffusion = solveur(N=401, coef=[[0.5, 1.0], [1.0, 0.25]], lim0=1.0, U0=U0, dt=5e-6)
    for t in (2e-4, 1e-3, 5e-3):
        assert diffusion(t)[200] == pytest.approx(2 / 3, abs=1e-4)


def test_neumann_nul_conserve_la_quantite_totale():
    x = np.linspace(0, 1, 101)
    U0 = np.exp(-(((x - 0.3) / 0.1) ** 2))
    diffusion = solveur(type0="neumann", type1="neumann", U0=U0, dt=1e-3)
    assert np.trapezoid(diffusion(0.5), x) == pytest.approx(np.trapezoid(U0, x), rel=1e-12)


def test_neumann_impose_le_gradient_et_non_le_flux():
    diffusion = solveur(type1="neumann", lim0=2.0, lim1=-3.0, dt=0.01)
    np.testing.assert_allclose(diffusion(10), 2.0 - 3.0 * diffusion.x, atol=1e-6)


def test_neumann_local_constant_equivaut_a_neumann():
    commun = {"type1": "dirichlet", "lim1": 1.0, "dt": 1e-3}
    fixe = solveur(type0="neumann", lim0=0.5, **commun)
    local = solveur(type0="neumann_local", lim0=lambda t, U: 0.5, **commun)
    np.testing.assert_allclose(local(0.2), fixe(0.2), atol=1e-12)


def test_neumann_local_recoit_l_instant_et_la_valeur_au_bord():
    recus = []

    def gradient(t, U):
        recus.append((t, U))
        return 0.0

    diffusion = solveur(type0="neumann_local", lim0=gradient, U0=np.full(101, 7.0), dt=0.1)
    diffusion(0.3)
    assert [t for t, _ in recus] == pytest.approx([0.0, 0.1, 0.2])
    assert recus[0][1] == 7.0


def test_source_uniforme_donne_une_parabole():
    S, D = 2.0, 0.5
    diffusion = solveur(coef=[[1.0, D]], S=S, dt=0.01)
    x = diffusion.x
    np.testing.assert_allclose(diffusion(10), S / (2 * D) * x * (1 - x), atol=1e-8)


class TestMemoire:
    def test_instant_courant_relu_sans_erreur(self):
        diffusion = solveur()
        premier = diffusion(0.05)
        np.testing.assert_array_equal(diffusion(0.05), premier)

    def test_instant_atteint_sans_accumulation_flottante(self):
        diffusion = solveur(dt=0.01)
        diffusion(5)
        assert diffusion.t == 5.0
        assert len(diffusion.time) == 501

    def test_instant_passe_relu_au_premier_pas_superieur_avec_avertissement(self):
        diffusion = solveur(dt=0.1, U0=np.linspace(0, 1, 101))
        diffusion(1)
        with pytest.warns(UserWarning, match="multiple de dt.*t=0.3"):
            np.testing.assert_array_equal(diffusion(0.25), diffusion.memoire[3])

    def test_multiple_de_dt_sans_avertissement(self, recwarn):
        diffusion = solveur(dt=0.1)
        diffusion(0.3)
        diffusion(0.1)
        assert not recwarn

    def test_sans_memoire_seuls_les_instants_demandes_sont_gardes(self):
        diffusion = solveur(dt=0.1, memoire=False)
        diffusion(1)
        diffusion(0.5)
        assert diffusion.time == pytest.approx([0, 0.5, 1])
        assert diffusion.t == 1.0

    def test_sans_memoire_instant_ancien_recalcule_a_l_identique(self):
        tout = solveur(dt=0.1, U0=np.linspace(0, 1, 101))
        partiel = solveur(dt=0.1, U0=np.linspace(0, 1, 101), memoire=False)
        tout(1)
        partiel(1)
        np.testing.assert_array_equal(partiel(0.4), tout(0.4))
        np.testing.assert_array_equal(partiel(1), tout(1))

    def test_evolution_en_un_point(self):
        diffusion = solveur(dt=0.1, type1="neumann", lim0=1.0, lim1=0.0)
        diffusion(0.5)
        t, U = diffusion.evolution(0.0)
        np.testing.assert_allclose(t, np.arange(6) * 0.1)
        np.testing.assert_allclose(U[1:], 1.0)  # Dirichlet au bord x = 0

    def test_evolution_interpole_entre_les_noeuds(self):
        diffusion = solveur(N=11, dt=0.1, type1="neumann", lim0=2.0, lim1=0.0)
        diffusion(50)  # régime permanent uniforme
        _, U = diffusion.evolution(0.55)
        assert U[-1] == pytest.approx(2.0, abs=1e-6)

    def test_evolution_hors_du_domaine_refusee(self):
        with pytest.raises(ValueError, match="hors du domaine"):
            solveur().evolution(2.0)

    def test_instant_anterieur_refuse(self):
        with pytest.raises(ValueError, match="antérieur"):
            solveur()(-1)

    def test_resultat_renvoye_est_une_copie(self):
        diffusion = solveur()
        diffusion(0.01)[:] = 99
        assert np.all(diffusion(0.01) != 99)


class TestRestart:
    def test_restart_garde_xtot_et_ne_modifie_pas_u0(self):
        U0 = np.sin(np.pi * np.linspace(0, 2, 51) / 2)
        sauvegarde = U0.copy()
        diffusion = solveur(N=51, xtot=2.0, U0=U0)
        premier = diffusion(0.1)
        diffusion.restart()
        np.testing.assert_array_equal(U0, sauvegarde)
        assert diffusion.xtot == 2.0
        assert diffusion.t == 0.0
        np.testing.assert_array_equal(diffusion(0.1), premier)


def test_conditions_initiales_avant_config_acceptees():
    diffusion = Diffusion1D(11)
    diffusion.set_initial_conditions(np.ones(11), ti=2.0)
    diffusion.config(dt=0.1, coef=[[1, 1.0]], type0="neumann", lim0=0, type1="neumann", lim1=0)
    np.testing.assert_allclose(diffusion(3.0), np.ones(11))


@pytest.mark.parametrize(
    ("type0", "lim0", "message"),
    [("flux", 0.0, "inconnue"), ("neumann_local", 0.0, "fonction"), ("dirichlet", abs, "nombre")],
)
def test_condition_aux_limites_invalide_refusee(type0, lim0, message):
    with pytest.raises(ValueError, match=message):
        Diffusion1D(11).config(
            dt=0.1, coef=[[1, 1.0]], type0=type0, lim0=lim0, type1="dirichlet", lim1=0.0
        )


def test_derniere_frontiere_differente_de_xtot_refusee():
    with pytest.raises(ValueError, match="xtot"):
        Diffusion1D(11, xtot=2).config(
            dt=0.1, coef=[[1, 1.0]], type0="dirichlet", lim0=0, type1="dirichlet", lim1=0
        )
