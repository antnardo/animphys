"""Le paquet d'ondes dispersif et le rayonnement d'une charge accélérée."""

import numpy as np
import pytest

from animphys.ondes import (
    RELATIONS,
    DipoleOscillant,
    EffetPeau,
    GuideOndes,
    OndeProgressive,
    OndeStationnaire,
    PaquetDispersif,
    RayonnementCharge,
    ReflexionConducteur,
)


@pytest.mark.parametrize("dispersion", list(RELATIONS))
def test_le_paquet_avance_sans_erreur(dispersion):
    paquet = PaquetDispersif(dispersion=dispersion).run(montrer=False)
    for _ in range(3):
        paquet.image()
    assert paquet.t > 0


@pytest.mark.parametrize("mouvement", ["lineaire", "circulaire", "souris"])
def test_le_rayonnement_avance_sans_erreur(mouvement):
    anim = RayonnementCharge(mouvement=mouvement).run(montrer=False)
    for _ in range(3):
        anim.image()
    assert anim.t > 0


class TestPaquetDispersif:
    @pytest.mark.parametrize(
        ("dispersion", "vg"),
        [
            ("non dispersif", 1),
            ("plasma", 0.5),
            ("gravite", 0.5),
            ("capillarite", 1.5),
            ("schrodinger", 2),
        ],
    )
    def test_la_vitesse_de_groupe(self, dispersion, vg):
        """v_g / v_φ : 1/(1 + r²) pour le plasma (r = 1) ; 1/2, 3/2, 2 pour les puissances."""
        assert PaquetDispersif(dispersion=dispersion).vg == pytest.approx(vg, rel=1e-6)

    @pytest.mark.parametrize("dispersion", ["gravite", "schrodinger", "plasma"])
    def test_l_enveloppe_avance_a_la_vitesse_de_groupe(self, dispersion):
        """Le barycentre de |ψ|² est en v_g t, même quand le paquet s'étale."""
        paquet = PaquetDispersif(dispersion=dispersion).run(montrer=False)
        t = 20.0
        x = np.linspace(-30, 80, 8000)
        densite = np.abs(paquet.psi(x, t)) ** 2
        centre = np.sum(x * densite) / np.sum(densite)
        assert centre == pytest.approx(paquet.vg * t, abs=0.05)

    def test_sans_dispersion_le_paquet_ne_se_deforme_pas(self):
        paquet = PaquetDispersif(dispersion="non dispersif").run(montrer=False)
        x = np.linspace(-10, 10, 500)
        assert np.allclose(paquet.psi(x + 7.3, 7.3), paquet.psi(x, 0), atol=1e-9)

    def test_le_point_noir_reste_sur_une_crete_de_la_porteuse(self):
        """Sans dispersion, la porteuse cos(2π(x - t)) vaut 1 au point suivi."""
        paquet = PaquetDispersif(dispersion="non dispersif").run(montrer=False)
        paquet.t = 13.37
        x_phase, x_groupe = paquet.positions()
        assert abs(x_phase - x_groupe) <= paquet.saut
        assert np.angle(paquet.psi(x_phase)[0]) == pytest.approx(0, abs=1e-9)


class TestRayonnementCharge:
    def test_l_instant_retarde_verifie_l_equation_de_retard(self):
        anim = RayonnementCharge(mouvement="circulaire").run(montrer=False)
        anim.t = 3.21
        X, Y = np.array([1.7, -0.4, 2.2]), np.array([0.3, -2.1, 2.2])
        t_ret = anim.retarde(X, Y)
        (xq, yq), _ = anim.charge(t_ret)
        assert np.allclose(anim.t - t_ret, np.hypot(X - xq, Y - yq), atol=1e-10)

    def test_pas_de_rayonnement_dans_l_axe_de_l_oscillation(self):
        """Oscillation selon y : E est nul sur l'axe (Oy), maximal sur (Ox)."""
        anim = RayonnementCharge(mouvement="lineaire").run(montrer=False)
        anim.t = 0.37
        Ex, Ey = anim.champ(np.array([0.0, 2.0]), np.array([2.0, 0.0]))
        assert np.hypot(Ex[0], Ey[0]) == pytest.approx(0, abs=1e-12)
        assert np.hypot(Ex[1], Ey[1]) > 0.1

    def test_le_champ_est_transverse_et_en_un_sur_r(self):
        """Loin de la charge, E ⊥ n et r|E| ne dépend pas de r à phase égale."""
        anim = RayonnementCharge(mouvement="circulaire", amplitude=0.01).run(montrer=False)
        anim.t = 5.0
        Ex1, Ey1 = anim.champ(np.array([3.0]), np.array([0.0]))
        _, Ey2 = anim.champ(np.array([4.0]), np.array([0.0]), t=6.0)  # même retard de phase
        assert Ex1[0] == pytest.approx(0, abs=0.01 * abs(Ey1[0]))
        assert 3 * Ey1[0] == pytest.approx(4 * Ey2[0], rel=1e-2)

    def test_a_la_souris_la_charge_reste_lente_devant_c(self):
        anim = RayonnementCharge(mouvement="souris").run(montrer=False)
        anim.cible = np.array([anim.rayon_souris, 0.0])  # un saut du pointeur
        vitesse_max = 0
        for _ in range(200):
            anim.image()
            vitesse_max = max(vitesse_max, np.hypot(*anim.vitesse))
        assert 0.3 < vitesse_max < 0.5
        assert np.hypot(*(anim.position - anim.cible)) < 0.01 * anim.rayon_souris

    def test_le_dessin_blitte_rend_les_artistes_qui_changent(self):
        """Redessiner par blit : l'image ne contient que ce que dessiner() rend."""
        anim = RayonnementCharge(mouvement="circulaire").run(montrer=False)
        assert anim.blit
        rendus = anim.image()
        for artiste in (anim.fleches, anim.point, anim.trajectoire):
            assert artiste in rendus
        assert any(texte in rendus for texte, _ in anim._horloges)

    def test_le_passe_de_la_souris_suit_chaque_pas(self):
        """Le passé converti en tableaux est refait après chaque pas, pas figé."""
        anim = RayonnementCharge(mouvement="souris").run(montrer=False)
        anim.cible = np.array([0.1, 0.0])
        anim.charge(0.0)
        anim.avancer(anim.dt)
        assert anim._passe is None
        r, _ = anim.charge(anim.t + anim.dt)
        assert np.allclose(r, anim.position)

    def test_l_echelle_des_fleches_borne_leur_longueur(self):
        norme = np.array([0.0, 1e-6, 0.1, 1.0, 1e6])
        for echelle in RayonnementCharge.ECHELLES[1:]:
            anim = RayonnementCharge(echelle=echelle)
            longueur = anim.longueur(norme)
            assert np.all((anim.longueur_min <= longueur) & (longueur <= 1))
            assert np.all(np.diff(longueur) >= 0)
        assert np.all(RayonnementCharge(echelle="constante").longueur(norme) == 1)
        with pytest.raises(ValueError):
            RayonnementCharge(echelle="x")

    def test_les_touches_changent_de_mouvement(self):
        anim = RayonnementCharge().run(montrer=False)
        assert anim.touche("2")
        assert anim.mouvement == "circulaire"
        assert not anim.touche("x")


class TestDipoleOscillant:
    def test_l_animation_avance_sans_erreur(self):
        anim = DipoleOscillant(points=101).run(montrer=False)
        for _ in range(3):
            anim.image()
        assert anim.t > 0

    def test_le_champ_est_tangent_aux_lignes_de_niveau(self):
        """E · grad Ψ = 0 : les lignes de niveau de Ψ sont bien les lignes de champ."""
        anim = DipoleOscillant()
        rng = np.random.default_rng(0)
        X, Z = rng.uniform(-1.5, 1.5, 50), rng.uniform(-1.5, 1.5, 50)
        t, h = 0.37, 1e-6
        gx = (anim.courant(X + h, Z, t) - anim.courant(X - h, Z, t)) / (2 * h)
        gz = (anim.courant(X, Z + h, t) - anim.courant(X, Z - h, t)) / (2 * h)
        Ex, Ez = anim.champ(X, Z, t)
        cosinus = (Ex * gx + Ez * gz) / np.hypot(Ex, Ez) / np.hypot(gx, gz)
        assert np.max(np.abs(cosinus)) < 1e-6

    def test_en_zone_de_rayonnement_le_champ_est_transverse_en_1_sur_r(self):
        """Loin du dipôle, à θ = π/4 : E_r ≪ E_θ, et r E_θ ne dépend plus de r à phase fixée."""
        anim = DipoleOscillant()
        r = np.array([20.0, 40.0])  # en λ ; t - r entier : p'' extrémal
        X, Z = r / np.sqrt(2), r / np.sqrt(2)
        Ex, Ez = anim.champ(X, Z, r)
        Er = (Ex * X + Ez * Z) / r
        Et = (Ex * Z - Ez * X) / r
        assert np.all(np.abs(Er / Et) < 1e-2)
        assert r[0] * Et[0] == pytest.approx(r[1] * Et[1], rel=1e-3)


@pytest.mark.parametrize(
    ("classe", "options"),
    [
        (EffetPeau, {}),
        (ReflexionConducteur, {}),
        (GuideOndes, {}),
        (GuideOndes, {"pulsation": 0.5}),
        (OndeProgressive, {"forme": "amortie"}),
    ],
)
def test_les_ondes_dans_les_conducteurs_avancent_sans_erreur(classe, options):
    anim = classe(**options).run(montrer=False)
    for _ in range(3):
        anim.image()
    assert anim.t > 0


class TestEffetPeau:
    @pytest.mark.parametrize(("f", "delta"), [(50, 9.2e-3), (1e6, 65e-6), (5e9, 0.92e-6)])
    def test_les_ordres_de_grandeur(self, f, delta):
        """Cuivre, γ = 6e7 S/m : 9,2 mm à 50 Hz, 65 µm à 1 MHz, 0,92 µm à 5 GHz."""
        assert EffetPeau(conductivite=6e7).epaisseur(f) == pytest.approx(delta, rel=1e-2)

    def test_l_amplitude_decroit_en_exp_moins_z_sur_delta(self):
        anim = EffetPeau()
        delta = anim.epaisseur()
        amplitude = [np.max(np.abs(anim.champs(z, np.linspace(0, 1, 401))[0])) for z in (0, delta)]
        assert amplitude[1] / amplitude[0] == pytest.approx(np.exp(-1), rel=1e-3)


class TestReflexionConducteur:
    def test_e_est_nul_sur_le_conducteur_et_b_y_a_un_ventre(self):
        anim = ReflexionConducteur()
        for t in np.linspace(0, 1, 7):
            (_, _, E), (_, _, cB) = anim.champs(np.array([0.0]), t)
            assert E[0] == pytest.approx(0, abs=1e-12)
            assert cB[0] == pytest.approx(anim.courant(t))

    def test_les_noeuds_de_b_sont_a_un_quart_de_longueur_d_onde(self):
        anim = ReflexionConducteur()
        _, (_, _, cB) = anim.champs(np.array([-0.25, -0.75]), 0.13)
        assert np.allclose(cB, 0, atol=1e-12)


class TestGuideOndes:
    def test_vphi_vg_vaut_c_carre(self):
        for pulsation in (1.2, 2.5, 3.7):
            vphi, vg = GuideOndes(mode=1, pulsation=pulsation).vitesses()
            assert vphi * vg == pytest.approx(1)
            assert vphi > 1 > vg

    def test_sous_la_coupure_le_mode_est_evanescent(self):
        assert GuideOndes(mode=2, pulsation=1.5).vitesses() is None
        assert GuideOndes(mode=2, pulsation=2.5).vitesses() is not None

    def test_le_champ_est_nul_sur_les_parois(self):
        anim = GuideOndes(mode=3, pulsation=3.5)
        Z = np.linspace(0, 6, 11)
        for x in (0.0, 1.0):
            assert np.allclose(anim.champ(np.full_like(Z, x), Z, 0.3), 0, atol=1e-12)


@pytest.mark.parametrize("classe", [OndeStationnaire, ReflexionConducteur])
def test_chaque_courbe_se_masque_par_son_bouton(classe):
    anim = classe().run(montrer=False)
    assert [b.etiquette() for b in anim._boutons] == ["☑ incidente", "☑ réfléchie", "☑ somme"]
    anim._boutons[2].action()  # masque la somme
    anim.image()
    lignes = (
        [anim.somme] if classe is OndeStationnaire else [anim.lignes["E"][2], anim.lignes["cB"][2]]
    )
    assert all(len(ligne.get_xdata()) == 0 for ligne in lignes)
    assert anim._boutons[2].etiquette() == "☐ somme"
    assert anim.touche("c")  # la touche c masque les deux composantes
    assert not anim.visibles["incidente"] and not anim.visibles["reflechie"]


class TestGuideOndesLignes:
    @pytest.mark.parametrize("pulsation", [2.5, 0.6])
    def test_e_vaut_moins_la_derivee_de_a(self, pulsation):
        """E_y = -∂A_y/∂t, avec t en périodes et A en E0/ω : E = -(1/2π) ∂A/∂t."""
        anim = GuideOndes(mode=2, pulsation=pulsation)
        X, Z, t, h = np.array([0.3, 0.7]), np.array([0.4, 2.1]), 0.17, 1e-6
        dA = (anim.potentiel(X, Z, t + h) - anim.potentiel(X, Z, t - h)) / (2 * h)
        assert np.allclose(anim.champ(X, Z, t), -dA / (2 * np.pi), atol=1e-6)

    def test_les_lignes_de_b_ne_touchent_pas_les_parois(self):
        """A_y = 0 sur les plans x = 0 et x = a : B_x y est nul, B leur est tangent."""
        anim = GuideOndes(mode=3)
        Z = np.linspace(0, 6, 7)
        for x in (0.0, 1.0):
            assert np.allclose(anim.potentiel(np.full_like(Z, x), Z, 0.3), 0, atol=1e-12)

    def test_les_boutons_changent_le_mode_et_le_trace(self):
        anim = GuideOndes(mode=3, trace="B").run(montrer=False)
        etiquettes = [b.etiquette() for b in anim._boutons]
        assert etiquettes == ["Mode TE3", "Tracé : B"]
        anim._boutons[0].action()
        anim._boutons[1].action()
        assert (anim.mode, anim.trace) == (1, "E")
        anim.image()  # E : symboles ; puis B : lignes de niveau
        anim._boutons[1].action()
        anim.image()
        assert anim.lignes is not None


def test_le_spectre_du_paquet_suit_le_curseur():
    anim = PaquetDispersif(largeur=0.05).run(montrer=False)
    anim._sliders[0].set_val(0.15)
    anim.image()
    assert anim.spectre.get_x() == pytest.approx(1 - 0.3)
    assert anim.spectre.get_width() == pytest.approx(0.6)


def test_les_courbes_de_l_effet_de_peau_se_masquent():
    anim = EffetPeau().run(montrer=False)
    assert [b.etiquette() for b in anim._boutons] == ["☑ E (et j)", "☑ B", "☑ enveloppe"]
    anim._boutons[1].action()
    anim._boutons[2].action()
    anim.image()
    assert len(anim.courbe_B.get_xdata()) == len(anim.env_haut.get_xdata()) == 0
    assert len(anim.courbe_E.get_xdata()) > 0
