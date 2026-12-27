"""Les interférences à deux ondes : Spectre, Michelson, Young, localisation du coin d'air."""

import numpy as np
import pytest

from animphys.optique import (
    ECART_SODIUM,
    LAMBDA_SODIUM,
    LocalisationCoin,
    MichelsonCoin,
    MichelsonLame,
    Spectre,
    YoungLumiereBlanche,
)


@pytest.mark.parametrize(
    "fabrique",
    [
        lambda: MichelsonLame(spectre="mono"),
        lambda: MichelsonLame(spectre="doublet"),
        lambda: MichelsonLame(spectre="carre"),
        lambda: MichelsonCoin(spectre="blanc"),
        lambda: MichelsonCoin(spectre="doublet"),
        lambda: YoungLumiereBlanche(),
    ],
)
def test_une_figure_se_construit_et_se_regle(fabrique):
    figure = fabrique().run(montrer=False)
    assert figure._film is None
    for slider in figure._sliders:
        slider.set_val((slider.valmin + slider.valmax) / 2)


class TestSpectre:
    def test_une_raie_donne_la_formule_de_fresnel(self):
        raie = Spectre.monochromatique(500.0)
        delta = np.array([0.0, 125.0, 250.0, 500.0])
        assert raie.eclairement(delta) == pytest.approx([1, 0.5, 0, 1])

    def test_anticoincidence_du_doublet_du_sodium(self):
        """V = |cos(π Δσ δ)| : nul pour δ = λ0²/2Δλ ≈ 289 µm, 1 pour δ = λ0²/Δλ."""
        sodium = Spectre.doublet()
        battement = LAMBDA_SODIUM**2 / ECART_SODIUM
        assert battement == pytest.approx(578.8e3, rel=1e-3)
        assert sodium.visibilite([battement / 2, battement]) == pytest.approx([0, 1], abs=1e-3)

    def test_spectre_carre_contraste_en_sinus_cardinal(self):
        """Pour un spectre plat de largeur Δσ : V = |sinc(Δσ δ)|, nul en δ = λ0²/Δλ."""
        carre = Spectre.carre(600.0, 10.0)
        coherence = 600.0**2 / 10.0
        assert carre.visibilite([coherence / 2]) == pytest.approx(2 / np.pi, rel=1e-3)
        assert carre.visibilite([coherence]) < 0.01

    def test_pas_de_resurgence_aux_grandes_differences_de_marche(self):
        assert Spectre.carre(600.0, 10.0).visibilite([1e6, 5e6]).max() < 0.01

    def test_frange_centrale_blanche_et_blanc_d_ordre_superieur(self):
        blanc = Spectre.blanc()
        centre, loin = blanc.couleurs([0.0, 20e3])
        assert centre == pytest.approx([1, 1, 1], abs=1e-4)
        # au-delà de quelques µm : un gris uniforme, d'éclairement moitié
        assert np.ptp(loin) < 0.02
        assert blanc.eclairement(20e3) == pytest.approx(0.5, abs=0.01)

    def test_une_frange_sombre_est_noire(self):
        raie = Spectre.monochromatique(600.0)
        assert raie.couleurs([300.0])[0] == pytest.approx([0, 0, 0], abs=1e-6)


class TestMichelsonLame:
    def test_rayon_des_anneaux_brillants(self):
        """Centre brillant (p0 entier) : le k-ième anneau brillant en r_k ≈ f' √(kλ0/e)."""
        lame = MichelsonLame(spectre="mono", longueur_onde=600.0, epaisseur=0.6).run(montrer=False)
        p0 = 2 * lame.e_nm() / lame.longueur_onde
        assert p0 == pytest.approx(2000)
        r = np.linspace(0, 10, 200_001)
        ordre = lame.delta(r) / lame.longueur_onde
        r_3 = r[np.argmin(np.abs(ordre - (p0 - 3)))]
        # exact : cos i_3 = 1 - 3λ0/2e et r = f' tan i ; approché (Gauss) à 0,2 % près
        i_3 = np.arccos(1 - 3 * 600e-9 / (2 * 0.6e-3))
        assert r_3 == pytest.approx(100 * np.tan(i_3), rel=1e-4)
        assert r_3 == pytest.approx(lame.rayon_anneau(3), rel=2e-3)
        assert lame.rayon_anneau(3) == pytest.approx(100 * np.sqrt(3 * 600e-9 / 0.6e-3))


class TestMichelsonCoin:
    def test_interfrange(self):
        coin = MichelsonCoin(spectre="mono", longueur_onde=600.0, angle=0.3).run(montrer=False)
        assert coin.interfrange() == pytest.approx(1.0)  # 600 nm / 0,6 mrad = 1 mm
        x = np.array([0.0, coin.interfrange()])
        assert np.diff(coin.delta(x))[0] == pytest.approx(coin.longueur_onde)


class TestYoung:
    def test_le_spectre_cannele_s_annule_en_demi_ordre(self):
        """En δ = 1,5 µm, la longueur d'onde 600 nm est éteinte (δ = 2,5 λ)."""
        young = YoungLumiereBlanche(position=1.5).run(montrer=False)
        assert young.delta(young.position) == pytest.approx(1500)
        _, cannele = young.spectre_vise()
        i = np.argmin(np.abs(young.visible.raies - 600))
        assert cannele[i] < 1e-3

    def test_les_fleches_deplacent_le_point_vise(self):
        young = YoungLumiereBlanche(position=1.0, champ=5.0).run(montrer=False)
        assert young.touche("right")
        assert young.position == pytest.approx(1.05)


class TestLocalisationCoin:
    def test_une_frange_brillante_sur_l_arete_et_l_interfrange_sur_les_miroirs(self):
        coin = LocalisationCoin(angle=2.0, longueur_onde=600.0, incidence=0.0)
        i = coin.interfrange()
        assert i == pytest.approx(0.6 / (2 * np.sin(np.radians(2.0))))  # ≈ λ0/2α ≈ 8,6 µm
        assert i == pytest.approx(0.6 / (2 * np.radians(2.0)), rel=1e-3)
        assert coin.eclairement(0.0, 0.0, 0.0) == pytest.approx(1.0)
        assert coin.eclairement(i, 0.0, 0.0) == pytest.approx(1.0, abs=1e-6)
        assert coin.eclairement(i / 2, 0.0, 0.0) == pytest.approx(0.0, abs=1e-6)

    def test_franges_inclinees_de_i_hors_des_miroirs(self):
        """Une seule onde : δ ≈ 2α (x cos i − z sin i), des plans inclinés de i."""
        coin = LocalisationCoin(angle=3.0, incidence=10.0)
        z = 30.0
        x = z * np.tan(np.radians(10.0))
        assert coin.difference_de_marche(x, z, 10.0) == pytest.approx(0, abs=0.5)
        # de part et d'autre des miroirs : δ(x, −z, i) = δ(x, z, −i)
        assert coin.difference_de_marche(x, -z, 10.0) == pytest.approx(
            coin.difference_de_marche(x, z, -10.0), rel=1e-6
        )

    def test_localisees_sur_les_miroirs_en_incidence_normale(self):
        """Incidences uniformes sur ±Δi : contraste |sinc(4αzΔi/λ0)|, nul en z = λ0/4αΔi."""
        coin = LocalisationCoin(angle=3.0)
        incidences = coin.entre(-5.0, 5.0)
        x = np.linspace(-15, 15, 3001)
        assert coin.contraste(coin.eclairement(x, 0.0, incidences)) > 0.99
        z0 = coin.longueur_onde * 1e-3 / (4 * np.radians(coin.angle) * np.radians(5.0))
        assert coin.contraste(coin.eclairement(x, z0, incidences)) < 0.03
        assert coin.contraste(coin.eclairement(x, -z0, incidences)) < 0.03

    def test_localisees_sur_la_droite_z_moins_x_tan_i_en_incidence_oblique(self):
        coin = LocalisationCoin(angle=3.0)
        incidences = coin.entre(10.0, 20.0)
        z = 30.0
        x_loc = -z / np.tan(np.radians(15.0))
        autour = np.linspace(-6, 6, 601)
        assert coin.contraste(coin.eclairement(x_loc + autour, z, incidences)) > 0.95
        assert coin.contraste(coin.eclairement(autour, z, incidences)) < 0.15

    def test_regler_i_superpose_et_comble_les_intermediaires(self):
        coin = LocalisationCoin(superposer=True).run(montrer=False)
        (curseur_i,) = [s for s in coin._sliders if s.label.get_text() == "$i$ (°)"]
        curseur_i.set_val(5.0)
        assert len(coin.vues) > 10  # un saut de 5° est comblé
        assert max(np.diff(coin.vues)) <= coin.pas_incidence() + 1e-12
        curseur_i.set_val(-5.0)
        bornes = (min(coin.vues), max(coin.vues))
        assert bornes == pytest.approx((-5.0, 5.0), abs=coin.pas_incidence())
        moyenne = coin.eclairement(coin.X, coin.Z, coin.vues)
        assert coin.somme / len(coin.vues) == pytest.approx(moyenne)

    def test_sans_superposition_une_seule_onde(self):
        coin = LocalisationCoin().run(montrer=False)
        (curseur_i,) = [s for s in coin._sliders if s.label.get_text() == "$i$ (°)"]
        curseur_i.set_val(12.0)
        assert coin.vues == [12.0]

    def test_les_boutons_superposer_et_recommencer(self):
        coin = LocalisationCoin().run(montrer=False)
        superposer, recommencer = coin._widgets_boutons
        assert superposer.label.get_text() == "Superposer (s)"
        superposer._observers.process("clicked", None)
        assert coin.superposer
        assert superposer.label.get_text() == "Une seule onde (s)"
        coin.incidence = 8.0
        coin.regler_incidence()
        assert len(coin.vues) > 1
        recommencer._observers.process("clicked", None)
        assert coin.vues == [8.0]

    def test_l_ecran_se_relit_dans_les_incidences_superposees(self):
        coin = LocalisationCoin(superposer=True, ecran=10.0, hauteur=80.0).run(montrer=False)
        coin.incidence = 6.0
        coin.regler_incidence()
        assert coin.touche("up")
        assert coin.ecran == pytest.approx(11.6)
        attendu = coin.eclairement(coin.x_ecran, 11.6, coin.vues)
        assert coin.somme_ecran / len(coin.vues) == pytest.approx(attendu)

    def test_s_ne_sauvegarde_plus_la_figure(self):
        from animphys.animation import STYLE

        assert "s" not in STYLE["keymap.save"]
