import numpy as np
import pytest
from scipy.constants import sigma

from animphys.calculs.colour_system import (
    ILLUMINANT_D65,
    LAMBDAS,
    SRGB,
    ColourSystem,
    get_img_rectangle,
    lambda_to_index,
    monochromatic_spectrum,
    planck,
    plot_degrade,
    plot_wheel,
    rainbow_to_rgb,
    xyz_from_xy,
)


def test_d65_est_le_blanc_de_l_ecran():
    np.testing.assert_allclose(SRGB.xyz_to_rgb(ILLUMINANT_D65), [1, 1, 1])


def test_spectre_plat_donne_du_blanc_grace_a_l_adaptation():
    assert SRGB.spec_to_rgb(np.ones_like(LAMBDAS), out_fmt="html") == "#ffffff"


def test_spectre_plat_sans_adaptation_est_rose():
    sans_adaptation = ColourSystem(SRGB.red, SRGB.green, SRGB.blue, ILLUMINANT_D65)
    r, g, b = sans_adaptation.spec_to_rgb(np.ones_like(LAMBDAS))
    assert r == pytest.approx(1)
    assert b < g < r


@pytest.mark.parametrize(
    ("primaire", "attendu"), [("red", [1, 0, 0]), ("green", [0, 1, 0]), ("blue", [0, 0, 1])]
)
def test_primaires_donnent_les_composantes_pures(primaire, attendu):
    np.testing.assert_allclose(SRGB.xyz_to_rgb(getattr(SRGB, primaire)), attendu, atol=1e-12)


@pytest.mark.parametrize(
    ("lineaire", "code"), [(0.0, 0.0), (0.0031308, 0.040450), (0.5, 0.735357), (1.0, 1.0)]
)
def test_codage_srgb_par_morceaux(lineaire, code):
    assert SRGB.encode(lineaire) == pytest.approx(code, abs=1e-6)


@pytest.mark.parametrize(
    ("lam", "html"), [(450, "#4b00ff"), (550, "#00ff00"), (580, "#ffc400"), (650, "#ff0000")]
)
def test_couleurs_monochromatiques_de_reference(lam, html):
    assert SRGB.spec_to_rgb(monochromatic_spectrum(lam), out_fmt="html") == html


def test_desaturation_rosit_le_rouge_spectral():
    r, g, b = SRGB.spec_to_rgb(monochromatic_spectrum(650), desature=True)
    assert r == pytest.approx(1)
    assert b > g


def test_corps_noir_vers_5500_k_presque_blanc():
    rgb = SRGB.spec_to_rgb(planck(LAMBDAS, 5500))
    assert min(rgb) > 0.95


def test_spectre_sur_une_autre_grille_interpole():
    lam = np.linspace(300, 900, 61)
    np.testing.assert_allclose(
        SRGB.spec_to_rgb(np.ones_like(lam), lambdas=lam), [1, 1, 1], atol=1e-3
    )


def test_spectre_de_mauvaise_taille_refuse():
    with pytest.raises(ValueError, match="valeurs"):
        SRGB.spec_to_rgb(np.ones(10))


def test_format_de_sortie_inconnu_refuse():
    with pytest.raises(ValueError, match="out_fmt"):
        SRGB.xyz_to_rgb(ILLUMINANT_D65, out_fmt="cmap")


def test_conversions_entier_et_html():
    assert list(ColourSystem.rgb_to_int8([1.0, 0.5, 0.0])) == [255, 128, 0]
    assert ColourSystem.rgb_to_hex([1.0, 0.5, 0.0]) == "#ff8000"


def test_conversions_inverses_entier_et_html():
    np.testing.assert_allclose(ColourSystem.int8_to_rgb([255, 128, 0]), [1, 128 / 255, 0])
    np.testing.assert_allclose(ColourSystem.hex_to_rgb("#ff8000"), [1, 128 / 255, 0])


def test_html_invalide_refuse():
    with pytest.raises(ValueError, match="rrggbb"):
        ColourSystem.hex_to_rgb("#fff")


def test_decodage_inverse_du_codage_srgb():
    lineaire = np.array([0.0, 0.002, 0.2, 0.5, 1.0])
    np.testing.assert_allclose(SRGB.decode(SRGB.encode(lineaire)), lineaire, atol=1e-12)


def test_rgb_vers_chromaticite_inverse_de_xyz_vers_rgb():
    xyz = xyz_from_xy(0.35, 0.40)
    np.testing.assert_allclose(SRGB.rgb_to_xyz(SRGB.xyz_to_rgb(xyz)), xyz, atol=1e-10)
    np.testing.assert_allclose(SRGB.rgb_to_xyz([1, 1, 1]), ILLUMINANT_D65, atol=1e-10)


class TestPlanck:
    def test_ordre_des_arguments_lambda_puis_t(self):
        assert planck(500, 5800) == pytest.approx(2.6e13, rel=0.05)

    def test_maximum_selon_la_loi_de_wien(self):
        lam = np.linspace(100, 2000, 19001)
        assert lam[np.argmax(planck(lam, 5800))] == pytest.approx(2.8978e6 / 5800, abs=0.2)

    def test_integrale_donne_stefan_boltzmann(self):
        lam = np.geomspace(10, 1e7, 200_000)  # nm
        flux = np.pi * np.trapezoid(planck(lam, 5000), lam * 1e-9)
        assert flux == pytest.approx(sigma * 5000**4, rel=1e-6)


def test_lambda_to_index_borne_a_la_grille():
    assert lambda_to_index(200) == 0
    assert lambda_to_index(550.4) == 170
    assert lambda_to_index(2000) == len(LAMBDAS) - 1


def test_arc_en_ciel_une_couleur_par_longueur_d_onde():
    assert len(rainbow_to_rgb(SRGB)) == len(LAMBDAS)


def test_xyz_from_xy_somme_a_un():
    assert xyz_from_xy(0.2, 0.3).sum() == pytest.approx(1)


def test_image_de_couleurs_flottantes_non_noire():
    image = get_img_rectangle([[1.0, 0.5, 0.0]] * 20)
    assert image.shape == (2, 20, 3)
    assert image.max() == 1.0


def test_degrade_et_roue_s_enregistrent(tmp_path):
    couleurs = rainbow_to_rgb(SRGB)
    fig, _ = plot_degrade(couleurs, x=LAMBDAS, xlabel="λ (nm)")
    fig.savefig(tmp_path / "degrade.png")
    fig, ax = plot_wheel(couleurs, r_int=0.5)
    fig.savefig(tmp_path / "roue.png")  # l'ancienne astuce _direction plantait ici
    assert ax.name == "polar"
