import numpy as np
import pytest

from animphys.calculs.schrodinger import (
    VINFTY,
    Schrodinger,
    gauss,
    gauss_k,
    square_barrier,
    theta,
)


def paquet_libre(N=2**11, dx=0.1, a=3.0, x0=-20.0, k0=2.0, V=None):
    x = np.arange(-N * dx / 2, N * dx / 2, dx)
    return Schrodinger(x, gauss(x, a, x0, k0), np.zeros_like(x) if V is None else V(x))


def test_paquet_initial_norme():
    assert paquet_libre().norme() == pytest.approx(1, rel=1e-12)


def test_norme_conservee_avec_une_barriere():
    S = paquet_libre(V=lambda x: square_barrier(x, 3, 1.5, xlim=(-90, 90)))
    S.time_step(0.01, 2000)
    assert S.norme() == pytest.approx(1, rel=1e-10)


def test_paquet_libre_suit_la_solution_analytique():
    a, x0, k0, t = 3.0, -20.0, 2.0, 10.0
    S = paquet_libre(a=a, x0=x0, k0=k0)
    S.time_step(0.01, 1000)
    densite = np.abs(S.psi_x) ** 2
    centre = np.sum(S.x * densite) * S.dx
    ecart_type = np.sqrt(np.sum((S.x - centre) ** 2 * densite) * S.dx)
    assert S.t == pytest.approx(t)
    assert centre == pytest.approx(x0 + k0 * t, abs=1e-6)  # ħk0/m·t
    assert ecart_type == pytest.approx(a / np.sqrt(2) * np.sqrt(1 + (t / a**2) ** 2), rel=1e-6)


def test_zero_pas_ne_change_rien():
    S = paquet_libre()
    avant = S.psi_x.copy()
    S.time_step(0.01, Nsteps=0)
    np.testing.assert_array_equal(S.psi_x, avant)
    assert S.t == 0


def test_nombre_de_pas_negatif_refuse():
    with pytest.raises(ValueError, match="négatif"):
        paquet_libre().time_step(0.01, -1)


def test_mur_reflechit_meme_quand_v_dt_est_multiple_de_2_pi():
    # V·dt/ħ = 2π·1000 : l'ancien mur, de phase nulle modulo 2π, était transparent.
    dt = 2 * np.pi * 1000 / VINFTY
    S = paquet_libre(x0=60.0, k0=3.0, V=lambda x: square_barrier(x, 0, 0, xlim=(-80, 80)))
    S.time_step(dt, round(12 / dt))
    dehors = np.abs(S.x) > 80
    assert np.sum(np.abs(S.psi_x[dehors]) ** 2) * S.dx < 1e-3


def test_potentiel_plafonne_a_pi_hbar_sur_dt():
    S = paquet_libre(V=lambda x: square_barrier(x, 5, 1.0, xlim=(-50, 50)))
    S.time_step(0.01)
    assert S.V_effectif.max() == pytest.approx(np.pi / 0.01)
    assert S.V_x.max() == VINFTY


def test_transformee_de_fourier_du_paquet():
    S = paquet_libre(a=3.0, x0=-20.0, k0=2.0)
    np.testing.assert_allclose(S.psi_k, gauss_k(S.k, 3.0, -20.0, 2.0), atol=1e-10)


def test_echelon_nul_en_zero():
    np.testing.assert_array_equal(theta([-1, 0, 1]), [0, 0, 1])


def test_tailles_incoherentes_refusees():
    with pytest.raises(ValueError, match="même taille"):
        Schrodinger(np.arange(10.0), np.ones(9), np.zeros(10))
