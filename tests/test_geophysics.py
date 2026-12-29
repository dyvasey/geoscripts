"""Tests for the geophysics module."""
import numpy as np
import pytest

from geoscripts import geophysics as geo


@pytest.mark.parametrize("options", [{}, {"strain_rate": 2e-14}, {"R": 8.0}])
def test_viscosity_profile_matches_creep_functions(options, tmp_path, monkeypatch):
    # geotherm writes its thermal profile to the working directory.
    monkeypatch.chdir(tmp_path)
    # Uniform material properties let us check all four layers in one call.
    dislocation = dict(A=1e-15, n=3, E=1e5, V=1e-6)
    diffusion = dict(A=1e-16, m=3, E=2e5, V=2e-6)
    _, comp, disl, diff, temperature, pressure = geo.viscosity_profile(
        A=[dislocation["A"]] * 4, n=[dislocation["n"]] * 4,
        E=[dislocation["E"]] * 4, V=[dislocation["V"]] * 4,
        A_df=[diffusion["A"]] * 4, m=[diffusion["m"]] * 4,
        E_df=[diffusion["E"]] * 4, V_df=[diffusion["V"]] * 4,
        d=1e-3, plot=False, **options
    )

    expected_disl = geo.visc_dislocation(P=pressure, T=temperature, **dislocation, **options)
    expected_diff = geo.visc_diffusion(P=pressure, T=temperature, d=1e-3, **diffusion, **options)
    np.testing.assert_allclose(disl, expected_disl)
    np.testing.assert_allclose(diff, expected_diff)
    np.testing.assert_allclose(comp, geo.visc_composite(expected_disl, expected_diff))
