"""
Tests for geophysics module
"""
import numpy as np

from geoscripts import geophysics


def test_viscosity_profile_uses_strain_rate_and_R(tmp_path, monkeypatch):
    """Test viscosity_profile passes strain_rate and R to creep functions."""
    monkeypatch.chdir(tmp_path)

    # Four layers: upper crust, lower crust, mantle lithosphere, asthenosphere
    kwargs = dict(
        A=[1.1e-28, 1.1e-28, 2.4e-16, 2.4e-16],
        A_df=[1.0e-18, 1.0e-18, 1.5e-18, 1.5e-18],
        n=[4.0, 4.0, 3.5, 3.5],
        d=1e-3,
        m=[0.0, 0.0, 3.0, 3.0],
        E=[223e3, 223e3, 540e3, 540e3],
        E_df=[200e3, 200e3, 335e3, 335e3],
        V=[0.0, 0.0, 14e-6, 14e-6],
        V_df=[0.0, 0.0, 4e-6, 4e-6],
        thicknesses=[20, 20, 60],
        depth=600,
        plot=False,
    )

    custom_sr = 1e-13
    custom_R = 9.0

    # Verify default values match direct calls with defaults
    _, comp_def, disl_def, diff_def, tt_def, p_def = geophysics.viscosity_profile(
        **kwargs
    )

    # Verify custom strain_rate and R affect dislocation, diffusion, and composite
    z, comp, disl, diff, tt, p = geophysics.viscosity_profile(
        **kwargs, strain_rate=custom_sr, R=custom_R
    )

    assert np.allclose(tt, tt_def)
    assert np.allclose(p, p_def)
    assert not np.allclose(disl, disl_def)
    assert not np.allclose(diff, diff_def)
    assert not np.allclose(comp, comp_def)

    # Verify each layer matches direct visc_dislocation / visc_diffusion calls
    boundaries = [0, 20, 40, 100, 601]
    expected_disl = np.concatenate(
        [
            geophysics.visc_dislocation(
                A=kwargs["A"][i],
                n=kwargs["n"][i],
                E=kwargs["E"][i],
                P=p[boundaries[i] : boundaries[i + 1]],
                V=kwargs["V"][i],
                T=tt[boundaries[i] : boundaries[i + 1]],
                strain_rate=custom_sr,
                R=custom_R,
            )
            for i in range(4)
        ]
    )
    expected_diff = np.concatenate(
        [
            geophysics.visc_diffusion(
                A=kwargs["A_df"][i],
                m=kwargs["m"][i],
                d=kwargs["d"],
                E=kwargs["E_df"][i],
                P=p[boundaries[i] : boundaries[i + 1]],
                V=kwargs["V_df"][i],
                T=tt[boundaries[i] : boundaries[i + 1]],
                strain_rate=custom_sr,
                R=custom_R,
            )
            for i in range(4)
        ]
    )
    expected_comp = geophysics.visc_composite(expected_disl, expected_diff)

    assert np.allclose(disl, expected_disl)
    assert np.allclose(diff, expected_diff)
    assert np.allclose(comp, expected_comp)

    # Verify strain_rate alone changes dislocation creep and is forwarded to both
    calls = {"disl": [], "diff": []}
    orig_disl = geophysics.visc_dislocation
    orig_diff = geophysics.visc_diffusion

    def spy_disl(*args, **kw):
        calls["disl"].append((kw.get("strain_rate"), kw.get("R")))
        return orig_disl(*args, **kw)

    def spy_diff(*args, **kw):
        calls["diff"].append((kw.get("strain_rate"), kw.get("R")))
        return orig_diff(*args, **kw)

    monkeypatch.setattr(geophysics, "visc_dislocation", spy_disl)
    monkeypatch.setattr(geophysics, "visc_diffusion", spy_diff)

    _, comp_sr, disl_sr, diff_sr, _, _ = geophysics.viscosity_profile(
        **kwargs, strain_rate=custom_sr
    )
    assert calls["disl"] == [(custom_sr, 8.31451)] * 4
    assert calls["diff"] == [(custom_sr, 8.31451)] * 4
    assert not np.allclose(disl_sr, disl_def)
    assert not np.allclose(comp_sr, comp_def)
    assert np.allclose(diff_sr, diff_def)

    # Verify R alone changes both dislocation and diffusion creep
    calls["disl"].clear()
    calls["diff"].clear()
    _, comp_r, disl_r, diff_r, _, _ = geophysics.viscosity_profile(
        **kwargs, R=custom_R
    )
    assert calls["disl"] == [(1e-15, custom_R)] * 4
    assert calls["diff"] == [(1e-15, custom_R)] * 4
    assert not np.allclose(disl_r, disl_def)
    assert not np.allclose(diff_r, diff_def)
    assert not np.allclose(comp_r, comp_def)
