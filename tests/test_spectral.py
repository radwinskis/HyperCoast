# SPDX-FileCopyrightText: 2024 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: MIT

"""Tests for spectral library utilities."""

import numpy as np
import xarray as xr

from hypercoast.spectral import (
    SpectralLibrary,
    continuum_remove,
    extract_absorption_features,
    extract_endmembers_supervised,
    extract_endmembers_unsupervised,
    identify_minerals,
    map_absorption_feature,
    match_spectra,
    read_spectral_library,
    spectral_angle,
    spectral_angle_mapper,
    write_spectral_library,
)


def test_spectral_angle_identical_spectra_is_zero():
    """SAM should be zero for identical finite spectra."""
    score = spectral_angle([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])

    assert np.isclose(score, 0.0)


def test_match_spectra_returns_nearest_label():
    """Spectral matching should rank the closest library spectrum first."""
    library = SpectralLibrary(
        wavelengths=np.array([500.0, 600.0, 700.0]),
        spectra={
            "water": np.array([0.02, 0.03, 0.01]),
            "vegetation": np.array([0.04, 0.08, 0.5]),
        },
    )

    matches = match_spectra([0.021, 0.031, 0.011], library)

    assert matches.iloc[0]["label"] == "water"


def test_read_write_spectral_library(tmp_path):
    """CSV spectral libraries should round-trip."""
    path = tmp_path / "library.csv"
    library = SpectralLibrary(
        wavelengths=np.array([500.0, 600.0]),
        spectra={"water": np.array([0.01, 0.02])},
    )

    write_spectral_library(library, path)
    loaded = read_spectral_library(path)

    np.testing.assert_array_equal(loaded.wavelengths, library.wavelengths)
    np.testing.assert_array_equal(loaded.spectra["water"], library.spectra["water"])


def _make_synthetic_cube():
    wvl = np.arange(350.0, 2501.0, 5.0)

    def _gauss(c, d, fwhm):
        s = fwhm / 2.3548200450309493
        return d * np.exp(-0.5 * ((wvl - c) / s) ** 2)

    gypsum = 0.6 - (
        _gauss(1447.0, 0.30, 50.0)
        + _gauss(1749.0, 0.14, 40.0)
        + _gauss(1943.0, 0.45, 60.0)
        + _gauss(2215.0, 0.18, 45.0)
        + _gauss(2421.0, 0.22, 55.0)
    )
    calcite = 0.7 - (
        _gauss(1875.0, 0.05, 30.0)
        + _gauss(1995.0, 0.04, 30.0)
        + _gauss(2340.0, 0.35, 45.0)
    )
    cube = np.zeros((2, 2, len(wvl)), dtype=float)
    cube[0, 0] = gypsum
    cube[0, 1] = gypsum
    cube[1, 0] = calcite
    cube[1, 1] = 0.5 * gypsum + 0.5 * calcite
    return xr.DataArray(
        cube,
        dims=("y", "x", "wavelength"),
        coords={"y": [0, 1], "x": [0, 1], "wavelength": wvl},
    )


def test_continuum_remove_convex_hull_and_dataarray():
    """Convex hull continuum removal should normalize continuum to 1.0 on 1D and cubes."""
    da = _make_synthetic_cube()
    cr_1d = continuum_remove(da.values[0, 0], da.wavelength.values)
    assert np.isclose(np.nanmax(cr_1d), 1.0, atol=1e-6)

    cr_da = continuum_remove(da)
    assert cr_da.dims == da.dims
    assert np.isclose(float(cr_da.max()), 1.0, atol=1e-6)


def test_extract_and_map_absorption_features():
    """Feature extraction and targeted mapping should locate synthetic absorptions."""
    da = _make_synthetic_cube()
    feats = extract_absorption_features(
        da, wavelength_range=(2100.0, 2400.0), max_features=2, sort_by="depth"
    )
    assert "wavelength_1" in feats
    assert np.isclose(float(feats["wavelength_1"].isel(y=1, x=0)), 2340.0, atol=2.0)

    mapped = map_absorption_feature(da, target_wavelength=2340.0, tolerance=15.0)
    assert np.isfinite(float(mapped["depth"].isel(y=1, x=0)))
    assert np.isnan(float(mapped["depth"].isel(y=0, x=0)))


def test_sam_and_endmembers():
    """Vectorized SAM and VCA endmember extraction should run on synthetic cubes."""
    da = _make_synthetic_cube()
    end_sup = extract_endmembers_supervised(da, n_endmembers=2)
    assert len(end_sup.spectra) == 2

    end_unsup = extract_endmembers_unsupervised(da, max_endmembers=4)
    assert 1 <= len(end_unsup.spectra) <= 4

    lib = SpectralLibrary(
        wavelengths=da.wavelength.values,
        spectra={"gypsum": da.values[0, 0], "calcite": da.values[1, 0]},
    )
    sam = spectral_angle_mapper(da, lib)
    assert int(sam["classified"].isel(y=0, x=0)) == 0
    assert int(sam["classified"].isel(y=1, x=0)) == 1


def test_identify_minerals_output_modes():
    """identify_minerals should support dominant, ranked, and per_mineral modes."""
    da = _make_synthetic_cube()
    dom = identify_minerals(
        da,
        output_mode="dominant",
        include_minerals=["Gypsum", "Calcite"],
        min_ref_coverage=0.3,
    )
    inv_map = {v: k for k, v in dom.attrs["mineral_map"].items()}
    assert inv_map[int(dom["mineral_id"].isel(y=1, x=0))] == "Calcite"

    ranked = identify_minerals(
        da,
        output_mode="ranked",
        n_ranked=2,
        include_minerals=["Gypsum", "Calcite"],
        min_ref_coverage=0.3,
    )
    assert "mineral_id_2" in ranked

    per_min = identify_minerals(
        da,
        output_mode="per_mineral",
        value_type="binary",
        target_minerals=["Gypsum", "Calcite"],
        min_ref_coverage=0.3,
    )
    assert float(per_min["Calcite"].isel(y=1, x=0)) == 1.0
