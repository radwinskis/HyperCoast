# SPDX-FileCopyrightText: 2024 Qiusheng Wu <giswqs@gmail.com>
#
# SPDX-License-Identifier: MIT

"""Spectral library, absorption feature, endmember, and mineral mapping utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

if TYPE_CHECKING:
    import xarray as xr


@dataclass
class SpectralLibrary:
    """Represent a named spectral library.

    Args:
        wavelengths: Wavelength values.
        spectra: Mapping of class names to spectral vectors.
    """

    wavelengths: np.ndarray
    spectra: Dict[str, np.ndarray]

    def to_dataframe(self) -> pd.DataFrame:
        """Return the library as a DataFrame.

        Returns:
            pd.DataFrame: Spectral library table.
        """
        data = {"wavelength": self.wavelengths}
        data.update(self.spectra)
        return pd.DataFrame(data)


def read_spectral_library(path: str | Path) -> SpectralLibrary:
    """Read a CSV spectral library.

    Args:
        path: CSV path with a ``wavelength`` column and one column per class.

    Returns:
        SpectralLibrary: Loaded spectral library.
    """
    df = pd.read_csv(path)
    if "wavelength" not in df.columns:
        raise ValueError("Spectral library CSV must contain a wavelength column.")
    spectra = {
        column: df[column].to_numpy(dtype=float)
        for column in df.columns
        if column != "wavelength"
    }
    return SpectralLibrary(df["wavelength"].to_numpy(dtype=float), spectra)


def write_spectral_library(library: SpectralLibrary, path: str | Path) -> str:
    """Write a spectral library to CSV.

    Args:
        library: Spectral library.
        path: Output CSV path.

    Returns:
        str: Output path.
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    library.to_dataframe().to_csv(output, index=False)
    return str(output)


def spectral_angle(spectrum: Sequence[float], reference: Sequence[float]) -> float:
    """Calculate spectral angle mapper distance in radians.

    References:
        Kruse, F. A., et al. (1993). The spectral image processing system (SIPS):
        Interactive visualization and analysis of imaging spectrometer data.
        Remote Sensing of Environment, 44(2-3), 145-163.

    Args:
        spectrum: Input spectral vector.
        reference: Reference spectral vector.

    Returns:
        float: Spectral angle in radians.
    """
    a, b = _paired_arrays(spectrum, reference)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return float("nan")
    cosine = np.clip(float(np.dot(a, b) / denominator), -1.0, 1.0)
    return float(np.arccos(cosine))


def spectral_information_divergence(
    spectrum: Sequence[float],
    reference: Sequence[float],
    eps: float = 1e-12,
) -> float:
    """Calculate spectral information divergence.

    Args:
        spectrum: Input spectral vector.
        reference: Reference spectral vector.
        eps: Small positive value for numerical stability.

    Returns:
        float: Spectral information divergence.
    """
    a, b = _paired_arrays(spectrum, reference)
    a = np.maximum(a, 0) + eps
    b = np.maximum(b, 0) + eps
    p = a / np.sum(a)
    q = b / np.sum(b)
    return float(np.sum(p * np.log(p / q)) + np.sum(q * np.log(q / p)))


def _is_xarray_dataarray(obj: Any) -> bool:
    """Check whether an object is an xarray DataArray without requiring xarray."""
    return type(obj).__name__ == "DataArray" and hasattr(obj, "dims")


def _resolve_spectral_axis(
    data: Any,
    wavelengths: Optional[Sequence[float]],
    spectral_dim: Optional[str],
) -> Tuple[np.ndarray, str, List[str], Dict[str, Any]]:
    """Extract (n_pixels, n_bands) array, wavelengths, spatial dims, and coords."""
    if spectral_dim is None:
        for candidate in ("wavelength", "wavelengths", "band", "bands"):
            if candidate in data.dims:
                spectral_dim = candidate
                break
        if spectral_dim is None:
            spectral_dim = str(data.dims[0])

    spatial_dims = [str(d) for d in data.dims if d != spectral_dim]
    transposed = data.transpose(*spatial_dims, spectral_dim)
    arr = np.asarray(transposed.values, dtype=float)

    if wavelengths is not None:
        wvl = np.asarray(wavelengths, dtype=float)
    elif spectral_dim in data.coords:
        wvl = np.asarray(data.coords[spectral_dim].values, dtype=float)
    else:
        wvl = np.arange(arr.shape[-1], dtype=float)

    coords = {d: data.coords[d] for d in spatial_dims if d in data.coords}
    return arr, wvl, spatial_dims, coords


def _upper_convex_hull(
    wavelengths: np.ndarray, reflectance: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute upper convex hull vertices using Andrew's monotone chain."""
    n = len(wavelengths)
    if n <= 2:
        return wavelengths.copy(), reflectance.copy()

    hull: List[int] = []
    for i in range(n):
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            cross = (wavelengths[i2] - wavelengths[i1]) * (
                reflectance[i] - reflectance[i1]
            ) - (reflectance[i2] - reflectance[i1]) * (
                wavelengths[i] - wavelengths[i1]
            )
            if cross >= 0.0:
                hull.pop()
            else:
                break
        hull.append(i)

    idx = np.asarray(hull, dtype=int)
    return wavelengths[idx], reflectance[idx]


def _continuum_remove_1d(
    y: np.ndarray, x: np.ndarray, method: str = "convex_hull"
) -> np.ndarray:
    """Apply continuum removal to a single 1D spectrum."""
    finite = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(finite) < 2:
        return np.full_like(y, np.nan, dtype=float)

    xf = x[finite]
    yf = y[finite]
    order = np.argsort(xf)
    xs = xf[order]
    ys = yf[order]

    if method == "convex_hull":
        hx, hy = _upper_convex_hull(xs, ys)
        cont = np.interp(x[finite], hx, hy)
    elif method == "linear":
        cont = np.interp(x[finite], [xs[0], xs[-1]], [ys[0], ys[-1]])
    else:
        raise ValueError("method must be 'convex_hull' or 'linear'.")

    out = np.full_like(y, np.nan, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[finite] = np.where(cont > 0, y[finite] / cont, np.nan)
    return out


def continuum_remove(
    spectrum: Sequence[float] | "xr.DataArray",
    wavelengths: Optional[Sequence[float]] = None,
    method: str = "convex_hull",
    spectral_dim: Optional[str] = None,
) -> np.ndarray | "xr.DataArray":
    """Apply continuum removal to a 1D spectrum or xarray DataArray raster.

    Implements upper convex hull continuum removal (Clark & Roush, 1984) or
    a linear baseline between endpoints.

    References:
        Clark, R. N., & Roush, T. L. (1984). Reflectance spectroscopy:
        Quantitative analysis techniques for remote sensing applications.
        Journal of Geophysical Research, 89(B7), 6329-6340.

    Args:
        spectrum: Input 1D spectral vector or 2D/3D xarray DataArray.
        wavelengths: Optional wavelength values. Inferred from DataArray
            coordinates when omitted.
        method: Continuum method, ``"convex_hull"`` (default) or ``"linear"``.
        spectral_dim: Spectral dimension name when ``spectrum`` is a DataArray.

    Returns:
        np.ndarray | xr.DataArray: Continuum-removed reflectance values.
    """
    if _is_xarray_dataarray(spectrum):
        import xarray as xr

        arr, wvl, spatial_dims, coords = _resolve_spectral_axis(
            spectrum, wavelengths, spectral_dim
        )
        flat = arr.reshape(-1, arr.shape[-1])
        cr_flat = np.vstack(
            [_continuum_remove_1d(row, wvl, method=method) for row in flat]
        )
        cr_arr = cr_flat.reshape(arr.shape)
        wvl_dim = (
            spectral_dim
            if spectral_dim is not None
            else [d for d in spectrum.dims if d not in spatial_dims][0]
        )
        all_coords = dict(coords)
        if wvl_dim in spectrum.coords:
            all_coords[wvl_dim] = spectrum.coords[wvl_dim]
        out = xr.DataArray(
            cr_arr,
            dims=[*spatial_dims, wvl_dim],
            coords=all_coords,
            attrs=dict(spectrum.attrs),
        )
        return out.transpose(*spectrum.dims)

    y = np.asarray(spectrum, dtype=float)
    x = np.arange(y.size, dtype=float) if wavelengths is None else np.asarray(wavelengths, dtype=float)
    return _continuum_remove_1d(y, x, method=method)


def derivative_spectrum(
    spectrum: Sequence[float],
    wavelengths: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Calculate a first derivative spectrum.

    Args:
        spectrum: Input spectral vector.
        wavelengths: Optional wavelength values.

    Returns:
        np.ndarray: First derivative values.
    """
    y = np.asarray(spectrum, dtype=float)
    if wavelengths is None:
        return np.gradient(y)
    return np.gradient(y, np.asarray(wavelengths, dtype=float))


def match_spectra(
    spectra: Sequence[float] | Iterable[Sequence[float]],
    library: SpectralLibrary,
    method: str = "sam",
    top_k: int = 1,
) -> pd.DataFrame:
    """Match one or more spectra against a spectral library.

    Args:
        spectra: One spectrum or an iterable of spectra.
        library: Spectral library.
        method: Matching method, ``"sam"`` or ``"sid"``.
        top_k: Number of matches to return per input spectrum.

    Returns:
        pd.DataFrame: Match table with ``spectrum``, ``label``, and ``score``.
    """
    matrix = np.asarray(spectra, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[np.newaxis, :]
    if method.lower() == "sam":
        scorer = spectral_angle
    else:
        scorer = spectral_information_divergence
    rows: List[Dict[str, float | int | str]] = []
    for index, spectrum in enumerate(matrix):
        scores = [
            (label, scorer(spectrum, reference))
            for label, reference in library.spectra.items()
        ]
        scores.sort(key=lambda item: item[1])
        for label, score in scores[:top_k]:
            rows.append({"spectrum": index, "label": label, "score": score})
    return pd.DataFrame(rows)


def _parabolic_minimum(
    x: np.ndarray, y: np.ndarray, idx: int
) -> Tuple[float, float]:
    """Refine discrete absorption minimum with 3-point quadratic interpolation."""
    if idx <= 0 or idx >= len(x) - 1:
        return float(x[idx]), float(y[idx])
    xs = x[idx - 1 : idx + 2]
    ys = y[idx - 1 : idx + 2]
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        return float(x[idx]), float(y[idx])
    dx = xs - xs[1]
    a, b, c = np.polyfit(dx, ys, 2)
    if a <= 1e-12:
        return float(x[idx]), float(y[idx])
    x_rel = -b / (2.0 * a)
    if x_rel < dx[0] or x_rel > dx[2]:
        return float(x[idx]), float(y[idx])
    return float(xs[1] + x_rel), float(a * x_rel**2 + b * x_rel + c)


def _half_max_crossings(
    x_seg: np.ndarray, depth_seg: np.ndarray, min_pos: int, half_depth: float
) -> Tuple[float, float]:
    """Compute left and right wavelengths at half maximum absorption depth."""
    x_left = float(x_seg[0])
    for j in range(min_pos, 0, -1):
        d1, d0 = depth_seg[j], depth_seg[j - 1]
        if d1 >= half_depth >= d0:
            denom = d1 - d0
            frac = (half_depth - d0) / denom if abs(denom) > 1e-12 else 0.5
            x_left = float(x_seg[j - 1] + frac * (x_seg[j] - x_seg[j - 1]))
            break

    x_right = float(x_seg[-1])
    for j in range(min_pos, len(depth_seg) - 1):
        d0, d1 = depth_seg[j], depth_seg[j + 1]
        if d0 >= half_depth >= d1:
            denom = d0 - d1
            frac = (d0 - half_depth) / denom if abs(denom) > 1e-12 else 0.5
            x_right = float(x_seg[j] + frac * (x_seg[j + 1] - x_seg[j]))
            break

    return x_left, x_right


def _extract_features_1d(
    wavelengths: np.ndarray,
    reflectance: np.ndarray,
    continuum_removed: bool = False,
    wavelength_range: Optional[Tuple[float, float]] = None,
    min_depth: float = 0.005,
    min_prominence: float = 0.002,
    min_distance_nm: float = 10.0,
    min_width_nm: float = 4.0,
) -> pd.DataFrame:
    """Detect and parameterize absorption features in a single 1D spectrum."""
    cols = [
        "wavelength",
        "depth",
        "prominence",
        "fwhm",
        "asymmetry",
        "area",
        "left_shoulder",
        "right_shoulder",
        "width_full",
    ]
    valid = np.isfinite(wavelengths) & np.isfinite(reflectance)
    if np.count_nonzero(valid) < 5:
        return pd.DataFrame(columns=cols)

    wv = wavelengths[valid]
    yv = reflectance[valid]
    order = np.argsort(wv)
    wv, yv = wv[order], yv[order]

    if not continuum_removed:
        yv = _continuum_remove_1d(yv, wv, method="convex_hull")

    d_wvl = max(float(np.median(np.diff(wv))), 1e-6)
    distance_pts = max(1, int(round(min_distance_nm / d_wvl)))
    width_pts = max(1, min_width_nm / d_wvl)

    peaks, props = find_peaks(
        -yv, prominence=min_prominence, distance=distance_pts, width=width_pts
    )
    records = []
    for k, idx in enumerate(peaks):
        lb = int(props["left_bases"][k])
        rb = int(props["right_bases"][k])
        prom = float(props["prominences"][k])
        w_min, y_min = _parabolic_minimum(wv, yv, idx)

        if wavelength_range is not None and not (
            wavelength_range[0] <= w_min <= wavelength_range[1]
        ):
            continue

        depth = max(0.0, 1.0 - y_min)
        if depth < min_depth:
            continue

        x_seg = wv[lb : rb + 1]
        depth_seg = np.clip(1.0 - yv[lb : rb + 1], 0.0, None)
        min_pos = idx - lb
        xl, xr = _half_max_crossings(x_seg, depth_seg, min_pos, 0.5 * depth)
        fwhm = max(0.0, xr - xl)
        total_area = float(np.trapezoid(depth_seg, x_seg))
        area_left = float(np.trapezoid(depth_seg[: min_pos + 1], x_seg[: min_pos + 1]))
        area_right = float(np.trapezoid(depth_seg[min_pos:], x_seg[min_pos:]))
        denom = area_left + area_right
        asym = (area_right - area_left) / denom if denom > 1e-12 else 0.0

        records.append(
            {
                "wavelength": w_min,
                "depth": float(depth),
                "prominence": prom,
                "fwhm": float(fwhm),
                "asymmetry": float(asym),
                "area": total_area,
                "left_shoulder": float(wv[lb]),
                "right_shoulder": float(wv[rb]),
                "width_full": float(wv[rb] - wv[lb]),
            }
        )
    return pd.DataFrame(records, columns=cols)


def extract_absorption_features(
    data: Sequence[float] | "xr.DataArray",
    wavelengths: Optional[Sequence[float]] = None,
    continuum_removed: bool = False,
    wavelength_range: Optional[Tuple[float, float]] = None,
    max_features: int = 3,
    sort_by: str = "depth",
    min_depth: float = 0.005,
    min_prominence: float = 0.002,
    min_distance_nm: float = 10.0,
    min_width_nm: float = 4.0,
    spectral_dim: Optional[str] = None,
) -> pd.DataFrame | "xr.Dataset":
    """Extract absorption features from a 1D spectrum or xarray DataArray raster.

    Adapted from RSAbs (Radwin et al.). Refines discrete minima via 3-point
    parabolic interpolation (Rodger et al., 2012) and measures continuum-removed
    depth, FWHM, integrated area, and normalized area asymmetry (van der Meer,
    2004).

    References:
        Clark, R. N., & Roush, T. L. (1984). Reflectance spectroscopy:
        Quantitative analysis techniques for remote sensing applications.
        Journal of Geophysical Research, 89(B7), 6329-6340.

        Rodger, A., Laukamp, C., Haest, M., & Cudahy, T. (2012). A simple
        quadratic method of absorption feature wavelength estimation in
        continuum removed spectra. Remote Sensing of Environment, 118, 273-283.

        van der Meer, F. (2004). Analysis of spectral absorption features in
        hyperspectral imagery. Int. J. Appl. Earth Obs. Geoinf., 5(1), 55-68.

    Args:
        data: Input 1D spectral vector or 2D/3D xarray DataArray raster.
        wavelengths: Optional wavelength values (nm). Inferred from DataArray
            coordinates when omitted.
        continuum_removed: Whether ``data`` is already continuum-removed.
        wavelength_range: Optional ``(min_nm, max_nm)`` window restricting which
            features are retained.
        max_features: Maximum number of features per pixel stored in raster
            output bands (``wavelength_1``, ``depth_1``, ``fwhm_1``, ...).
        sort_by: Ordering for per-pixel features, ``"depth"`` (deepest first)
            or ``"wavelength"`` (shortest to longest).
        min_depth: Minimum continuum-removed absorption depth (0 to 1).
        min_prominence: Minimum peak prominence passed to ``find_peaks``.
        min_distance_nm: Minimum separation between adjacent minima in nm.
        min_width_nm: Minimum peak width in nm.
        spectral_dim: Spectral dimension name when ``data`` is a DataArray.

    Returns:
        pd.DataFrame | xr.Dataset: Feature table for 1D input, or an xarray
        Dataset with ``wavelength_k``, ``depth_k``, and ``fwhm_k`` variables.
    """
    if sort_by not in {"depth", "wavelength"}:
        raise ValueError("sort_by must be 'depth' or 'wavelength'.")

    if not _is_xarray_dataarray(data):
        y = np.asarray(data, dtype=float)
        x = np.arange(y.size, dtype=float) if wavelengths is None else np.asarray(wavelengths, dtype=float)
        df = _extract_features_1d(
            x,
            y,
            continuum_removed=continuum_removed,
            wavelength_range=wavelength_range,
            min_depth=min_depth,
            min_prominence=min_prominence,
            min_distance_nm=min_distance_nm,
            min_width_nm=min_width_nm,
        )
        if not df.empty:
            asc = sort_by == "wavelength"
            df = df.sort_values(sort_by, ascending=asc).reset_index(drop=True)
        return df

    import xarray as xr

    arr, wvl, spatial_dims, coords = _resolve_spectral_axis(
        data, wavelengths, spectral_dim
    )
    spatial_shape = arr.shape[:-1]
    flat = arr.reshape(-1, arr.shape[-1])
    n_pix = flat.shape[0]

    wvl_out = np.full((n_pix, max_features), np.nan, dtype=float)
    dep_out = np.full((n_pix, max_features), np.nan, dtype=float)
    fwhm_out = np.full((n_pix, max_features), np.nan, dtype=float)

    asc = sort_by == "wavelength"
    for i in range(n_pix):
        df = _extract_features_1d(
            wvl,
            flat[i],
            continuum_removed=continuum_removed,
            wavelength_range=wavelength_range,
            min_depth=min_depth,
            min_prominence=min_prominence,
            min_distance_nm=min_distance_nm,
            min_width_nm=min_width_nm,
        )
        if df.empty:
            continue
        df = df.sort_values(sort_by, ascending=asc).head(max_features)
        k = len(df)
        wvl_out[i, :k] = df["wavelength"].to_numpy()
        dep_out[i, :k] = df["depth"].to_numpy()
        fwhm_out[i, :k] = df["fwhm"].to_numpy()

    data_vars = {}
    for k in range(max_features):
        data_vars[f"wavelength_{k + 1}"] = (
            spatial_dims,
            wvl_out[:, k].reshape(spatial_shape),
        )
        data_vars[f"depth_{k + 1}"] = (
            spatial_dims,
            dep_out[:, k].reshape(spatial_shape),
        )
        data_vars[f"fwhm_{k + 1}"] = (
            spatial_dims,
            fwhm_out[:, k].reshape(spatial_shape),
        )
    return xr.Dataset(data_vars, coords=coords)


def map_absorption_feature(
    data: Sequence[float] | "xr.DataArray",
    target_wavelength: float,
    tolerance: float = 15.0,
    wavelengths: Optional[Sequence[float]] = None,
    continuum_removed: bool = False,
    min_depth: float = 0.01,
    select_by: str = "depth",
    spectral_dim: Optional[str] = None,
) -> Dict[str, float] | "xr.Dataset":
    """Map pixels containing an absorption feature near a target wavelength.

    Searches for absorption minima within ``target_wavelength +/- tolerance``
    and records the wavelength, continuum-removed depth, and FWHM.

    Args:
        data: Input 1D spectral vector or 2D/3D xarray DataArray raster.
        target_wavelength: Target absorption center wavelength (nm).
        tolerance: Half-width search window (nm) around ``target_wavelength``.
        wavelengths: Optional wavelength values (nm).
        continuum_removed: Whether ``data`` is already continuum-removed.
        min_depth: Minimum absorption depth (0 to 1) required for detection.
        select_by: Tie-breaker if multiple features fall in the window,
            ``"depth"`` (deepest) or ``"proximity"`` (closest to target).
        spectral_dim: Spectral dimension name when ``data`` is a DataArray.

    Returns:
        dict | xr.Dataset: Dict for 1D input, or Dataset with ``wavelength``,
        ``depth``, and ``fwhm`` bands (``NaN`` where no feature is detected).
    """
    window = (float(target_wavelength) - float(tolerance), float(target_wavelength) + float(tolerance))
    if not _is_xarray_dataarray(data):
        df = extract_absorption_features(
            data,
            wavelengths=wavelengths,
            continuum_removed=continuum_removed,
            wavelength_range=window,
            min_depth=min_depth,
        )
        if df.empty:
            return {"wavelength": float("nan"), "depth": float("nan"), "fwhm": float("nan")}
        if select_by == "proximity":
            idx = (df["wavelength"] - target_wavelength).abs().idxmin()
        else:
            idx = df["depth"].idxmax()
        row = df.loc[idx]
        return {
            "wavelength": float(row["wavelength"]),
            "depth": float(row["depth"]),
            "fwhm": float(row["fwhm"]),
        }

    import xarray as xr

    arr, wvl, spatial_dims, coords = _resolve_spectral_axis(
        data, wavelengths, spectral_dim
    )
    spatial_shape = arr.shape[:-1]
    flat = arr.reshape(-1, arr.shape[-1])
    n_pix = flat.shape[0]

    w_out = np.full(n_pix, np.nan, dtype=float)
    d_out = np.full(n_pix, np.nan, dtype=float)
    f_out = np.full(n_pix, np.nan, dtype=float)

    for i in range(n_pix):
        df = _extract_features_1d(
            wvl,
            flat[i],
            continuum_removed=continuum_removed,
            wavelength_range=window,
            min_depth=min_depth,
        )
        if df.empty:
            continue
        if select_by == "proximity":
            idx = (df["wavelength"] - target_wavelength).abs().idxmin()
        else:
            idx = df["depth"].idxmax()
        row = df.loc[idx]
        w_out[i] = float(row["wavelength"])
        d_out[i] = float(row["depth"])
        f_out[i] = float(row["fwhm"])

    return xr.Dataset(
        {
            "wavelength": (spatial_dims, w_out.reshape(spatial_shape)),
            "depth": (spatial_dims, d_out.reshape(spatial_shape)),
            "fwhm": (spatial_dims, f_out.reshape(spatial_shape)),
        },
        coords=coords,
    )


def spectral_angle_mapper(
    data: "xr.DataArray",
    reference: SpectralLibrary | Dict[str, Sequence[float]] | Sequence[float],
    class_names: Optional[Sequence[str]] = None,
    spectral_dim: Optional[str] = None,
) -> "xr.Dataset":
    """Apply vectorized Spectral Angle Mapper (SAM) to an xarray DataArray raster.

    References:
        Kruse, F. A., et al. (1993). The spectral image processing system (SIPS):
        Interactive visualization and analysis of imaging spectrometer data.
        Remote Sensing of Environment, 44(2-3), 145-163.

    Args:
        data: Input 2D/3D xarray DataArray raster.
        reference: Reference spectra as a :class:`SpectralLibrary`, a mapping of
            class names to spectral vectors, a 1D vector, or a 2D array of shape
            ``(n_classes, n_bands)``.
        class_names: Optional class labels when ``reference`` is an array.
        spectral_dim: Spectral dimension name when ``data`` is a DataArray.

    Returns:
        xr.Dataset: Dataset with ``angles`` (radians per class), ``min_angle``,
        and integer ``classified`` index (``-1`` for invalid pixels).
    """
    import xarray as xr

    if isinstance(reference, SpectralLibrary):
        names = list(reference.spectra.keys())
        ref_mat = np.vstack([np.asarray(v, dtype=float) for v in reference.spectra.values()])
    elif isinstance(reference, dict):
        names = list(reference.keys())
        ref_mat = np.vstack([np.asarray(v, dtype=float) for v in reference.values()])
    else:
        ref_arr = np.asarray(reference, dtype=float)
        if ref_arr.ndim == 1:
            ref_mat = ref_arr[np.newaxis, :]
        elif ref_arr.ndim == 2:
            ref_mat = ref_arr
        else:
            raise ValueError("reference array must be 1D or 2D.")
        names = (
            list(class_names)
            if class_names is not None
            else [f"class_{i}" for i in range(ref_mat.shape[0])]
        )

    arr, _, spatial_dims, coords = _resolve_spectral_axis(data, None, spectral_dim)
    if arr.shape[-1] != ref_mat.shape[1]:
        raise ValueError(
            f"Band count mismatch: data has {arr.shape[-1]} bands, "
            f"reference has {ref_mat.shape[1]}."
        )

    spatial_shape = arr.shape[:-1]
    pix = arr.reshape(-1, arr.shape[-1])
    valid_bands = np.all(np.isfinite(ref_mat), axis=0)
    pix_v = pix[:, valid_bands]
    ref_v = ref_mat[:, valid_bands]

    valid_pix = np.all(np.isfinite(pix_v), axis=1)
    angles = np.full((pix.shape[0], ref_v.shape[0]), np.nan, dtype=float)

    if np.any(valid_pix):
        p_norm = np.linalg.norm(pix_v[valid_pix], axis=1, keepdims=True)
        r_norm = np.linalg.norm(ref_v, axis=1, keepdims=True).T
        denom = p_norm * r_norm
        dots = pix_v[valid_pix] @ ref_v.T
        with np.errstate(divide="ignore", invalid="ignore"):
            cos = np.where(denom > 0, np.clip(dots / denom, -1.0, 1.0), np.nan)
        angles[valid_pix] = np.arccos(cos)

    min_angle = np.full(pix.shape[0], np.nan, dtype=float)
    classified = np.full(pix.shape[0], -1, dtype=np.int32)
    if np.any(valid_pix):
        min_angle[valid_pix] = np.nanmin(angles[valid_pix], axis=1)
        classified[valid_pix] = np.nanargmin(angles[valid_pix], axis=1).astype(np.int32)

    all_coords = dict(coords)
    all_coords["class"] = names
    return xr.Dataset(
        {
            "angles": ([*spatial_dims, "class"], angles.reshape(*spatial_shape, len(names))),
            "min_angle": (spatial_dims, min_angle.reshape(spatial_shape)),
            "classified": (spatial_dims, classified.reshape(spatial_shape)),
        },
        coords=all_coords,
        attrs={"class_names": names},
    )


def _vca(
    Y: np.ndarray, n_endmembers: int, rng: np.random.Generator
) -> np.ndarray:
    """Vertex Component Analysis (Nascimento & Dias, 2005) on (n_bands, n_pixels)."""
    L, N = Y.shape
    p = min(int(n_endmembers), L, N)
    if p <= 0:
        raise ValueError("n_endmembers must be positive.")
    if p == 1:
        mean_vec = np.mean(Y, axis=1, keepdims=True)
        idx0 = int(np.argmin(np.linalg.norm(Y - mean_vec, axis=0)))
        return Y[:, [idx0]]

    y_mean = np.mean(Y, axis=1, keepdims=True)
    Y_centered = Y - y_mean
    # SVD projection onto p-1 dimensional subspace; stacking ones gives shape (p, N)
    U, _, _ = np.linalg.svd(Y_centered @ Y_centered.T / max(N, 1), full_matrices=False)
    Ud = U[:, : p - 1]
    x_p = Ud.T @ Y_centered

    c = np.linalg.norm(x_p, axis=0)
    proj = x_p / max(float(np.percentile(c, 99)), 1e-12)
    y_proj = np.vstack([proj, np.ones((1, N))])

    A = np.zeros((p, p), dtype=float)
    A[-1, 0] = 1.0
    indices = np.zeros(p, dtype=int)
    for i in range(p):
        w = rng.normal(size=(p, 1))
        f = w - A @ np.linalg.pinv(A) @ w
        norm_f = np.linalg.norm(f)
        if norm_f > 1e-12:
            f = f / norm_f
        v = np.abs((f.T @ y_proj).ravel())
        indices[i] = int(np.argmax(v))
        A[:, i] = y_proj[:, indices[i]]

    return Y[:, indices]


def _estimate_endmembers_hysime(Y: np.ndarray, max_endmembers: int) -> int:
    """Estimate intrinsic signal subspace dimension via HySime-style noise whitening."""
    L, N = Y.shape
    if L < 4 or N < 4:
        return 1
    # Estimate per-band noise by linear regression on neighboring bands (Roger & Arnold, 1996)
    Ry = (Y @ Y.T) / N
    noise_vars = np.zeros(L, dtype=float)
    for i in range(L):
        nbrs = [j for j in (i - 1, i + 1) if 0 <= j < L]
        Z = Y[nbrs, :]
        beta = np.linalg.lstsq(Z.T, Y[i, :], rcond=None)[0]
        resid = Y[i, :] - beta @ Z
        noise_vars[i] = max(float(np.mean(resid**2)), 1e-12)

    Rn = np.diag(noise_vars)
    Rx = Ry - Rn
    eigvals, _ = np.linalg.eigh(Rx)
    eigvals = eigvals[::-1]
    # Count eigenvalues exceeding 2x mean noise variance
    threshold = 2.0 * float(np.median(noise_vars))
    est = int(np.sum(eigvals > threshold))
    return int(np.clip(est, 1, min(max_endmembers, L, N)))


def extract_endmembers_supervised(
    data: "xr.DataArray",
    n_endmembers: int,
    wavelengths: Optional[Sequence[float]] = None,
    spectral_dim: Optional[str] = None,
    random_state: Optional[int] = 42,
) -> SpectralLibrary:
    """Extract a fixed number of endmember spectra using Vertex Component Analysis.

    References:
        Nascimento, J. M. P., & Dias, J. M. B. (2005). Vertex component analysis:
        A fast algorithm to unmix hyperspectral data. IEEE Transactions on
        Geoscience and Remote Sensing, 43(4), 898-910.

    Args:
        data: Input 2D/3D xarray DataArray raster.
        n_endmembers: Number of endmembers to extract.
        wavelengths: Optional wavelength values (nm).
        spectral_dim: Spectral dimension name when ``data`` is a DataArray.
        random_state: Optional random seed for reproducibility.

    Returns:
        SpectralLibrary: Extracted endmember spectra (``endmember_1``, ...).
    """
    arr, wvl, _, _ = _resolve_spectral_axis(data, wavelengths, spectral_dim)
    pix = arr.reshape(-1, arr.shape[-1])
    valid = np.all(np.isfinite(pix), axis=1)
    if not np.any(valid):
        raise ValueError("No finite pixels available for endmember extraction.")

    Y = pix[valid].T
    rng = np.random.default_rng(random_state)
    end_mat = _vca(Y, n_endmembers, rng)
    spectra = {f"endmember_{i + 1}": end_mat[:, i] for i in range(end_mat.shape[1])}
    return SpectralLibrary(wavelengths=wvl, spectra=spectra)


def extract_endmembers_unsupervised(
    data: "xr.DataArray",
    max_endmembers: int = 15,
    wavelengths: Optional[Sequence[float]] = None,
    spectral_dim: Optional[str] = None,
    random_state: Optional[int] = 42,
) -> SpectralLibrary:
    """Automatically estimate the number of endmembers and extract them with VCA.

    Uses noise-whitened signal subspace estimation (Bioucas-Dias & Nascimento,
    2008) to determine the intrinsic number of endmembers, then applies VCA
    (Nascimento & Dias, 2005).

    References:
        Bioucas-Dias, J. M., & Nascimento, J. M. P. (2008). Hyperspectral
        subspace identification. IEEE Transactions on Geoscience and Remote
        Sensing, 46(8), 2435-2445.

    Args:
        data: Input 2D/3D xarray DataArray raster.
        max_endmembers: Upper bound on the estimated number of endmembers.
        wavelengths: Optional wavelength values (nm).
        spectral_dim: Spectral dimension name when ``data`` is a DataArray.
        random_state: Optional random seed for reproducibility.

    Returns:
        SpectralLibrary: Extracted endmember spectra (``endmember_1``, ...).
    """
    arr, wvl, _, _ = _resolve_spectral_axis(data, wavelengths, spectral_dim)
    pix = arr.reshape(-1, arr.shape[-1])
    valid = np.all(np.isfinite(pix), axis=1)
    if not np.any(valid):
        raise ValueError("No finite pixels available for endmember extraction.")

    Y = pix[valid].T
    n_est = _estimate_endmembers_hysime(Y, max_endmembers=max_endmembers)
    rng = np.random.default_rng(random_state)
    end_mat = _vca(Y, n_est, rng)
    spectra = {f"endmember_{i + 1}": end_mat[:, i] for i in range(end_mat.shape[1])}
    return SpectralLibrary(wavelengths=wvl, spectra=spectra)


def identify_minerals(
    data: "xr.DataArray",
    wavelengths: Optional[Sequence[float]] = None,
    continuum_removed: bool = False,
    output_mode: str = "dominant",
    value_type: str = "score",
    n_ranked: int = 3,
    target_minerals: Optional[Sequence[str]] = None,
    environment: Optional[str] = None,
    include_minerals: Optional[Sequence[str]] = None,
    exclude_minerals: Optional[Sequence[str]] = None,
    mode: str = "mixture",
    min_score: float = 0.25,
    min_feature_depth: float = 0.005,
    min_ref_coverage: float = 0.5,
    require_top_diagnostic: bool = True,
    spectral_dim: Optional[str] = None,
) -> "xr.Dataset":
    """Identify minerals per pixel against the embedded USGS splib07a lookup table.

    Powered by ``RSAbs`` (Radwin et al.). Requires ``rsabs`` to be installed
    (``pip install rsabs`` or ``conda install -c conda-forge rsabs``).

    Args:
        data: Input 2D/3D xarray DataArray raster.
        wavelengths: Optional wavelength values (nm).
        continuum_removed: Whether ``data`` is already continuum-removed.
        output_mode: Output raster layout:
            ``"dominant"`` returns ``mineral_id`` and ``score`` for the top match;
            ``"ranked"`` returns ``n_ranked`` pairs (``mineral_id_k``, ``score_k``),
            repeating the top match when fewer than ``n_ranked`` minerals match;
            ``"per_mineral"`` returns one band per detected (or ``target_minerals``)
            mineral.
        value_type: ``"score"`` (0 to 1 match score) or ``"binary"`` (0 or 1
            presence/absence mask).
        n_ranked: Number of ranked mineral layers when ``output_mode="ranked"``.
        target_minerals: Optional list of mineral names to restrict output bands
            when ``output_mode="per_mineral"``.
        environment: Optional RSAbs geological environment preset (e.g.
            ``"evaporite_playa"``, ``"hydrothermal_alteration"``).
        include_minerals: Optional whitelist of mineral names.
        exclude_minerals: Optional blacklist of mineral names.
        mode: RSAbs matching mode, ``"mixture"`` or ``"pure"``.
        min_score: Minimum match score (0 to 1).
        min_feature_depth: Minimum observed absorption depth (0 to 1).
        min_ref_coverage: Minimum fraction (0 to 1) of reference features
            that must be matched (suite-completeness check).
        require_top_diagnostic: If True, requires the #1 diagnostic band
            (and >= 2 of top 3 for >= 3-band minerals) to be present.
        spectral_dim: Spectral dimension name when ``data`` is a DataArray.

    Returns:
        xr.Dataset: Mapped mineral identification bands with ``attrs["mineral_map"]``.
    """
    try:
        import RSAbs
    except ImportError as exc:
        raise ImportError(
            "identify_minerals requires the 'rsabs' package. "
            "Install it via 'pip install rsabs' or 'conda install -c conda-forge rsabs'."
        ) from exc

    if output_mode not in {"dominant", "ranked", "per_mineral"}:
        raise ValueError("output_mode must be 'dominant', 'ranked', or 'per_mineral'.")
    if value_type not in {"score", "binary"}:
        raise ValueError("value_type must be 'score' or 'binary'.")

    import xarray as xr

    arr, wvl, spatial_dims, coords = _resolve_spectral_axis(
        data, wavelengths, spectral_dim
    )
    spatial_shape = arr.shape[:-1]
    flat = arr.reshape(-1, arr.shape[-1])
    n_pix = flat.shape[0]

    top_n_query = n_ranked if output_mode == "ranked" else (5 if output_mode == "per_mineral" else 1)
    pixel_matches: List[List[Tuple[str, float]]] = [[] for _ in range(n_pix)]
    found_minerals: List[str] = []
    seen_minerals = set()

    for i in range(n_pix):
        row = flat[i]
        if np.count_nonzero(np.isfinite(row)) < 5:
            continue
        sig = row if continuum_removed else _continuum_remove_1d(row, wvl, method="convex_hull")
        feats = RSAbs.extract_spectrum_features(
            wvl, sig, continuum_removed=True, min_depth=min_feature_depth
        )
        if feats.empty:
            continue
        feats.insert(0, "sample", "px")
        res = RSAbs.identify_minerals(
            feats,
            continuum_removed=True,
            mode=mode,
            top_n=top_n_query,
            min_score=min_score,
            min_feature_depth=min_feature_depth,
            min_ref_coverage=min_ref_coverage,
            require_top_diagnostic=require_top_diagnostic,
            environment=environment,
            include_minerals=include_minerals,
            exclude_minerals=exclude_minerals,
        )
        if res.empty:
            continue
        pairs = [(str(r["mineral"]), float(r["score"])) for _, r in res.iterrows()]
        pixel_matches[i] = pairs
        for m, _ in pairs:
            if m not in seen_minerals:
                seen_minerals.add(m)
                found_minerals.append(m)

    mineral_list = list(target_minerals) if target_minerals is not None else sorted(found_minerals)
    mineral_to_id = {m: idx for idx, m in enumerate(mineral_list)}

    if output_mode == "dominant":
        id_arr = np.full(n_pix, -1, dtype=np.int32)
        val_arr = np.zeros(n_pix, dtype=float) if value_type == "binary" else np.full(n_pix, np.nan, dtype=float)
        for i, pairs in enumerate(pixel_matches):
            if pairs:
                m, sc = pairs[0]
                if m in mineral_to_id:
                    id_arr[i] = mineral_to_id[m]
                    val_arr[i] = 1.0 if value_type == "binary" else sc
        return xr.Dataset(
            {
                "mineral_id": (spatial_dims, id_arr.reshape(spatial_shape)),
                "score": (spatial_dims, val_arr.reshape(spatial_shape)),
            },
            coords=coords,
            attrs={"mineral_map": mineral_to_id},
        )

    if output_mode == "ranked":
        data_vars = {}
        for k in range(n_ranked):
            id_k = np.full(n_pix, -1, dtype=np.int32)
            val_k = np.zeros(n_pix, dtype=float) if value_type == "binary" else np.full(n_pix, np.nan, dtype=float)
            for i, pairs in enumerate(pixel_matches):
                if pairs:
                    m, sc = pairs[k] if k < len(pairs) else pairs[0]
                    if m in mineral_to_id:
                        id_k[i] = mineral_to_id[m]
                        val_k[i] = 1.0 if value_type == "binary" else sc
            data_vars[f"mineral_id_{k + 1}"] = (spatial_dims, id_k.reshape(spatial_shape))
            data_vars[f"score_{k + 1}"] = (spatial_dims, val_k.reshape(spatial_shape))
        return xr.Dataset(data_vars, coords=coords, attrs={"mineral_map": mineral_to_id})

    # output_mode == "per_mineral"
    data_vars = {}
    for m in mineral_list:
        band = np.zeros(n_pix, dtype=float) if value_type == "binary" else np.full(n_pix, np.nan, dtype=float)
        for i, pairs in enumerate(pixel_matches):
            for pm, sc in pairs:
                if pm == m:
                    band[i] = 1.0 if value_type == "binary" else sc
                    break
        data_vars[m] = (spatial_dims, band.reshape(spatial_shape))
    return xr.Dataset(data_vars, coords=coords, attrs={"mineral_map": mineral_to_id})


def _paired_arrays(
    spectrum: Sequence[float],
    reference: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return finite paired arrays."""
    a = np.asarray(spectrum, dtype=float)
    b = np.asarray(reference, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Spectrum and reference must have the same shape.")
    finite = np.isfinite(a) & np.isfinite(b)
    return a[finite], b[finite]


__all__ = [
    "SpectralLibrary",
    "continuum_remove",
    "derivative_spectrum",
    "extract_absorption_features",
    "extract_endmembers_supervised",
    "extract_endmembers_unsupervised",
    "identify_minerals",
    "map_absorption_feature",
    "match_spectra",
    "read_spectral_library",
    "spectral_angle",
    "spectral_angle_mapper",
    "spectral_information_divergence",
    "write_spectral_library",
]
