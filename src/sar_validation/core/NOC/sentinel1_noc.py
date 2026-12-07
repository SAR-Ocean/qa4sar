#!/usr/bin/env python3
"""Python port of the Sentinel-1 NOC MATLAB workflow.

This module converts:
  - main.m
  - noc_l2_sentinel1.m
  - calc_sigma0_sentinel1.m
  - read_LUT.m

The default auxiliary-data paths point to the original MATLAB folder, but all
paths can be overridden from the command line.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.io import savemat

try:
    from netCDF4 import Dataset
except ImportError as exc:  # pragma: no cover - dependency error path
    raise SystemExit(
        "Missing dependency: netCDF4. Install it with `pip install netCDF4`."
    ) from exc


DEFAULT_NOC_DIR = Path("./")
DEFAULT_DATA_DIR = Path("/Users/cossu/data/Sentinel-1")


@dataclass(frozen=True)
class NocOptions:
    noiseless_sigma0: bool = False
    compute_sim_sigma0: bool = True
    atm_corr: bool = False
    use_equal_weights: bool = False
    plain_average: bool = False
    speed_limit: float = 50.0
    max_lat: float = 60.0
    inc_limit: float = 16.0
    min_inc: float = 19.0
    max_inc: float = 47.0
    inc_step: float = 1.0
    min_dir: float = 0.0
    max_dir: float = 360.0
    dir_step: float = 10.0
    min_spd: float = 0.0
    max_spd: float = 21.0
    spd_step: float = 1.0


def mmdd2dnum(year: int, month: int, day: int) -> float:
    """Return day-of-year, matching mmdd2dnum.m."""

    if month < 1 or month > 12:
        return np.nan

    leap = year % 4 == 0 and not (year % 100 == 0 and year % 400 != 0)
    days_per_month = [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

    if day < 1 or day > days_per_month[month - 1]:
        return np.nan

    return float(sum(days_per_month[: month - 1]) + day)


def read_lut(filename: str | Path) -> np.ndarray:
    """Read a CMOD lookup table in the Fortran binary layout used by MATLAB."""

    filename = Path(filename)
    n_wind, n_phi, n_theta = 250, 73, 51
    count = n_wind * n_phi * n_theta

    with filename.open("rb") as stream:
        stream.read(4)  # leading Fortran record marker
        sigma0 = np.fromfile(stream, dtype="<f4", count=count)

    if sigma0.size != count:
        raise ValueError(f"Expected {count} LUT values in {filename}, found {sigma0.size}")

    return sigma0.reshape((n_wind, n_phi, n_theta), order="F")


def calc_sigma0_sentinel1(
    table: np.ndarray,
    wind_speed: np.ndarray,
    wind_direction: np.ndarray,
    incidence: np.ndarray,
    azimuth: np.ndarray,
) -> np.ndarray:
    """Trilinear interpolation of simulated sigma0 from the GMF LUT."""

    wind_speed = np.asarray(wind_speed, dtype=float).ravel()
    wind_direction = np.asarray(wind_direction, dtype=float).ravel()
    incidence = np.asarray(incidence, dtype=float).ravel()
    azimuth = np.asarray(azimuth, dtype=float).ravel()

    if not (
        wind_speed.size
        == wind_direction.size
        == incidence.size
        == azimuth.size
    ):
        raise ValueError("wind_speed, wind_direction, incidence, and azimuth must have equal length")

    siga = np.full(wind_speed.shape, np.nan, dtype=float)

    for idx in range(wind_speed.size):
        incid = incidence[idx]
        rel_a = (wind_direction[idx] - azimuth[idx]) % 360.0
        if rel_a > 180.0:
            rel_a = 360.0 - rel_a

        # MATLAB rounds wind_speed / 0.2 to a 1-based lower index, then also
        # accesses index + 1. Clamp to the last valid lower cell in Python.
        ws_ind_1 = int(np.floor(wind_speed[idx] / 0.2 + 0.5))
        ws_ind_1 = min(max(ws_ind_1, 1), table.shape[0] - 1)

        wd_ind_1 = int(np.floor(rel_a / 2.5) + 1)
        wi_ind_1 = int(np.floor(incid - 16.0) + 1)

        if wi_ind_1 < 1 or wi_ind_1 >= table.shape[2] or wd_ind_1 < 1:
            continue

        r = (incid - 16.0) + 1.0 - wi_ind_1
        q = rel_a / 2.5 + 1.0 - wd_ind_1
        p = (wind_speed[idx] - 0.2) / 0.2 + 1.0 - ws_ind_1

        wd_ind_2 = wd_ind_1 + 1
        if wd_ind_2 > 73:
            wd_ind_2 = 146 - wd_ind_2

        w0 = ws_ind_1 - 1
        w1 = ws_ind_1
        d0 = wd_ind_1 - 1
        d1 = wd_ind_2 - 1
        t0 = wi_ind_1 - 1
        t1 = wi_ind_1

        sigma111 = table[w0, d0, t0]
        sigma211 = table[w1, d0, t0]
        sigma121 = table[w0, d1, t0]
        sigma112 = table[w0, d0, t1]
        sigma221 = table[w1, d1, t0]
        sigma212 = table[w1, d0, t1]
        sigma122 = table[w0, d1, t1]
        sigma222 = table[w1, d1, t1]

        siga[idx] = (
            sigma111
            + p * (sigma211 - sigma111)
            + q * (sigma121 - sigma111)
            + r * (sigma112 - sigma111)
            + p * q * (sigma221 + sigma111 - sigma121 - sigma211)
            + p * r * (sigma212 + sigma111 - sigma112 - sigma211)
            + q * r * (sigma122 + sigma111 - sigma112 - sigma121)
            + p
            * q
            * r
            * (
                sigma222
                + sigma112
                + sigma121
                + sigma211
                - sigma122
                - sigma212
                - sigma221
                - sigma111
            )
        )

    return siga


def read_atm_attenuation(filename: str | Path) -> np.ndarray:
    """Read atm_attn_360_180_12.dat using MATLAB reshape semantics."""

    filename = Path(filename)
    atm = np.fromfile(filename, dtype=np.uint8)
    expected = 360 * 180 * 12
    if atm.size != expected:
        raise ValueError(f"Expected {expected} atmospheric values in {filename}, found {atm.size}")
    return atm.reshape((360, 180, 12), order="F")


def parse_sentinel_time(value: str) -> datetime:
    """Parse Sentinel-1 global time attributes such as 2024-...Z."""

    return datetime.fromisoformat(value.rstrip("Z"))


def read_nc_variable(nc: Dataset, name: str, *, dtype: type = float) -> np.ndarray:
    """Read a NetCDF variable and convert masked fill values to NaN."""

    values = nc.variables[name][:]
    if np.ma.isMaskedArray(values):
        fill_value = np.nan if np.issubdtype(np.dtype(dtype), np.floating) else 0
        values = values.filled(fill_value)
    return np.asarray(values, dtype=dtype)


def to_matlab_owi_2d(values: np.ndarray) -> np.ndarray:
    """Convert (azimuth, range) NetCDF arrays to MATLAB-style (range, azimuth)."""

    return np.asarray(values).T


def to_matlab_owi_3d(values: np.ndarray) -> np.ndarray:
    """Convert (azimuth, range, polarization) arrays to (polarization, range, azimuth)."""

    return np.transpose(np.asarray(values), (2, 1, 0))


def row_datetimes(start: datetime, end: datetime, count: int) -> list[datetime]:
    """Equivalent to MATLAB linspace(start_time, end_time, owiAzSize)."""

    if count <= 1:
        return [start]
    delta = (end - start) / (count - 1)
    return [start + i * delta for i in range(count)]


def atmospheric_attenuation_for_rows(
    atm: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    rows: list[datetime],
) -> np.ndarray:
    """Interpolate monthly atmospheric attenuation for every wind cell."""

    ncol, nrow = lon.shape
    wt_1s = np.zeros(nrow, dtype=float)
    wt_2s = np.zeros(nrow, dtype=float)
    it_1s = np.full(nrow, np.nan, dtype=float)
    it_2s = np.full(nrow, np.nan, dtype=float)

    for j, dt in enumerate(rows):
        dnum_ref = mmdd2dnum(dt.year, 1, 1)
        dnum = mmdd2dnum(dt.year, dt.month, dt.day)
        if np.isnan(dnum_ref) or np.isnan(dnum):
            continue

        frac_year = ((dnum - dnum_ref) + 0.5) / 365.25
        frac_year = frac_year * 12.0 - 0.5
        it_1 = int(np.floor(frac_year) + 1)
        it_2 = it_1 + 1
        wt_1 = it_1 - frac_year

        wt_1s[j] = wt_1
        wt_2s[j] = 1.0 - wt_1
        if it_1 < 1:
            it_1 = 12
        if it_2 > 12:
            it_2 = 1
        it_1s[j] = it_1
        it_2s[j] = it_2

    atm_att = np.full((ncol, nrow), np.nan, dtype=float)
    for i in range(ncol):
        for j in range(nrow):
            if np.isnan(lon[i, j]) or np.isnan(it_1s[j]) or np.isnan(it_2s[j]) or it_1s[j] < 1:
                continue

            lon_value = lon[i, j]
            if lon_value < 0:
                lon_value += 360.0

            ilon = int(np.floor(lon_value + 0.5 + 0.5))
            if ilon > 360:
                ilon = 1

            ilat = int(np.floor(lat[i, j] + 90.5 + 0.5))
            if ilat > 180:
                ilat = 180
            if ilat < 1:
                ilat = 1

            it_1 = int(it_1s[j])
            it_2 = int(it_2s[j])
            v1 = atm[ilon - 1, ilat - 1, it_1 - 1]
            v2 = atm[ilon - 1, ilat - 1, it_2 - 1]
            if v1 > 6000 or v2 > 6000:
                continue

            atm_att[i, j] = (v1 * wt_1s[j] + v2 * wt_2s[j]) * 0.002

    return atm_att


def weighted_direction_average(values: np.ndarray, counts: np.ndarray, equal_weights: bool) -> tuple[np.ndarray, np.ndarray]:
    """Collapse direction bins the same way as noc_l2_sentinel1.m."""

    nspd = values.shape[0]
    values_1d = np.zeros(nspd, dtype=float)
    counts_1d = np.zeros(nspd, dtype=float)

    for k in range(nspd):
        tmp_values = values[k, :]
        tmp_counts = counts[k, :]
        counts_1d[k] = np.sum(tmp_counts)

        if equal_weights:
            values_1d[k] = np.nansum(tmp_values)
        else:
            weights = np.divide(
                1.0,
                tmp_counts,
                out=np.zeros_like(tmp_counts, dtype=float),
                where=tmp_counts != 0,
            )
            weight_sum = np.sum(weights)
            if weight_sum > 0:
                weights = weights / weight_sum
                values_1d[k] = np.nansum(weights * tmp_values)

    return values_1d, counts_1d


def noc_l2_sentinel1(
    files: list[str | Path],
    *,
    atm_file: str | Path = DEFAULT_NOC_DIR / "atm_attn_360_180_12.dat",
    lut_file: str | Path = DEFAULT_NOC_DIR / "gmf_cmod5n_vv.dat",
    options: NocOptions = NocOptions(),
) -> np.ndarray:
    """Derive NOC correction factors for Sentinel-1 VV sigma0."""

    atm = read_atm_attenuation(atm_file)
    sigma0 = read_lut(lut_file)

    nspd = int(np.floor((options.max_spd - options.min_spd) / options.spd_step))
    ninc = int(np.floor((options.max_inc - options.min_inc) / options.inc_step))
    ndir = int(np.floor((options.max_dir - options.min_dir) / options.dir_step))

    s0_meas_vv = np.zeros((nspd, ndir, ninc), dtype=float)
    s0_sim_vv = np.zeros((nspd, ndir, ninc), dtype=float)
    ht_meas_vv = np.zeros((nspd, ndir, ninc), dtype=float)
    ht_sim_vv = np.zeros((nspd, ndir, ninc), dtype=float)

    for file_index, filename in enumerate(files, start=1):
        filename = Path(filename)
        if not filename.is_file():
            print(f"Processing error L2 filename {filename} ({file_index:4d} en {len(files):4d})")
            continue

        print(f"Processing filename {filename} ({file_index:4d} en {len(files):4d})")

        with Dataset(filename) as nc:
            owi_lon = to_matlab_owi_2d(read_nc_variable(nc, "owiLon"))
            owi_lat = to_matlab_owi_2d(read_nc_variable(nc, "owiLat"))
            owi_incidence_angle = to_matlab_owi_2d(read_nc_variable(nc, "owiIncidenceAngle"))
            owi_wind_speed = to_matlab_owi_2d(read_nc_variable(nc, "owiWindSpeed"))
            owi_ecmwf_wind_speed = to_matlab_owi_2d(read_nc_variable(nc, "owiEcmwfWindSpeed"))
            owi_ecmwf_wind_direction = to_matlab_owi_2d(read_nc_variable(nc, "owiEcmwfWindDirection"))
            owi_nrcs = to_matlab_owi_3d(read_nc_variable(nc, "owiNrcs"))
            owi_nrcs_cmod = to_matlab_owi_2d(read_nc_variable(nc, "owiNrcsCmod"))
            owi_heading = to_matlab_owi_2d(read_nc_variable(nc, "owiHeading"))
            owi_wind_quality = to_matlab_owi_2d(read_nc_variable(nc, "owiWindQuality", dtype=np.int16))
            owi_nrcs_nesz_corr = to_matlab_owi_3d(read_nc_variable(nc, "owiNrcsNeszCorr"))

            first_measurement_time = nc.getncattr("firstMeasurementTime")
            last_measurement_time = nc.getncattr("lastMeasurementTime")

        _, owi_ra_size, owi_az_size = owi_nrcs.shape
        start_time = parse_sentinel_time(first_measurement_time)
        end_time = parse_sentinel_time(last_measurement_time)
        rows = row_datetimes(start_time, end_time, owi_az_size)

        wspd = owi_wind_speed
        mspd = owi_ecmwf_wind_speed
        mdir = owi_ecmwf_wind_direction
        wvc_lat = owi_lat
        wvc_lon = owi_lon
        wvc_qc = owi_wind_quality

        atm_att = atmospheric_attenuation_for_rows(atm, wvc_lon, wvc_lat, rows)

        if options.noiseless_sigma0:
            wvc_sig = np.squeeze(owi_nrcs_nesz_corr[0, :, :])
        else:
            wvc_sig = np.squeeze(owi_nrcs[0, :, :])

        wvc_azi = owi_heading + np.ones((owi_ra_size, owi_az_size)) * 90.0
        wvc_inc = owi_incidence_angle

        valid = (
            (wspd < options.speed_limit)
            & (mspd < options.speed_limit)
            & ~np.isnan(atm_att)
            & (np.abs(wvc_lat) < options.max_lat)
            & (wvc_qc == 4)
            & (wvc_inc >= options.inc_limit)
        )

        ndat = int(np.sum(valid))
        if ndat == 0:
            continue

        mspd_sel = mspd[valid]
        mdir_sel = mdir[valid]
        atm_att_sel = atm_att[valid]
        sig = wvc_sig[valid]
        azi = wvc_azi[valid]
        inc = wvc_inc[valid]

        spd_in = mspd_sel
        # ECMWF wind direction is already in the meteorological convention.
        dir_in = mdir_sel

        if options.compute_sim_sigma0:
            s0sim = calc_sigma0_sentinel1(sigma0, spd_in, dir_in, inc, azi)
        else:
            s0sim = owi_nrcs_cmod[valid]

        for i in range(ndat):
            ispdn = int(np.floor(mspd_sel[i]) + 1)
            ispdn = min(ispdn, nspd)
            ispdm = ispdn

            s0m = sig[i]
            if np.isnan(s0m):
                continue

            s0s = s0sim[i]
            if np.isnan(s0s):
                continue

            incc = inc[i]
            if options.atm_corr:
                corr_r = atm_att_sel[i]
                corr = corr_r / np.cos(np.deg2rad(incc))
                corr = 10.0 ** (corr / 10.0)
            else:
                corr = 1.0

            if s0m > 0:
                s0m *= corr

            iinc = int(np.floor((incc - options.min_inc) / options.inc_step) + 1)
            if iinc < 1 or iinc > ninc:
                continue

            reln = (mdir_sel[i] + 180.0 - azi[i]) % 360.0
            ireln = int(np.floor((reln - options.min_dir) / options.dir_step) + 1)
            if ireln > ndir:
                ireln = 1
            irelm = ireln

            s = ispdn - 1
            d_sim = ireln - 1
            d_meas = irelm - 1
            theta = iinc - 1

            s0_sim_vv[s, d_sim, theta] += s0s
            ht_sim_vv[s, d_sim, theta] += 1.0
            s0_meas_vv[ispdm - 1, d_meas, theta] += s0m
            ht_meas_vv[ispdm - 1, d_meas, theta] += 1.0

    if not options.plain_average:
        corr_vv = np.full(ninc, np.nan, dtype=float)

        for i in range(ninc):
            ht_sim = ht_sim_vv[:, :, i]
            ht_meas = ht_meas_vv[:, :, i]
            s0_sim = np.divide(
                s0_sim_vv[:, :, i],
                ht_sim,
                out=np.full_like(s0_sim_vv[:, :, i], np.nan, dtype=float),
                where=ht_sim != 0,
            )
            s0_meas = np.divide(
                s0_meas_vv[:, :, i],
                ht_meas,
                out=np.full_like(s0_meas_vv[:, :, i], np.nan, dtype=float),
                where=ht_meas != 0,
            )

            s0_sim_1d, ht_sim_1d = weighted_direction_average(
                s0_sim,
                ht_sim,
                options.use_equal_weights,
            )
            s0_meas_1d, ht_meas_1d = weighted_direction_average(
                s0_meas,
                ht_meas,
                options.use_equal_weights,
            )

            denominator = np.nansum(s0_sim_1d * ht_sim_1d)
            if denominator != 0:
                corr_vv[i] = np.nansum(s0_meas_1d * ht_meas_1d) / denominator

        return corr_vv

    s0_sim_v2 = np.squeeze(np.sum(np.sum(s0_sim_vv, axis=0), axis=0))
    ht_sim_v2 = np.squeeze(np.sum(np.sum(ht_sim_vv, axis=0), axis=0))
    s0_meas_v2 = np.squeeze(np.sum(np.sum(s0_meas_vv, axis=0), axis=0))
    ht_meas_v2 = np.squeeze(np.sum(np.sum(ht_meas_vv, axis=0), axis=0))
    denominator = s0_sim_v2 * ht_sim_v2

    return np.divide(
        s0_meas_v2 * ht_meas_v2,
        denominator,
        out=np.full_like(denominator, np.nan, dtype=float),
        where=denominator != 0,
    )


def run_main(
    data_base_folder: str | Path = DEFAULT_DATA_DIR,
    filename_pattern: str = "s1a-ew-ocn-vv*.nc",
    output_dir: str | Path = "noc_output",
    *,
    atm_file: str | Path = DEFAULT_NOC_DIR / "atm_attn_360_180_12.dat",
    lut_file: str | Path = DEFAULT_NOC_DIR / "gmf_cmod5n_vv.dat",
    save_plot: bool = True,
) -> np.ndarray:
    """CLI equivalent of main.m."""

    data_base_folder = Path(data_base_folder)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(data_base_folder.rglob(filename_pattern))
    corr_vv = noc_l2_sentinel1(files, atm_file=atm_file, lut_file=lut_file)

    if save_plot:
        cache_dir = Path(tempfile.gettempdir()) / "sentinel1_noc_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(cache_dir / "matplotlib"))
        os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        options = NocOptions()
        inc_ang_vector = np.arange(
            options.min_inc + options.inc_step / 2.0,
            options.max_inc,
            options.inc_step,
        )

        fig, ax = plt.subplots(figsize=(9, 6.525))
        ax.plot(inc_ang_vector, corr_vv, ".-", linewidth=1.5)
        ax.grid(True)
        ax.set_xlabel("incidence angle (deg)")
        ax.set_ylabel("correction factor")
        ax.set_title("Correction factor from NOC ($\\sigma^0_{meas}/\\sigma^0_{sim}$)\n")
        fig.tight_layout()

        fig.savefig(output_dir / "Sentinel-1_corr_vv_from_NOC_CMOD5n.png", dpi=300)
        plt.close(fig)

    savemat(output_dir / "noc_factors_cmod5n.mat", {"corr_vv": corr_vv})
    np.save(output_dir / "noc_factors_cmod5n.npy", corr_vv)
    return corr_vv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute Sentinel-1 NOC correction factors.")
    parser.add_argument("--data-base-folder", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--filename-pattern", default="s1a-ew-ocn-vv*.nc")
    parser.add_argument("--output-dir", default="noc_output")
    parser.add_argument("--atm-file", default=str(DEFAULT_NOC_DIR / "atm_attn_360_180_12.dat"))
    parser.add_argument("--lut-file", default=str(DEFAULT_NOC_DIR / "gmf_cmod5n_vv.dat"))
    parser.add_argument("--no-plot", action="store_true", help="Skip PNG generation.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_main(
        data_base_folder=args.data_base_folder,
        filename_pattern=args.filename_pattern,
        output_dir=args.output_dir,
        atm_file=args.atm_file,
        lut_file=args.lut_file,
        save_plot=not args.no_plot,
    )


if __name__ == "__main__":
    main()
