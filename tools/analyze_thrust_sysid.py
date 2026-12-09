#!/usr/bin/env python3
"""Automated Thrust SysID analyzer for ArduCopter SID_AXIS=13 (log_thrust_sid13.bin or CSV dir).

Identifies the vertical thrust transfer function (AOut -> AccZ):
    H_thr(s) = (K_thr / (tau_thr * s + 1)) * exp(-s * Td)
where K_thr = da_z / du_thr [m/s^2 per normalized throttle unit],
evaluates coherence gamma^2(f) across one or multiple sweeps, checks battery voltage sag
(R_int from BAT.Volt vs BAT.Curr), checks MOTB / RCOU / DSF health, and can update
configs/vehicle_quad_x_615_siyi_n7.json.

Pure Python 3.9+ stdlib — natively reads both ArduPilot DataFlash .bin files and CSV directories.
"""

import argparse
import cmath
import csv
import json
import math
from pathlib import Path
import statistics
import struct


# ---------------------------------------------------------------------------
# Native pure-Python ArduPilot DataFlash (.bin) parser
# ---------------------------------------------------------------------------

_DF_FMT_MAP = {
    "a": ("32h", None),
    "b": ("b", 1.0),
    "B": ("B", 1.0),
    "h": ("h", 1.0),
    "H": ("H", 1.0),
    "i": ("i", 1.0),
    "I": ("I", 1.0),
    "f": ("f", 1.0),
    "d": ("d", 1.0),
    "n": ("4s", None),
    "N": ("16s", None),
    "Z": ("64s", None),
    "c": ("h", 1e-2),
    "C": ("H", 1e-2),
    "e": ("i", 1e-2),
    "E": ("I", 1e-2),
    "L": ("i", 1e-7),
    "M": ("B", 1.0),
    "q": ("q", 1.0),
    "Q": ("Q", 1.0),
}


def read_dataflash_bin(bin_path: Path, wanted_types):
    """Parse selected message types from an ArduPilot DataFlash .bin log using stdlib only."""
    data = bin_path.read_bytes()
    n = len(data)
    wanted = set(wanted_types)
    fmts = {}  # msg_type -> (name, mlen, struct_obj, cols, scales, is_str)
    tables = {}

    i = 0
    while i + 3 <= n:
        if data[i] == 0xA3 and data[i + 1] == 0x95:
            mid = data[i + 2]
            if mid == 128 and i + 89 <= n:
                mtype, mlen = data[i + 3], data[i + 4]
                name = data[i + 5:i + 9].split(b"\x00", 1)[0].decode("ascii", "ignore")
                fmt_str = data[i + 9:i + 25].split(b"\x00", 1)[0].decode("ascii", "ignore")
                cols_str = data[i + 25:i + 89].split(b"\x00", 1)[0].decode("ascii", "ignore")
                cols = [c.strip() for c in cols_str.split(",") if c.strip()]
                if name in wanted:
                    parts = ["<"]
                    scales = []
                    is_str = []
                    ok = True
                    for ch in fmt_str:
                        spec = _DF_FMT_MAP.get(ch)
                        if spec is None:
                            ok = False
                            break
                        parts.append(spec[0])
                        scales.append(spec[1])
                        is_str.append(ch in ("n", "N", "Z"))
                    if ok:
                        st = struct.Struct("".join(parts))
                        if st.size + 3 == mlen:
                            fmts[mtype] = (name, mlen, st, cols, scales, is_str)
                        else:
                            fmts[mtype] = (name, mlen, None, cols, scales, is_str)
                    else:
                        fmts[mtype] = (name, mlen, None, cols, scales, is_str)
                else:
                    fmts[mtype] = (name, mlen, None, [], [], [])
                i += 89
                continue
            entry = fmts.get(mid)
            if entry is not None:
                name, mlen, st, cols, scales, is_str = entry
                if i + mlen <= n:
                    if st is not None:
                        vals = st.unpack_from(data, i + 3)
                        row = {}
                        for col, val, sc, sflag in zip(cols, vals, scales, is_str):
                            if sflag:
                                row[col] = val.split(b"\x00", 1)[0].decode("ascii", "ignore")
                            elif sc is not None:
                                row[col] = val * sc if sc != 1.0 else val
                            else:
                                row[col] = val
                        tables.setdefault(name, []).append(row)
                    i += mlen
                    continue
        i += 1
    return tables


# ---------------------------------------------------------------------------
# Pure-Python Radix-2 FFT & multi-segment Welch FRF estimator
# ---------------------------------------------------------------------------

def _fft_radix2(x):
    """Iterative Cooley-Tukey FFT on a list of complex numbers (len must be power of 2)."""
    n = len(x)
    a = list(x)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]

    length = 2
    while length <= n:
        ang = -2.0 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        half = length >> 1
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * w
                a[i + k] = u + v
                a[i + k + half] = u - v
                w *= wlen
        length <<= 1
    return a


def welch_frf_multi(segments, fs_hz: float, nperseg: int = 512, f_min: float = 0.2, f_max: float = 10.0):
    """Estimate H(f) = S_uy / S_uu and coherence gamma^2(f) across one or more (u, y) sweeps."""
    min_len = min(min(len(u), len(y)) for u, y in segments)
    if min_len < 64:
        raise ValueError(f"Too few samples for FRF estimation: {min_len}")

    seg = 64
    while seg * 2 <= min(nperseg, min_len):
        seg *= 2
    step = max(1, seg // 2)

    win = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / (seg - 1))) for i in range(seg)]
    s_uu = [0.0] * (seg // 2 + 1)
    s_yy = [0.0] * (seg // 2 + 1)
    s_uy = [0.0j] * (seg // 2 + 1)

    n_win = 0
    for u, y in segments:
        n = min(len(u), len(y))
        u_mean = sum(u[:n]) / n
        y_mean = sum(y[:n]) / n
        uc = [u[i] - u_mean for i in range(n)]
        yc = [y[i] - y_mean for i in range(n)]
        for start in range(0, n - seg + 1, step):
            U = _fft_radix2([complex(uc[start + i] * win[i], 0.0) for i in range(seg)])
            Y = _fft_radix2([complex(yc[start + i] * win[i], 0.0) for i in range(seg)])
            for k in range(seg // 2 + 1):
                uk = U[k]
                yk = Y[k]
                s_uu[k] += (uk.real * uk.real + uk.imag * uk.imag)
                s_yy[k] += (yk.real * yk.real + yk.imag * yk.imag)
                s_uy[k] += uk.conjugate() * yk
            n_win += 1

    if n_win == 0:
        raise ValueError("Unable to form any Welch segments")

    points = []
    df = fs_hz / seg
    for k in range(1, seg // 2 + 1):
        f = k * df
        if f < f_min or f > f_max:
            continue
        if s_uu[k] <= 1e-18 or s_yy[k] <= 1e-18:
            continue
        H = s_uy[k] / s_uu[k]
        coh = (abs(s_uy[k]) ** 2) / (s_uu[k] * s_yy[k])
        coh = max(0.0, min(1.0, coh))
        points.append({
            "freq_hz": f,
            "H": H,
            "mag_db": 20.0 * math.log10(max(1e-12, abs(H))),
            "phase_deg": math.degrees(cmath.phase(H)),
            "coherence": coh,
        })
    return points


def welch_frf(u, y, fs_hz: float, nperseg: int = 512, f_min: float = 0.2, f_max: float = 10.0):
    """Single-segment convenience wrapper around welch_frf_multi."""
    return welch_frf_multi([(u, y)], fs_hz=fs_hz, nperseg=nperseg, f_min=f_min, f_max=f_max)


def _angle_diff_deg(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def fit_first_order_delay(frf_points, coh_threshold: float = 0.60):
    """Fit H(s) = K / (tau*s + 1) * exp(-s*Td) via CIFER-style weighted grid + coordinate refine."""
    pts = [p for p in frf_points if p["coherence"] >= coh_threshold]
    if len(pts) < 4:
        pts = sorted(frf_points, key=lambda p: p["coherence"], reverse=True)[:max(4, len(frf_points) // 3)]
    if not pts:
        raise ValueError("No valid frequency points for parametric fit")

    def cifer_cost(K: float, tau: float, td: float) -> float:
        if K <= 0.1 or tau < 0.002 or tau > 0.5 or td < 0.0 or td > 0.15:
            return 1e18
        total_w = 0.0
        cost = 0.0
        for p in pts:
            w_rad = 2.0 * math.pi * p["freq_hz"]
            s = 1j * w_rad
            Hm = (K / (tau * s + 1.0)) * cmath.exp(-s * td)
            mag_err = 20.0 * math.log10(max(1e-12, abs(Hm))) - p["mag_db"]
            ph_err = _angle_diff_deg(math.degrees(cmath.phase(Hm)), p["phase_deg"])
            wt = p["coherence"] ** 2
            # Standard CIFER cost: 20*(mag_err^2) + (0.01745*ph_err)^2 -> scaled to standard J (~1-100)
            cost += wt * (mag_err * mag_err + (0.01745 * ph_err) ** 2)
            total_w += wt
        return cost / max(1e-12, total_w)

    low_pts = sorted(pts, key=lambda p: p["freq_hz"])[:max(2, len(pts) // 4)]
    k_init = statistics.median(abs(p["H"]) for p in low_pts)

    best = (1e18, k_init, 0.056, 0.015)
    for k_mul in (0.7, 0.85, 1.0, 1.15, 1.3):
        K = k_init * k_mul
        for tau in (0.02, 0.04, 0.056, 0.075, 0.10, 0.14):
            for td in (0.0, 0.008, 0.015, 0.025, 0.040):
                j = cifer_cost(K, tau, td)
                if j < best[0]:
                    best = (j, K, tau, td)

    j_best, K, tau, td = best
    steps = (max(0.5, K * 0.1), 0.01, 0.004)
    for _ in range(8):
        improved = True
        while improved:
            improved = False
            for dk, dt_tau, dt_td in (
                (steps[0], 0.0, 0.0), (-steps[0], 0.0, 0.0),
                (0.0, steps[1], 0.0), (0.0, -steps[1], 0.0),
                (0.0, 0.0, steps[2]), (0.0, 0.0, -steps[2]),
            ):
                cand_j = cifer_cost(K + dk, tau + dt_tau, td + dt_td)
                if cand_j + 1e-9 < j_best:
                    j_best, K, tau, td = cand_j, K + dk, tau + dt_tau, td + dt_td
                    improved = True
        steps = (steps[0] * 0.45, steps[1] * 0.45, steps[2] * 0.45)

    # Also compute RMS magnitude (dB) and phase (deg) errors across fit bins
    mag_errs = []
    ph_errs = []
    for p in pts:
        s = 1j * (2.0 * math.pi * p["freq_hz"])
        Hm = (K / (tau * s + 1.0)) * cmath.exp(-s * td)
        mag_errs.append(20.0 * math.log10(max(1e-12, abs(Hm))) - p["mag_db"])
        ph_errs.append(_angle_diff_deg(math.degrees(cmath.phase(Hm)), p["phase_deg"]))

    return {
        "K_thr_da_z_du": round(K, 3),
        "tau_thr_s": round(tau, 4),
        "Td_thr_s": round(td, 4),
        "cifer_J": round(j_best * 20.0, 2),
        "rms_mag_db": round(math.sqrt(sum(e * e for e in mag_errs) / len(mag_errs)), 2),
        "rms_phase_deg": round(math.sqrt(sum(e * e for e in ph_errs) / len(ph_errs)), 2),
        "n_fit_bins": len(pts),
        "mean_coherence": round(sum(p["coherence"] for p in pts) / len(pts), 3),
        "freq_band_hz": [round(min(p["freq_hz"] for p in pts), 2), round(max(p["freq_hz"] for p in pts), 2)],
    }


# ---------------------------------------------------------------------------
# Log readers (CSV directory or native .bin)
# ---------------------------------------------------------------------------

def _resample_linear(times, values, grid):
    """Linearly interpolate sorted (times, values) onto uniform time grid."""
    out = []
    idx = 0
    n = len(times)
    for t in grid:
        while idx + 1 < n and times[idx + 1] < t:
            idx += 1
        if idx + 1 >= n:
            out.append(values[-1])
        elif t <= times[0]:
            out.append(values[0])
        else:
            t0, t1 = times[idx], times[idx + 1]
            frac = (t - t0) / max(1e-12, t1 - t0)
            out.append(values[idx] + frac * (values[idx + 1] - values[idx]))
    return out


def load_messages(input_path: Path):
    """Load message tables from either a CSV directory or a raw ArduPilot .bin file."""
    wanted = {"PARM", "SIDS", "SIDD", "RATE", "PIDA", "IMU", "RCOU", "BAT", "MOTB", "DSF", "CTUN", "ATT"}
    if input_path.is_dir():
        # If directory contains a single .bin AND lacks BAT/IMU CSVs, supplement from the .bin!
        tables = {}
        for csv_path in sorted(input_path.glob("*.csv")):
            name = csv_path.stem.upper()
            if name not in wanted:
                continue
            rows = []
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    parsed = {}
                    for k, v in row.items():
                        if k is None or v is None:
                            continue
                        k_clean = k.strip()
                        try:
                            parsed[k_clean] = float(v)
                        except ValueError:
                            parsed[k_clean] = v.strip()
                    rows.append(parsed)
            tables[name] = rows
        bins = sorted(input_path.glob("*.bin"))
        missing_extra = wanted - set(tables.keys())
        if len(bins) == 1 and missing_extra:
            extra = read_dataflash_bin(bins[0], missing_extra)
            tables.update(extra)
        return tables

    if input_path.suffix.lower() == ".bin":
        return read_dataflash_bin(input_path, wanted)

    raise ValueError(f"Unsupported input path: {input_path} (expected .bin file or CSV directory)")


def estimate_battery_sag(bat_rows, active_windows=None):
    """Linear regression Volt = V_oc - R_int * Curr (optionally restricted to active sweep windows)."""
    pairs = []
    for r in bat_rows:
        if int(r.get("Inst", 0)) != 0:
            continue
        t = float(r.get("TimeUS", 0.0)) * 1e-6
        if active_windows and not any(t0 <= t <= t1 for t0, t1 in active_windows):
            continue
        v = r.get("Volt")
        i = r.get("Curr")
        if isinstance(v, (int, float)) and isinstance(i, (int, float)) and v > 5.0 and i >= 0.0:
            pairs.append((float(i), float(v)))
    if len(pairs) < 5:
        return None
    mi = sum(p[0] for p in pairs) / len(pairs)
    mv = sum(p[1] for p in pairs) / len(pairs)
    s_ii = sum((p[0] - mi) ** 2 for p in pairs)
    if s_ii <= 1e-6:
        return None
    slope = sum((p[0] - mi) * (p[1] - mv) for p in pairs) / s_ii
    r_int_ohm = max(0.0, -slope)
    v_oc = mv + r_int_ohm * mi
    return {
        "R_int_mohm": round(r_int_ohm * 1000.0, 1),
        "V_oc_est_V": round(v_oc, 2),
        "V_min_V": round(min(p[1] for p in pairs), 2),
        "V_max_V": round(max(p[1] for p in pairs), 2),
        "I_mean_A": round(mi, 2),
        "I_max_A": round(max(p[0] for p in pairs), 2),
        "n_samples": len(pairs),
    }


def _split_sidd_sweeps(sidd_rows, gap_s: float = 0.5):
    """Split SIDD rows into contiguous individual sweeps (detecting gaps or Time resets)."""
    if not sidd_rows:
        return []
    sweeps = []
    cur = [sidd_rows[0]]
    for row in sidd_rows[1:]:
        dt_us = float(row["TimeUS"]) - float(cur[-1]["TimeUS"])
        t_reset = ("Time" in row and "Time" in cur[-1] and float(row["Time"]) + 0.1 < float(cur[-1]["Time"]))
        if dt_us * 1e-6 > gap_s or t_reset:
            if len(cur) >= 100:
                sweeps.append(cur)
            cur = [row]
        else:
            cur.append(row)
    if len(cur) >= 100:
        sweeps.append(cur)
    return sweeps


def analyze_thrust_log(input_path: Path, fs_hz: float = 100.0, coh_threshold: float = 0.60):
    tables = load_messages(input_path)
    parms = {}
    for row in tables.get("PARM", []):
        if "Name" in row and "Value" in row:
            parms[str(row["Name"])] = row["Value"]

    rate_rows = tables.get("RATE", [])
    imu_rows = tables.get("IMU", [])
    sidd_rows = tables.get("SIDD", [])
    sids_rows = tables.get("SIDS", [])

    # Build RATE.AOut timeline if available
    t_rate = [float(r["TimeUS"]) * 1e-6 for r in rate_rows if "TimeUS" in r and "AOut" in r]
    aout_rate = [float(r["AOut"]) for r in rate_rows if "TimeUS" in r and "AOut" in r]

    # Build primary IMU AccZ timeline if available
    imu_sel = [r for r in imu_rows if int(r.get("I", 0)) == 0] or imu_rows
    t_imu = [float(r["TimeUS"]) * 1e-6 for r in imu_sel if "TimeUS" in r and "AccZ" in r]
    accz_imu = [-float(r["AccZ"]) - 9.80665 for r in imu_sel if "TimeUS" in r and "AccZ" in r]

    sweep_windows = []
    segments_aout_az = []
    segments_targ_az = []
    per_sweep_info = []
    u_hover_samples = []

    if sidd_rows and "Targ" in sidd_rows[0] and "Az" in sidd_rows[0]:
        sweeps = _split_sidd_sweeps(sidd_rows)
        for idx, sw in enumerate(sweeps, start=1):
            t_sw = [float(r["TimeUS"]) * 1e-6 for r in sw]
            act = [r for r in sw if abs(float(r.get("Targ", 0.0))) > 1e-4 or float(r.get("F", 0.0)) > 0.21]
            t0 = float(act[0]["TimeUS"]) * 1e-6 if len(act) >= 100 else t_sw[0]
            t1 = float(act[-1]["TimeUS"]) * 1e-6 if len(act) >= 100 else t_sw[-1]
            dur = t1 - t0
            if dur < 3.0:
                continue
            sweep_windows.append((t0, t1))
            n_grid = int(dur * fs_hz)
            grid = [t0 + k / fs_hz for k in range(n_grid)]
            targ_sw = [float(r["Targ"]) for r in sw]
            # SIDD.Az is NED body Z accel (hover ~ -9.81 m/s^2); invert sign -> upward accel
            az_raw = [-float(r["Az"]) for r in sw]
            # Zero-phase 5-point boxcar anti-aliasing suppresses 72 Hz motor vibration at 400 Hz
            n_sw = len(az_raw)
            az_sw = [
                sum(az_raw[max(0, j - 2):min(n_sw, j + 3)]) / (min(n_sw, j + 3) - max(0, j - 2))
                for j in range(n_sw)
            ]

            targ_g = _resample_linear(t_sw, targ_sw, grid)
            az_g = _resample_linear(t_sw, az_sw, grid)
            segments_targ_az.append((targ_g, az_g))

            info = {
                "sweep_index": idx,
                "t_start_s": round(t0, 2),
                "t_end_s": round(t1, 2),
                "duration_s": round(dur, 2),
                "n_samples_raw": len(sw),
                "f_min_hz": round(min(float(r.get("F", 0.0)) for r in sw), 2),
                "f_max_hz": round(max(float(r.get("F", 0.0)) for r in sw), 2),
            }

            if t_rate and t_rate[0] <= t0 and t_rate[-1] >= t1:
                aout_g = _resample_linear(t_rate, aout_rate, grid)
                segments_aout_az.append((aout_g, az_g))
                u_hover_samples.extend(aout_g)
                info["aout_mean"] = round(sum(aout_g) / len(aout_g), 4)
                info["aout_min"] = round(min(aout_g), 4)
                info["aout_max"] = round(max(aout_g), 4)
                # Individual sweep fit for AOut -> -SIDD.Az
                frf_sw = welch_frf(aout_g, az_g, fs_hz=fs_hz, nperseg=1024, f_min=0.2, f_max=10.0)
                info["fit_aout_to_az"] = fit_first_order_delay(frf_sw, coh_threshold=coh_threshold)
            per_sweep_info.append(info)
    elif t_rate and t_imu:
        t0 = max(t_rate[0], t_imu[0])
        t1 = min(t_rate[-1], t_imu[-1])
        dur = t1 - t0
        if dur < 3.0:
            raise ValueError(f"Sweep duration too short: {dur:.2f} s")
        sweep_windows.append((t0, t1))
        grid = [t0 + k / fs_hz for k in range(int(dur * fs_hz))]
        u_g = _resample_linear(t_rate, aout_rate, grid)
        y_g = _resample_linear(t_imu, accz_imu, grid)
        segments_aout_az.append((u_g, y_g))
        u_hover_samples.extend(u_g)
    else:
        raise ValueError("Missing required RATE+IMU or SIDD messages in thrust log")

    # Primary plant identification: RATE.AOut -> -SIDD.Az (or -IMU.AccZ)
    nperseg_main = 1024 if fs_hz >= 150.0 else 512
    if segments_aout_az:
        frf_main = welch_frf_multi(segments_aout_az, fs_hz=fs_hz, nperseg=nperseg_main, f_min=0.2, f_max=10.0)
        fit_main = fit_first_order_delay(frf_main, coh_threshold=coh_threshold)
        source_desc = "RATE.AOut -> -SIDD.Az" if sidd_rows else "RATE.AOut -> (-IMU.AccZ - g)"
    else:
        frf_main = welch_frf_multi(segments_targ_az, fs_hz=fs_hz, nperseg=nperseg_main, f_min=0.2, f_max=10.0)
        fit_main = fit_first_order_delay(frf_main, coh_threshold=coh_threshold)
        source_desc = "SIDD.Targ -> -SIDD.Az"

    # Secondary check: pure chirp injection SIDD.Targ -> -SIDD.Az
    fit_targ = None
    if segments_targ_az and segments_aout_az:
        frf_targ = welch_frf_multi(segments_targ_az, fs_hz=fs_hz, nperseg=nperseg_main, f_min=0.2, f_max=10.0)
        fit_targ = fit_first_order_delay(frf_targ, coh_threshold=coh_threshold)

    # Also check filtered IMU.AccZ if present alongside SIDD (measures gyro/accel filter delay diff)
    fit_imu_filtered = None
    if sidd_rows and t_imu and t_rate and sweep_windows:
        segs_imu = []
        for t0, t1 in sweep_windows:
            if t_imu[0] <= t0 and t_imu[-1] >= t1 and t_rate[0] <= t0 and t_rate[-1] >= t1:
                grid = [t0 + k / fs_hz for k in range(int((t1 - t0) * fs_hz))]
                segs_imu.append((_resample_linear(t_rate, aout_rate, grid), _resample_linear(t_imu, accz_imu, grid)))
        if segs_imu:
            frf_imu = welch_frf_multi(segs_imu, fs_hz=fs_hz, nperseg=nperseg_main, f_min=0.2, f_max=10.0)
            fit_imu_filtered = fit_first_order_delay(frf_imu, coh_threshold=coh_threshold)

    bat = estimate_battery_sag(tables.get("BAT", []), active_windows=sweep_windows or None)
    if bat is None:
        bat = estimate_battery_sag(tables.get("BAT", []))

    # MOTB, RCOU, DSF diagnostics during sweeps
    motb_stats = None
    motb_rows = [
        r for r in tables.get("MOTB", [])
        if not sweep_windows or any(t0 <= float(r["TimeUS"]) * 1e-6 <= t1 for t0, t1 in sweep_windows)
    ]
    if motb_rows:
        motb_stats = {
            "LiftMax_mean": round(sum(float(r["LiftMax"]) for r in motb_rows) / len(motb_rows), 4),
            "BatVolt_mean": round(sum(float(r["BatVolt"]) for r in motb_rows) / len(motb_rows), 2),
            "ThLimit_min": round(min(float(r["ThLimit"]) for r in motb_rows), 4),
            "ThrOut_mean": round(sum(float(r["ThrOut"]) for r in motb_rows) / len(motb_rows), 4),
            "ThrOut_max": round(max(float(r["ThrOut"]) for r in motb_rows), 4),
            "FailFlags_max": int(max(int(r.get("FailFlags", 0)) for r in motb_rows)),
        }

    rcou_stats = None
    rcou_rows = [
        r for r in tables.get("RCOU", [])
        if not sweep_windows or any(t0 <= float(r["TimeUS"]) * 1e-6 <= t1 for t0, t1 in sweep_windows)
    ]
    if rcou_rows:
        rcou_stats = {}
        for ch in ("C1", "C2", "C3", "C4"):
            vals = [float(r[ch]) for r in rcou_rows if ch in r]
            if vals:
                rcou_stats[ch] = {
                    "mean": round(sum(vals) / len(vals), 1),
                    "min": round(min(vals), 1),
                    "max": round(max(vals), 1),
                }

    dsf_drops = sum(int(r.get("Dp", 0)) for r in tables.get("DSF", []))
    hover_mean = (sum(u_hover_samples) / len(u_hover_samples)) if u_hover_samples else float(parms.get("MOT_THST_HOVER", 0.3377))
    hover_parm = float(parms.get("MOT_THST_HOVER", hover_mean))
    theoretical_k = 9.80665 / max(0.05, hover_parm)

    return {
        "source": source_desc,
        "n_sweeps": len(sweep_windows),
        "total_duration_s": round(sum(t1 - t0 for t0, t1 in sweep_windows), 2),
        "fs_hz": fs_hz,
        "dsf_dropped_packets": dsf_drops,
        "sids_config": sids_rows,
        "hover_throttle_mean": round(hover_mean, 4),
        "MOT_THST_HOVER_parm": round(hover_parm, 4),
        "MOT_THST_EXPO_parm": parms.get("MOT_THST_EXPO"),
        "theoretical_K_g_over_hover": round(theoretical_k, 3),
        "fit": fit_main,
        "fit_targ_to_az": fit_targ,
        "fit_aout_to_imu_accz": fit_imu_filtered,
        "per_sweep": per_sweep_info,
        "battery_sag": bat,
        "motb": motb_stats,
        "rcou_motors": rcou_stats,
    }


def update_vehicle_profile(profile_path: Path, report: dict):
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    fit = report["fit"]
    hover = report.get("MOT_THST_HOVER_parm")
    if hover is not None and 0.05 < hover < 0.85:
        data["hover_throttle"] = round(float(hover), 4)
        data.setdefault("ardupilot_recommended", {})["MOT_THST_HOVER"] = round(float(hover), 4)
        data.setdefault("controller", {})["hover_throttle"] = round(float(hover), 4)
    ps = data.setdefault("plant_sysid", {})
    ps["K_thrust_da_z_du"] = fit["K_thr_da_z_du"]
    ps["tau_thrust_s"] = fit["tau_thr_s"]
    ps["Td_thrust_raw_s"] = fit["Td_thr_s"]
    if report.get("fit_aout_to_imu_accz"):
        ps["Td_thrust_imu_s"] = report["fit_aout_to_imu_accz"]["Td_thr_s"]
    if report.get("battery_sag"):
        data["battery_R_int_mohm"] = report["battery_sag"]["R_int_mohm"]
    pend = data.setdefault("pending_identification", {})
    pend["thrust_gain_da_z_du"] = fit["K_thr_da_z_du"]
    pend["tau_thrust_s"] = fit["tau_thr_s"]
    pend["Td_thrust_s"] = fit["Td_thr_s"]
    data.setdefault("controller", {})["thrust_gain_da_z_du"] = fit["K_thr_da_z_du"]
    profile_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze ArduCopter Thrust SysID (SID_AXIS=13) log")
    parser.add_argument("input", type=Path, help="Path to log_thrust_sid13.bin or directory of CSV exports")
    parser.add_argument("--fs", type=float, default=100.0, help="Resampling frequency in Hz (default 100)")
    parser.add_argument("--coh", type=float, default=0.60, help="Minimum coherence threshold (default 0.60)")
    parser.add_argument("--update-profile", type=Path, help="Write identified thrust parameters to vehicle JSON")
    parser.add_argument("--json-out", type=Path, help="Optional JSON report output path")
    args = parser.parse_args(argv)

    report = analyze_thrust_log(args.input, fs_hz=args.fs, coh_threshold=args.coh)
    print(json.dumps(report, indent=2))
    if args.update_profile is not None:
        update_vehicle_profile(args.update_profile, report)
        print(f"Updated vehicle profile: {args.update_profile}")
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
