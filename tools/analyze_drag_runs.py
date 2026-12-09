#!/usr/bin/env python3
"""Automated Drag Runs analyzer for ArduCopter ALT_HOLD speed & coast-down flights.

Processes log_drag_runs.bin (via optional pymavlink) or CSV directory (ATT, GPS, XKF1, IMU,
RATE, CTUN, BAT, PARM) to:
  1. Detect steady-state outbound/return pitch & roll runs + free coast-down segments.
  2. Cancel ambient wind via opposite-heading paired runs.
  3. Estimate forward & lateral CdA [m^2], quadratic drag k_d/m [1/m], V_max(theta) curve.
  4. Compute ArduPilot EKF3 parameters: EK3_DRAG_BCOEF_X, EK3_DRAG_BCOEF_Y, EK3_DRAG_MCOEF.
  5. Optionally update configs/vehicle_quad_x_615_siyi_n7.json (including pn_guidance.drag_coeff).

Pure Python 3.9+ stdlib (zero third-party dependencies required for CSV mode).
"""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def load_messages(input_path: Path):
    tables = {}
    if input_path.is_dir():
        for csv_path in sorted(input_path.glob("*.csv")):
            name = csv_path.stem.upper()
            rows = []
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    parsed = {}
                    for k, v in row.items():
                        if k is None or v is None:
                            continue
                        kc = k.strip()
                        try:
                            parsed[kc] = float(v)
                        except ValueError:
                            parsed[kc] = v.strip()
                    rows.append(parsed)
            tables[name] = rows
        return tables

    if input_path.suffix.lower() == ".bin":
        try:
            from pymavlink import DFReader
        except ImportError as exc:
            raise RuntimeError(
                "pymavlink is required to read raw .bin logs directly; export CSVs "
                "(PARM, ATT, GPS, XKF1, IMU, RATE, CTUN, BAT) or install pymavlink."
            ) from exc
        log = DFReader.DFReader_binary(str(input_path))
        wanted = {"PARM", "ATT", "GPS", "XKF1", "IMU", "RATE", "CTUN", "BAT"}
        while True:
            msg = log.recv_match(type=list(wanted))
            if msg is None:
                break
            mtype = msg.get_type()
            tables.setdefault(mtype, []).append(msg.to_dict())
        return tables

    raise ValueError(f"Unsupported input path: {input_path}")


def _interp_series(times, values, target_t):
    lo, hi = 0, len(times) - 1
    if target_t <= times[0]:
        return values[0]
    if target_t >= times[-1]:
        return values[-1]
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if times[mid] <= target_t:
            lo = mid
        else:
            hi = mid
    frac = (target_t - times[lo]) / max(1e-12, times[hi] - times[lo])
    return values[lo] + frac * (values[hi] - values[lo])


def _extract_body_velocity_samples(tables):
    """Build synchronized timeline of (t, roll_deg, pitch_deg, yaw_deg, vx_body, vy_body, v_horiz)."""
    att_rows = tables.get("ATT", [])
    xkf_rows = tables.get("XKF1", [])
    gps_rows = tables.get("GPS", [])
    if not att_rows:
        raise ValueError("Missing ATT messages in drag log")

    if xkf_rows and "VN" in xkf_rows[0] and "VE" in xkf_rows[0]:
        vel_rows = [r for r in xkf_rows if int(r.get("C", 0)) == 0] or xkf_rows
        t_v = [float(r["TimeUS"]) * 1e-6 for r in vel_rows]
        vn = [float(r["VN"]) for r in vel_rows]
        ve = [float(r["VE"]) for r in vel_rows]
    elif gps_rows and "Spd" in gps_rows[0] and "GCrs" in gps_rows[0]:
        t_v = [float(r["TimeUS"]) * 1e-6 for r in gps_rows]
        vn = [float(r["Spd"]) * math.cos(math.radians(float(r["GCrs"]))) for r in gps_rows]
        ve = [float(r["Spd"]) * math.sin(math.radians(float(r["GCrs"]))) for r in gps_rows]
    else:
        raise ValueError("Missing XKF1 (VN/VE) or GPS (Spd/GCrs) velocity messages")

    samples = []
    for r in att_rows:
        t = float(r["TimeUS"]) * 1e-6
        if t < t_v[0] or t > t_v[-1]:
            continue
        roll_deg = float(r["Roll"])
        pitch_deg = float(r["Pitch"])
        yaw_deg = float(r["Yaw"])
        v_n = _interp_series(t_v, vn, t)
        v_e = _interp_series(t_v, ve, t)
        psi = math.radians(yaw_deg)
        # Rotate NED horizontal velocity into heading-aligned body frame (+X forward, +Y right)
        vx_b = v_n * math.cos(psi) + v_e * math.sin(psi)
        vy_b = -v_n * math.sin(psi) + v_e * math.cos(psi)
        samples.append({
            "t": t,
            "roll_deg": roll_deg,
            "pitch_deg": pitch_deg,
            "yaw_deg": yaw_deg,
            "vx_b": vx_b,
            "vy_b": vy_b,
            "v_horiz": math.hypot(vx_b, vy_b),
        })
    return samples


def _detect_runs(samples, axis: str, min_tilt_deg: float = 10.0, min_dur_s: float = 2.0):
    """Detect steady-state forward (pitch < -min_tilt) or lateral (|roll| > min_tilt) runs."""
    runs = []
    cur = []

    def is_active(s):
        if axis == "forward":
            return (-s["pitch_deg"]) >= min_tilt_deg and abs(s["roll_deg"]) < 8.0 and s["vx_b"] > 2.5
        return abs(s["roll_deg"]) >= min_tilt_deg and abs(s["pitch_deg"]) < 8.0 and abs(s["vy_b"]) > 2.0

    for s in samples:
        if is_active(s):
            cur.append(s)
        else:
            if cur and (cur[-1]["t"] - cur[0]["t"]) >= min_dur_s:
                runs.append(cur)
            cur = []
    if cur and (cur[-1]["t"] - cur[0]["t"]) >= min_dur_s:
        runs.append(cur)

    summaries = []
    for seg in runs:
        # Use steady second half of each run (after initial acceleration transient)
        half = seg[len(seg) // 2:]
        if len(half) < 3:
            half = seg
        tilt_deg = (
            statistics.median(-s["pitch_deg"] for s in half)
            if axis == "forward"
            else statistics.median(abs(s["roll_deg"]) for s in half)
        )
        speed = (
            statistics.median(s["vx_b"] for s in half)
            if axis == "forward"
            else statistics.median(abs(s["vy_b"]) for s in half)
        )
        # Travel heading in world frame
        if axis == "forward":
            heading = statistics.median(s["yaw_deg"] for s in half)
        else:
            sign = 1.0 if statistics.median(s["roll_deg"] for s in half) >= 0 else -1.0
            heading = _wrap_deg(statistics.median(s["yaw_deg"] for s in half) + sign * 90.0)
        summaries.append({
            "axis": axis,
            "t_start": round(seg[0]["t"], 2),
            "t_end": round(seg[-1]["t"], 2),
            "duration_s": round(seg[-1]["t"] - seg[0]["t"], 2),
            "tilt_deg": tilt_deg,
            "speed_m_s": speed,
            "heading_deg": heading,
        })
    return summaries


def _pair_opposite_runs(runs, max_tilt_diff_deg: float = 5.0, heading_tol_deg: float = 35.0):
    """Pair outbound & return runs (heading diff ~ 180 deg) to cancel ambient wind."""
    used = set()
    paired = []
    for i, a in enumerate(runs):
        if i in used:
            continue
        best_j = None
        best_err = 1e9
        for j in range(i + 1, len(runs)):
            if j in used:
                continue
            b = runs[j]
            h_diff = abs(abs(_wrap_deg(a["heading_deg"] - b["heading_deg"])) - 180.0)
            t_diff = abs(a["tilt_deg"] - b["tilt_deg"])
            if h_diff <= heading_tol_deg and t_diff <= max_tilt_diff_deg:
                score = h_diff + 3.0 * t_diff
                if score < best_err:
                    best_err = score
                    best_j = j
        if best_j is not None:
            used.add(i)
            used.add(best_j)
            b = runs[best_j]
            v_air = 0.5 * (a["speed_m_s"] + b["speed_m_s"])
            v_wind = 0.5 * abs(a["speed_m_s"] - b["speed_m_s"])
            tilt_avg = 0.5 * (a["tilt_deg"] + b["tilt_deg"])
            paired.append({
                "tilt_deg": round(tilt_avg, 2),
                "v_air_m_s": round(v_air, 3),
                "wind_along_m_s": round(v_wind, 3),
                "paired": True,
            })
        else:
            paired.append({
                "tilt_deg": round(a["tilt_deg"], 2),
                "v_air_m_s": round(a["speed_m_s"], 3),
                "wind_along_m_s": None,
                "paired": False,
            })
    return paired


def _detect_coastdown_kd_over_m(samples, min_speed_m_s: float = 4.0):
    """Extract quadratic drag k_d/m from free level coast-downs (|pitch|,|roll| < 4 deg)."""
    segs = []
    cur = []
    for s in samples:
        if abs(s["pitch_deg"]) < 4.0 and abs(s["roll_deg"]) < 4.0 and s["vx_b"] >= min_speed_m_s:
            cur.append(s)
        else:
            if len(cur) >= 5 and (cur[-1]["t"] - cur[0]["t"]) >= 1.0:
                segs.append(cur)
            cur = []
    if len(cur) >= 5 and (cur[-1]["t"] - cur[0]["t"]) >= 1.0:
        segs.append(cur)

    # For dv/dt = -(k_d/m) v^2 => 1/v(t) - 1/v(0) = (k_d/m) * t
    est = []
    for seg in segs:
        t0 = seg[0]["t"]
        ts = [s["t"] - t0 for s in seg]
        inv_v = [1.0 / max(0.5, s["vx_b"]) for s in seg]
        mt = sum(ts) / len(ts)
        my = sum(inv_v) / len(inv_v)
        den = sum((t - mt) ** 2 for t in ts)
        if den > 1e-6:
            slope = sum((t - mt) * (y - my) for t, y in zip(ts, inv_v)) / den
            if slope > 0.001:
                est.append(slope)
    return statistics.median(est) if est else None


def _fit_drag_axis(obs, mass_kg: float, rho: float):
    """Fit both pure quadratic (k_d/m) and combined linear+quadratic (m_coef, B_coef)."""
    g = 9.80665
    if not obs:
        return None

    # Prefer wind-cancelled paired points if available
    pts = [p for p in obs if p["paired"]] or obs

    # 1. Pure quadratic fit: g*tan(theta) = (k_d/m) * V^2 -> least squares through origin
    num_q = sum((g * math.tan(math.radians(p["tilt_deg"]))) * (p["v_air_m_s"] ** 2) for p in pts)
    den_q = sum(p["v_air_m_s"] ** 4 for p in pts)
    kd_over_m_quad = num_q / max(1e-9, den_q)

    # 2. Combined rotor momentum drag (m_coef * V) + bluff drag ((k_d/m) * V^2) when >= 2 speeds
    m_coef = 0.0
    kd_over_m_comb = kd_over_m_quad
    if len(pts) >= 2:
        # Normal equations for y = c1 * v + c2 * v^2 where y = g * tan(theta)
        s2 = sum(p["v_air_m_s"] ** 2 for p in pts)
        s3 = sum(p["v_air_m_s"] ** 3 for p in pts)
        s4 = sum(p["v_air_m_s"] ** 4 for p in pts)
        sy1 = sum((g * math.tan(math.radians(p["tilt_deg"]))) * p["v_air_m_s"] for p in pts)
        sy2 = num_q
        det = s2 * s4 - s3 * s3
        if det > 1e-6:
            c1 = (s4 * sy1 - s3 * sy2) / det
            c2 = (-s3 * sy1 + s2 * sy2) / det
            if c1 >= 0.0 and c2 > 0.002:
                m_coef = c1
                kd_over_m_comb = c2

    cda_m2 = (2.0 * mass_kg * kd_over_m_comb) / rho
    bcoef = mass_kg / max(1e-6, cda_m2)  # ArduPilot EK3_DRAG_BCOEF = m / (Cd * A) [kg/m^2]

    # V_max(theta) curve solving c2*V^2 + c1*V - g*tan(theta) = 0
    vmax_curve = {}
    for deg in (15, 20, 30, 40, 45):
        rhs = g * math.tan(math.radians(deg))
        disc = m_coef * m_coef + 4.0 * kd_over_m_comb * rhs
        v_pred = (-m_coef + math.sqrt(max(0.0, disc))) / (2.0 * max(1e-6, kd_over_m_comb))
        vmax_curve[f"{deg}_deg"] = round(v_pred, 2)

    return {
        "n_points": len(pts),
        "paired_count": sum(1 for p in pts if p["paired"]),
        "kd_over_m_quad_1_m": round(kd_over_m_quad, 5),
        "kd_over_m_bluff_1_m": round(kd_over_m_comb, 5),
        "CdA_m2": round(cda_m2, 4),
        "EK3_DRAG_BCOEF": round(bcoef, 2),
        "EK3_DRAG_MCOEF_est": round(m_coef, 4),
        "V_max_m_s": vmax_curve,
        "points": pts,
    }


def analyze_drag_log(input_path: Path, mass_kg: float = 2.27, rho: float = 1.225):
    tables = load_messages(input_path)
    samples = _extract_body_velocity_samples(tables)

    fwd_runs = _detect_runs(samples, "forward")
    lat_runs = _detect_runs(samples, "lateral")
    fwd_paired = _pair_opposite_runs(fwd_runs)
    lat_paired = _pair_opposite_runs(lat_runs)

    fwd_fit = _fit_drag_axis(fwd_paired, mass_kg=mass_kg, rho=rho)
    lat_fit = _fit_drag_axis(lat_paired, mass_kg=mass_kg, rho=rho)
    coast_kd = _detect_coastdown_kd_over_m(samples)

    ek3_mcoef = 0.0
    mcoefs = [f["EK3_DRAG_MCOEF_est"] for f in (fwd_fit, lat_fit) if f is not None and f["EK3_DRAG_MCOEF_est"] > 0]
    if mcoefs:
        ek3_mcoef = round(sum(mcoefs) / len(mcoefs), 4)

    return {
        "mass_kg": mass_kg,
        "air_density_kg_m3": rho,
        "forward": fwd_fit,
        "lateral": lat_fit,
        "coastdown_kd_over_m_1_m": round(coast_kd, 5) if coast_kd is not None else None,
        "recommended_ardupilot": {
            "EK3_DRAG_BCOEF_X": fwd_fit["EK3_DRAG_BCOEF"] if fwd_fit else 0.0,
            "EK3_DRAG_BCOEF_Y": lat_fit["EK3_DRAG_BCOEF"] if lat_fit else 0.0,
            "EK3_DRAG_MCOEF": ek3_mcoef,
        },
        "recommended_pn_drag_coeff": (
            fwd_fit["kd_over_m_quad_1_m"]
            if fwd_fit is not None
            else (round(coast_kd, 5) if coast_kd is not None else None)
        ),
    }


def update_vehicle_profile(profile_path: Path, report: dict):
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    pend = data.setdefault("pending_identification", {})
    if report["forward"] is not None:
        pend["CdA_forward_m2"] = report["forward"]["CdA_m2"]
    if report["lateral"] is not None:
        pend["CdA_lateral_m2"] = report["lateral"]["CdA_m2"]
    rec = report["recommended_ardupilot"]
    pend["EK3_DRAG_BCOEF_X"] = rec["EK3_DRAG_BCOEF_X"]
    pend["EK3_DRAG_BCOEF_Y"] = rec["EK3_DRAG_BCOEF_Y"]
    pend["EK3_DRAG_MCOEF"] = rec["EK3_DRAG_MCOEF"]

    if report["recommended_pn_drag_coeff"] is not None:
        data.setdefault("pn_guidance", {})["drag_coeff"] = report["recommended_pn_drag_coeff"]

    profile_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze ArduCopter ALT_HOLD drag runs log")
    parser.add_argument("input", type=Path, help="Path to log_drag_runs.bin or directory of CSV exports")
    parser.add_argument("--mass", type=float, default=2.27, help="Vehicle takeoff mass in kg (default 2.27)")
    parser.add_argument("--rho", type=float, default=1.225, help="Air density in kg/m^3 (default 1.225)")
    parser.add_argument("--update-profile", type=Path, help="Write identified drag parameters to vehicle JSON")
    parser.add_argument("--json-out", type=Path, help="Optional JSON report output path")
    args = parser.parse_args(argv)

    report = analyze_drag_log(args.input, mass_kg=args.mass, rho=args.rho)
    print(json.dumps(report, indent=2))
    if args.update_profile is not None:
        update_vehicle_profile(args.update_profile, report)
        print(f"Updated vehicle profile: {args.update_profile}")
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
