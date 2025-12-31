# -*- coding: utf-8 -*-
"""
Post-processing utilities for 2D OpenSees analysis.

2D Model characteristics:
- ndm = 2, ndf = 3 (Ux, Uy, Rz)
- Section deformation: [eps_axial, kappa]
- Section force: [N, M]
- Node reactions: [Rx, Ry, Mz]

Files expected in run_dir/results:
- curve_disp.out : columns (lam, dispY_mm)
- curve_load.out : columns (lam, R_Ly_N, R_My_N, R_Ry_N)
- mphi_*_def.out : columns (time, eps_axial, kappa)
- mphi_*_force.out : columns (time, N, M)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict


def _read_cols(path: Path) -> List[List[float]]:
    """Read whitespace-separated numeric columns, skipping non-numeric lines."""
    rows: List[List[float]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        try:
            rows.append([float(x) for x in parts])
        except Exception:
            continue
    return rows


def read_p_delta_2d(run_dir: str | Path, which: str = "L", pref_total_N: float | None = None) -> Tuple[List[float], List[float], Dict]:
    """Return displacement (mm) and total load (kN) for plotting P-δ.

    2D specific: reads vertical displacement (DOF 2) and vertical reactions.
    """
    run_dir = Path(run_dir)
    results_dir = run_dir / "results"

    disp_file = results_dir / "curve_disp.out"
    if not disp_file.exists():
        disp_file = results_dir / f"disp_{which}.out"

    reac_file = results_dir / "curve_load.out"
    if not reac_file.exists():
        reac_file = results_dir / "reactions.out"

    disp = _read_cols(disp_file)
    reac = _read_cols(reac_file)

    # Align by row index (step order)
    n = len(disp)
    if reac:
        n = min(n, len(reac))

    delta_mm: List[float] = []
    P_kN: List[float] = []
    P_from_lambda_kN: List[float] = []
    P_from_reac_kN: List[float] = []

    can_use_lambda = pref_total_N is not None and float(pref_total_N) > 0.0
    use_reactions = bool(reac)
    used = "reactions" if use_reactions else ("lambda" if can_use_lambda else "none")

    for i in range(n):
        drow = disp[i]
        if len(drow) < 2:
            continue

        lam = float(drow[0])
        uy = float(drow[1])
        delta_mm.append(abs(uy))  # positive magnitude

        if use_reactions:
            rrow = reac[i]
            if len(rrow) >= 4:
                RL, RM, RR = float(rrow[1]), float(rrow[2]), float(rrow[3])
                P_N = RL + RM + RR
            elif len(rrow) >= 2:
                P_N = float(rrow[1])
            else:
                P_N = 0.0
            P_from_reac_kN.append(abs(P_N) / 1000.0)
            P_kN.append(P_from_reac_kN[-1])
        else:
            if can_use_lambda:
                P_from_lambda_kN.append(abs(lam) * float(pref_total_N) / 1000.0)
                P_kN.append(P_from_lambda_kN[-1])
            else:
                P_kN.append(0.0)

    diag: Dict = {
        "disp_file": str(disp_file),
        "reac_file": str(reac_file),
        "n_steps": len(P_kN),
        "used": used,
        "mode": "2D",
    }
    if use_reactions and can_use_lambda and disp and reac:
        lam_last = float(disp[n-1][0])
        diag["P_last_lambda_kN"] = abs(lam_last) * float(pref_total_N) / 1000.0
        diag["P_last_reac_kN"] = P_from_reac_kN[-1] if P_from_reac_kN else None
        if diag["P_last_reac_kN"] is not None:
            denom = max(1e-9, abs(diag["P_last_lambda_kN"]))
            diag["P_mismatch_rel"] = abs(diag["P_last_reac_kN"] - diag["P_last_lambda_kN"]) / denom

    return delta_mm, P_kN, diag


def read_reactions_2d(run_dir: str | Path, times: List[float]) -> Tuple[List[float], List[float], List[float]]:
    """Return (R_L_kN, R_M_kN, R_R_kN) aligned to displacement step order.
    
    2D specific: reads vertical reactions (DOF 2).
    """
    run_dir = Path(run_dir)
    reac_file = run_dir / "results" / "curve_load.out"
    if not reac_file.exists():
        reac_file = run_dir / "results" / "reactions.out"

    reac = _read_cols(reac_file)
    n = min(len(times), len(reac)) if reac else 0

    RL, RM, RR = [], [], []
    for i in range(n):
        rrow = reac[i]
        if len(rrow) >= 4:
            RL.append(abs(float(rrow[1])) / 1000.0)
            RM.append(abs(float(rrow[2])) / 1000.0)
            RR.append(abs(float(rrow[3])) / 1000.0)
        else:
            RL.append(0.0)
            RM.append(0.0)
            RR.append(0.0)
    return RL, RM, RR


def _mphi_from_files_2d(def_path: Path, force_path: Path) -> dict:
    """Return moment-curvature curve from 2D section deformation & force files.

    2D format:
      deformation rows: time  eps_axial  kappa(1/mm)
      force rows:       time  N(N)       M(N·mm)
    """
    drows = _read_cols(def_path)
    frows = _read_cols(force_path)
    if not drows or not frows:
        return {"phi_1_per_mm": [], "M_kNm": []}

    n = min(len(drows), len(frows))
    phi = []
    M = []
    for i in range(n):
        d = drows[i]
        f = frows[i]
        if len(d) < 3 or len(f) < 3:
            continue
        kappa = float(d[2])  # 1/mm (column 2)
        mom = float(f[2])    # N·mm (column 2)
        phi.append(kappa)
        M.append(mom / 1.0e6)  # -> kN·m
    return {"phi_1_per_mm": phi, "M_kNm": M}


def read_mphi_2d(run_dir: str | Path) -> dict:
    """Read M-φ curves for hogging and sagging sections (2D analysis)."""
    run_dir = Path(run_dir)
    rdir = run_dir / "results"

    # Standalone section analysis curves (if present)
    sec_sag = _mphi_from_files_2d(rdir / "mphi_section_sag_def.out", rdir / "mphi_section_sag_force.out")
    sec_hog = _mphi_from_files_2d(rdir / "mphi_section_hog_def.out", rdir / "mphi_section_hog_force.out")
    has_sec_sag = len(sec_sag.get("phi_1_per_mm", [])) >= 5
    has_sec_hog = len(sec_hog.get("phi_1_per_mm", [])) >= 5

    # Per-side curves
    curves = {}
    for key in ["hog_L", "hog_R", "sag_L", "sag_R"]:
        defp = rdir / f"mphi_{key}_def.out"
        forp = rdir / f"mphi_{key}_force.out"
        curves[key] = _mphi_from_files_2d(defp, forp)

    # Use section curves if available
    if has_sec_sag:
        curves["sag_L"] = sec_sag
        curves["sag_R"] = sec_sag
    if has_sec_hog:
        curves["hog_L"] = sec_hog
        curves["hog_R"] = sec_hog

    # Combine to single hogging/sagging curves
    def _combine(a: dict, b: dict) -> dict:
        pa, pb = a.get("phi_1_per_mm", []), b.get("phi_1_per_mm", [])
        ma, mb = a.get("M_kNm", []), b.get("M_kNm", [])
        if len(pa) >= len(pb):
            return a
        return b

    hogging = _combine(curves["hog_L"], curves["hog_R"])
    sagging = _combine(curves["sag_L"], curves["sag_R"])

    return {
        "hogging": hogging,
        "sagging": sagging,
        "per_side": curves,
        "mode": "2D",
    }


def read_stress_strain_2d(run_dir: str | Path) -> dict:
    """Read stress-strain from concrete/rebar fibers (2D)."""
    run_dir = Path(run_dir)
    rdir = run_dir / "results"
    
    result = {"concrete": {}, "rebar": {}, "mode": "2D"}
    
    # Concrete stress-strain
    for prefix in ["conc_hog", "conc_sag", "concTop_hog", "concBot_hog", "concTop_sag", "concBot_sag"]:
        ss_file = rdir / f"fiber_{prefix}_ss.out"
        if ss_file.exists():
            rows = _read_cols(ss_file)
            if rows:
                eps = [r[1] for r in rows if len(r) >= 3]
                sig = [r[2] for r in rows if len(r) >= 3]
                result["concrete"][prefix] = {"strain": eps, "stress_MPa": sig}
    
    # Rebar stress-strain
    for prefix in ["rebarTop_hog", "rebarBot_hog", "rebarTop_sag", "rebarBot_sag"]:
        ss_file = rdir / f"fiber_{prefix}_ss.out"
        if ss_file.exists():
            rows = _read_cols(ss_file)
            if rows:
                eps = [r[1] for r in rows if len(r) >= 3]
                sig = [r[2] for r in rows if len(r) >= 3]
                result["rebar"][prefix] = {"strain": eps, "stress_MPa": sig}
    
    return result


def summarize_2d(run_dir: str | Path) -> dict:
    """Return a summary dict of analysis results (2D)."""
    run_dir = Path(run_dir)
    
    delta, P, diag = read_p_delta_2d(run_dir)
    
    peak_delta = max(delta) if delta else 0.0
    peak_P = max(P) if P else 0.0
    
    summary = {
        "run_dir": str(run_dir),
        "n_steps": len(delta),
        "delta_max_mm": peak_delta,
        "P_max_kN": peak_P,
        "peak_delta_mm": peak_delta,  # للتوافق مع GUI
        "peak_P_kN": peak_P,          # للتوافق مع GUI
        "mode": "2D",
    }
    
    # Reactions at max load
    if delta and P:
        idx_max = P.index(max(P))
        times = list(range(len(delta)))
        RL, RM, RR = read_reactions_2d(run_dir, times)
        if idx_max < len(RL):
            summary["R_L_kN"] = RL[idx_max]
            summary["R_M_kN"] = RM[idx_max]
            summary["R_R_kN"] = RR[idx_max]
    
    return summary
