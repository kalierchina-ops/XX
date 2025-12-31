# -*- coding: utf-8 -*-
"""
Runner for 2D OpenSees analysis.

2D Model characteristics:
- ndm = 2, ndf = 3 (Ux, Uy, Rz)
- Uses tcl_builder.py for model generation
- Uses post_2d.py for results processing

This module is completely independent from 3D analysis.
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

from .tcl_builder import build_two_span_pointload_tcl
from .post_2d import (
    read_p_delta_2d,
    read_reactions_2d,
    read_mphi_2d,
    read_stress_strain_2d,
    summarize_2d
)


def _read_disp_times_2d(run_dir: Path, which: str = "L") -> list[float]:
    """Read time column from results/disp_{which}.out safely (2D)."""
    disp_file = run_dir / "results" / f"disp_{which}.out"
    if not disp_file.exists():
        disp_file = run_dir / "results" / "curve_disp.out"
    times: list[float] = []
    try:
        for line in disp_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    times.append(float(parts[0]))
                except Exception:
                    pass
    except Exception:
        pass
    return times


def _summarize_mphi(phi_list: list, M_list: list) -> dict:
    """Summarize M-phi curve."""
    if not phi_list or not M_list:
        return {"phi_max": 0.0, "M_max": 0.0, "n_points": 0}
    return {
        "phi_max": max(abs(p) for p in phi_list) if phi_list else 0.0,
        "M_max": max(abs(m) for m in M_list) if M_list else 0.0,
        "n_points": len(phi_list)
    }


def run_opensees_2d(
    params: Dict[str, Any],
    exe_path: str | Path,
    results_root: str | Path = "results",
    tcl_library: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Run 2D OpenSees analysis.
    
    This function:
    1. Creates run directory
    2. Builds 2D TCL model using tcl_builder.py
    3. Runs OpenSees
    4. Reads results using post_2d.py
    
    Parameters:
    -----------
    params : dict
        Analysis parameters (geometry, materials, loads, etc.)
    exe_path : str or Path
        Path to OpenSees executable
    results_root : str or Path
        Root directory for results
    tcl_library : Path, optional
        Path to TCL library
        
    Returns:
    --------
    dict : Analysis results including:
        - delta_mm: displacement history
        - P_kN: load history
        - Rleft_kN, Rmid_kN, Rright_kN: reactions
        - mphi: moment-curvature data
        - stress_strain: fiber data
        - model_dim: "2D"
    """
    exe = Path(exe_path)
    if not exe.exists():
        raise FileNotFoundError(f"OpenSees executable not found: {exe}")
    
    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    
    # Create unique run directory
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = results_root / f"run_2d_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results").mkdir(exist_ok=True)
    
    # Save params with model dimension marker
    params_with_dim = params.copy()
    params_with_dim["analysis"] = params_with_dim.get("analysis", {}).copy()
    params_with_dim["analysis"]["model_dim"] = "2D"
    (run_dir / "meta.json").write_text(json.dumps(params_with_dim, indent=2), encoding="utf-8")
    
    # Build 2D TCL model
    tcl_path = run_dir / "model.tcl"
    print(f"[2D Analysis] Building TCL model...")
    build_info = build_two_span_pointload_tcl(params, str(tcl_path))
    
    print(f"[2D Analysis] TCL file: {tcl_path}")
    print(f"[2D Analysis] Run directory: {run_dir}")
    print(f"[2D Analysis] Running OpenSees...")
    
    # Setup environment
    env = os.environ.copy()
    if tcl_library:
        env["TCL_LIBRARY"] = str(tcl_library)
    env["RESULTS_DIR"] = str((run_dir / "results").resolve())
    
    # Run OpenSees
    proc = subprocess.run(
        [str(exe.resolve()), "model.tcl"],
        cwd=str(run_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    
    # Save logs
    (run_dir / "opensees_stdout.txt").write_text(proc.stdout or "", encoding="utf-8")
    (run_dir / "opensees_stderr.txt").write_text(proc.stderr or "", encoding="utf-8")
    
    # Run standalone M-φ scripts if they exist
    for extra_tcl in ("mphi_section_sag.tcl", "mphi_section_hog.tcl"):
        extra_path = run_dir / extra_tcl
        if extra_path.exists():
            try:
                subprocess.run(
                    [str(exe), str(extra_path)],
                    cwd=str(run_dir),
                    capture_output=True,
                    text=True,
                    timeout=60,
                    env=env,
                )
            except Exception:
                pass
    
    print(f"[2D Analysis] Return code: {proc.returncode}")
    if proc.stderr:
        print(f"[2D Analysis] STDERR:\n{proc.stderr[:500]}")
    
    # Check for errors
    if proc.returncode != 0:
        raise RuntimeError(
            f"2D OpenSees analysis failed (return code {proc.returncode}).\n"
            f"Check: {run_dir / 'opensees_stdout.txt'}"
        )
    
    # Check output files
    disp_file = run_dir / "results" / "curve_disp.out"
    if not disp_file.exists():
        disp_file = run_dir / "results" / "disp_L.out"
    if not disp_file.exists():
        results_folder = run_dir / "results"
        if results_folder.exists():
            files = list(results_folder.iterdir())
            print(f"[2D Analysis] Files in results: {[f.name for f in files]}")
        raise RuntimeError(
            f"2D OpenSees ran but no output files created.\n"
            f"Run dir: {run_dir}"
        )
    
    # Check if analysis produced meaningful results
    disp_content = disp_file.read_text().strip()
    n_lines = len(disp_content.split('\n')) if disp_content else 0
    print(f"[2D Analysis] Output has {n_lines} data lines")
    
    if n_lines < 2:
        stdout_content = (run_dir / "opensees_stdout.txt").read_text()
        error_msg = "2D Analysis failed at first step (convergence issue).\n"
        if "WARNING" in stdout_content:
            warnings = [line for line in stdout_content.split('\n') if 'WARNING' in line]
            error_msg += f"Warnings: {warnings[:5]}\n"
        raise RuntimeError(error_msg)
    
    # Read results using 2D post-processor
    try:
        load_span = str(params.get("analysis", {}).get("load_span", "Left")).strip().lower()
        n_load_nodes = 2 if load_span.startswith("b") else 1
        pref_total_N = float(n_load_nodes) * 1.0
        
        delta_mm, P_kN, pdiag = read_p_delta_2d(run_dir, which="L", pref_total_N=pref_total_N)
        delta_mm = [abs(x) for x in delta_mm]
        
        disp_times = _read_disp_times_2d(run_dir, which="L")
        if disp_times:
            Rl_kN, Rm_kN, Rr_kN = read_reactions_2d(run_dir, disp_times)
        else:
            Rl_kN, Rm_kN, Rr_kN = ([], [], [])
        
        mphi = read_mphi_2d(run_dir)
        stress_strain = read_stress_strain_2d(run_dir)
        summ = summarize_2d(run_dir)
        
    except Exception as e:
        raise RuntimeError(f"Failed to read 2D results: {e}\nCheck: {run_dir}")
    
    # M-phi summary
    hog = mphi.get('hogging', {}) or {}
    sag = mphi.get('sagging', {}) or {}
    hog_s = _summarize_mphi(hog.get('phi_1_per_mm', []), hog.get('M_kNm', []))
    sag_s = _summarize_mphi(sag.get('phi_1_per_mm', []), sag.get('M_kNm', []))
    
    out = {
        "run_dir": str(run_dir),
        "tcl_path": str(tcl_path),
        "model_dim": "2D",
        "delta_mm": delta_mm,
        "P_kN": P_kN,
        "pdiag": pdiag,
        "Rleft_kN": Rl_kN,
        "Rmid_kN": Rm_kN,
        "Rright_kN": Rr_kN,
        "mphi": mphi,
        "stress_strain": stress_strain,
        "mphi_hog_summary": hog_s,
        "mphi_sag_summary": sag_s,
        "node_ids": build_info.get("node_ids", {}),
        "coords": build_info.get("x", {}),
        "opensees_returncode": proc.returncode,
    }
    out.update(summ)
    
    print(f"[2D Analysis] Completed successfully!")
    print(f"[2D Analysis] Max deflection: {max(delta_mm) if delta_mm else 0:.2f} mm")
    print(f"[2D Analysis] Max load: {max(P_kN) if P_kN else 0:.2f} kN")
    
    return out
