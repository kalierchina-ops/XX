# -*- coding: utf-8 -*-
"""
Main runner that dispatches to 2D or 3D analysis based on model_dim parameter.

This module:
- Locates OpenSees executable
- Sets up TCL library
- Dispatches to runner_2d.py or runner_3d.py based on checkbox setting

2D Analysis (default):
- ndm=2, ndf=3
- Uses tcl_builder.py + post_2d.py

3D Analysis (when checkbox enabled):
- ndm=3, ndf=6
- Uses tcl_builder_3d.py + post_3d.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

# Import 2D and 3D runners
from .runner_2d import run_opensees_2d
from .runner_3d import run_opensees_3d

# Legacy imports for backwards compatibility
from .tcl_builder import build_two_span_pointload_tcl
from .tcl_builder_3d import build_two_span_pointload_tcl_3d
from .post_2d import read_p_delta_2d, read_reactions_2d, read_mphi_2d, read_stress_strain_2d, summarize_2d
from .post_3d import read_p_delta_3d, read_reactions_3d, read_mphi_3d, summarize_3d
from .post import read_p_delta, read_reactions_aligned, summarize, read_mphi, summarize_mphi, read_stress_strain

def _read_disp_times(run_dir: Path, which: str = "L") -> list[float]:
    """Read time column from results/disp_{which}.out safely."""
    disp_file = run_dir / "results" / f"disp_{which}.out"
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



class OpenSeesNotFound(Exception):
    pass


def _has_consecutive_duplicate_parts(p: Path) -> bool:
    parts = [str(x).lower() for x in p.parts]
    for i in range(1, len(parts)):
        if parts[i] == parts[i-1]:
            return True
    return False


def _windows_path_guard(project_root: Path, results_dir: Path) -> None:
    # Windows MAX_PATH and long-path quirks often break Tcl 'open' and file creation
    if os.name != "nt":
        return
    # Heuristic thresholds (keep comfortably under 260)
    if len(str(results_dir)) > 200 or _has_consecutive_duplicate_parts(project_root):
        raise RuntimeError(
            "Windows path issue detected. Your project appears to be extracted into a deep/nested folder, "
            "so OpenSees cannot create output files.\n\n"
            "Fix:\n"
            "  1) Extract the ZIP to a SHORT path (example):  B:\\BeamApp\\BeamApp_v14\\\n"
            "  2) Make sure you run run_gui.bat from that folder (NOT from inside results).\n\n"
            f"Detected project root:\n  {project_root}\n"
            f"Detected results dir:\n  {results_dir}\n"
        )


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read_cfg_opensees_exe(cfg_path: Path) -> Optional[Path]:
    if not cfg_path.exists():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    exe = None
    if isinstance(cfg, dict):
        exe = (cfg.get("opensees") or {}).get("exe")
        if not exe:
            exe = cfg.get("opensees_exe")
    if not exe:
        return None
    p = Path(str(exe)).expanduser()
    return p


def _find_opensees_exe(root: Path, exe_path: Optional[str] = None) -> Path:
    """Find OpenSees executable."""
    # 0) User-provided path
    if exe_path:
        p = Path(exe_path).expanduser()
        if p.exists():
            return p
    
    # 1) config.json
    cfg_exe = _read_cfg_opensees_exe(root / "inputs" / "config.json")
    if cfg_exe and cfg_exe.exists():
        return cfg_exe

    # 2) bundled / local common locations
    candidates = [
        root / "opensees" / "OpenSees.exe",
        root / "opensees" / "bin" / "OpenSees.exe",
        root / "OpenSees" / "OpenSees.exe",
        root / "OpenSees" / "bin" / "OpenSees.exe",
        root / "bin" / "OpenSees.exe",
        root / "OpenSees.exe",
    ]
    for c in candidates:
        if c.exists():
            print(f"[OpenSees] Found: {c}")
            return c

    # 3) PATH
    which = shutil.which("OpenSees.exe") or shutil.which("OpenSees")
    if which:
        return Path(which)

    raise OpenSeesNotFound(
        "OpenSees executable not found.\n"
        "Fix options:\n"
        "  A) Put OpenSees folder in project:\n"
        "     - <project>/opensees/OpenSees.exe\n"
        "     - <project>/opensees/lib/tcl8.6/init.tcl\n"
        "  B) Or set path in Analysis tab\n"
        "  C) Or add OpenSees to your system PATH."
    )


def _infer_opensees_root_and_tcl_library(exe: Path) -> Tuple[Path, Optional[Path]]:
    """
    Given path to OpenSees.exe, return:
      - opensees_root: folder that contains lib/ (usually exe.parent.parent if exe is in bin/)
      - tcl_library: folder containing init.tcl (e.g., <root>/lib/tcl8.6)
    """
    exe = exe.resolve()
    exe_str = str(exe)
    # Heuristic: if exe is under .../bin/OpenSees.exe then root is .../
    opensees_root = exe.parent
    if exe.parent.name.lower() == "bin":
        opensees_root = exe.parent.parent

    lib_root = opensees_root / "lib"
    tcl_lib = None
    if lib_root.exists():
        # Search for lib/tcl8.6* that contains init.tcl
        for cand in sorted(lib_root.glob("tcl8.6*")):
            if (cand / "init.tcl").exists():
                tcl_lib = cand
                break
        # Some distributions use lib/tcl8.6 (folder) and put init.tcl in .../tcl8.6
        if tcl_lib is None:
            cand = lib_root / "tcl8.6"
            if (cand / "init.tcl").exists():
                tcl_lib = cand

    return opensees_root, tcl_lib


def run_opensees(
    tcl_relpath: str,
    *,
    required_outputs: Optional[list[str]] = None,
    stdout_name: str = "opensees_stdout.txt",
    stderr_name: str = "opensees_stderr.txt",
) -> None:
    """Run an OpenSees Tcl script and verify expected outputs.

    Parameters
    ----------
    tcl_relpath:
        Project-relative path to the Tcl script (e.g., "tcl/model.tcl").
    required_outputs:
        Filenames expected to be created under results/. If None, defaults to
        ["curve_disp.out", "curve_load.out"].
    stdout_name / stderr_name:
        Filenames for captured stdout/stderr under results/.
    """
    root = project_root()
    exe = _find_opensees_exe(root)
    opensees_root, tcl_library = _infer_opensees_root_and_tcl_library(exe)

    tcl = (root / tcl_relpath).resolve()
    if not tcl.exists():
        raise FileNotFoundError(f"Tcl model not found: {tcl}")

    results_dir = (root / "results").resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    if required_outputs is None:
        required_outputs = ["curve_disp.out", "curve_load.out"]

    # Clean old key outputs (avoid reading stale results)
    to_clean = set(required_outputs + [stdout_name, stderr_name])
    for fn in to_clean:
        p = results_dir / fn
        if p.exists():
            try:
                p.unlink()
            except Exception:
                pass

    stdout_path = results_dir / stdout_name
    stderr_path = results_dir / stderr_name

    # Ensure log files exist even if OpenSees crashes early
    try:
        stdout_path.write_text('', encoding='utf-8')
        stderr_path.write_text('', encoding='utf-8')
    except Exception:
        pass

    env = os.environ.copy()
    env["RESULTS_DIR"] = str(results_dir)
    env["TCL_DIR"] = str((root / "tcl").resolve())
    if tcl_library:
        env["TCL_LIBRARY"] = str(tcl_library)

    # Run OpenSees
    p = subprocess.run(
        [str(exe), str(tcl)],
        cwd=str(opensees_root),
        env=env,
        capture_output=True,
        text=True,
    )

    stdout_path.write_text(p.stdout or "", encoding="utf-8", errors="ignore")
    stderr_path.write_text(p.stderr or "", encoding="utf-8", errors="ignore")

    # Hard failure if process returned error code
    if p.returncode != 0:
        raise RuntimeError(
            f"OpenSees failed (return code {p.returncode}).\n\nCheck:\n  {stdout_path}\n  {stderr_path}"
        )

    # Required outputs (files written by Tcl)
    missing = [f for f in required_outputs if not (results_dir / f).exists() or (results_dir / f).stat().st_size == 0]
    if missing:
        raise RuntimeError(
            "OpenSees ran, but required output files were not created (or empty):\n"
            + "\n".join(missing)
            + "\n\nCheck:\n  "
            + str(stdout_path)
            + "\n  "
            + str(stderr_path)
        )


def run_opensees_case(params: dict, exe_path: Optional[str] = None, results_root: str = "results") -> dict:
    """
    Build and run OpenSees analysis for bridge joint.
    
    This function dispatches to either run_opensees_2d() or run_opensees_3d()
    based on the model_dim parameter.
    
    Parameters
    ----------
    params : dict
        Analysis parameters (beam, materials, rebar, etc.)
        params['analysis']['model_dim'] determines 2D or 3D:
        - "2D" (default): Uses 2D analysis (ndm=2, ndf=3)
        - "3D": Uses 3D analysis (ndm=3, ndf=6)
    exe_path : str, optional
        Path to OpenSees.exe (if not provided, will search automatically)
    results_root : str
        Root folder for results
        
    Returns
    -------
    dict
        Results including delta_mm, P_kN, run_dir, model_dim, etc.
    """
    # Find OpenSees executable
    root = project_root()
    exe = _find_opensees_exe(root, exe_path)
    opensees_root, tcl_library = _infer_opensees_root_and_tcl_library(exe)
    
    print(f"[OpenSees] Executable: {exe}")
    print(f"[OpenSees] Root folder: {opensees_root}")
    print(f"[OpenSees] TCL_LIBRARY: {tcl_library}")
    
    # Determine model dimension
    model_dim = str((params.get('analysis', {}) or {}).get('model_dim', '2D')).upper()
    
    # Dispatch to appropriate runner
    if model_dim in ('3D', 'NDM3', '3'):
        print(f"[OpenSees] Using 3D Analysis (ndm=3, ndf=6)")
        return run_opensees_3d(
            params=params,
            exe_path=exe,
            results_root=results_root,
            tcl_library=tcl_library
        )
    else:
        print(f"[OpenSees] Using 2D Analysis (ndm=2, ndf=3)")
        return run_opensees_2d(
            params=params,
            exe_path=exe,
            results_root=results_root,
            tcl_library=tcl_library
        )
