
# -*- coding: utf-8 -*-
"""OpenSees Tcl builder for a 2D PCBBSC two-span beam with an epoxy joint layer.

This model follows the user's requested physical meaning:
- Two RC spans separated by a short *epoxy layer* around the middle support (Option A).
  Concrete ends at the two epoxy faces (xJL and xJR); there is **no empty void**.
- The epoxy layer is represented by two short elastic beam elements (left half / right half)
  connected through the middle support node at the epoxy mid-thickness.
- A U-shaped steel plate is modeled as a *separate* longitudinal beam line (plate elements)
  located above the RC centroid (effective centroid of the U-plate cross-section).
- Load transfer between the steel plate and RC is provided by discrete bolt/anchor links
  (twoNodeLink) with shear + tension components.

Notes:
- This is a 2D representation (x-y plane). Bolts/anchors patterns that are actually in z
  are represented via multiplicity factors (pattern entries 1/2).
- Concrete is modeled with a standard nonlinear Concrete02; steel with Steel02.
- RC sections are fiber sections (rectangular patch + rebar layers).

Outputs:
- results/disp_L.out, results/disp_R.out : time, vertical displacement at midspan nodes
- results/reactions.out : time, reactions at the three supports (vertical dof)
- results/rotations.out : time, rotations at joint faces + mid support + plate at mid support

"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def _parse_pattern_list(pat) -> List[int]:
    if pat is None:
        return []
    if isinstance(pat, (list, tuple)):
        out = []
        for x in pat:
            try:
                v = int(x)
            except Exception:
                continue
            if v in (1, 2):
                out.append(v)
        return out
    s = str(pat)
    out = []
    for t in s.replace(';', ',').split(','):
        t = t.strip()
        if not t:
            continue
        try:
            v = int(t)
        except Exception:
            continue
        if v in (1, 2):
            out.append(v)
    return out


def _u_plate_section_props(b: float, h: float, t_top: float, t_side: float) -> Tuple[float, float, float]:
    """Return (A, Iz, y_c) for a U-plate cross-section about its own centroid.

    Coordinates: y=0 at RC centroid; positive upward.
    - Top plate is above concrete: centroid at y_top = h/2 + t_top/2
    - Side plates run along the concrete depth h: centroid at y_side = 0

    Iz is about z-axis (out of plane), i.e., bending in x-y.
    """
    W = b + 2.0 * t_side
    A_top = W * t_top
    A_side = h * t_side
    y_top = h / 2.0 + t_top / 2.0
    y_side = 0.0
    A_tot = A_top + 2.0 * A_side
    if A_tot <= 0:
        return 1.0, 1.0, 0.0
    y_c = (A_top * y_top + 2.0 * A_side * y_side) / A_tot

    # Local Iz of rectangles about their own centroid axes
    Iz_top_local = (W * (t_top ** 3)) / 12.0
    Iz_side_local = (t_side * (h ** 3)) / 12.0

    Iz = Iz_top_local + A_top * (y_top - y_c) ** 2
    Iz += 2.0 * (Iz_side_local + A_side * (y_side - y_c) ** 2)

    return A_tot, Iz, y_c


def _bolt_spring_props(d: float, E: float, fy: float, L_eff: float, nu: float = 0.30) -> Dict[str, float]:
    """Compute stiffness and capacities per bolt (2D surrogate).

    - Axial stiffness kN/mm is not used; we keep N/mm.
    - Shear stiffness uses G = E/(2(1+nu)).
    - Tension yield uses fy*Ab.
    - Shear yield uses 0.6*fy*Ab.
    """
    Ab = math.pi * (d ** 2) / 4.0
    L = max(float(L_eff), 1.0)
    G = E / (2.0 * (1.0 + nu))
    k_ax = E * Ab / L
    k_sh = G * Ab / L
    Py = fy * Ab
    Vy = 0.60 * fy * Ab
    return {"Ab": Ab, "k_ax": k_ax, "k_sh": k_sh, "Py": Py, "Vy": Vy}



def _mander_confined_concrete(
    fc: float,
    epsc0: float,
    b: float,
    h: float,
    cover: float,
    stir_d: float,
    s: float,
    fyh: float,
    legs_x: int,
    legs_y: int,
) -> dict:
    """Compute confined concrete parameters using a practical Mander-style model (rectangular ties).

    Inputs:
      fc    : unconfined compressive strength magnitude (MPa, positive)
      epsc0 : strain at fc (negative)
      b,h   : section width/depth (mm)
      cover : clear cover to the *surface* of the first longitudinal bar layer (mm)
      stir_d: stirrup bar diameter (mm)
      s     : stirrup spacing (mm)
      fyh   : stirrup yield strength (MPa)
      legs_x, legs_y : number of effective legs in each direction

    Returns dict with magnitudes (positive) and strains (negative):
      {"fcc":..., "epscc0":..., "epsccu":..., "fcu":..., "ke":..., "fl":...}
    """
    # Core dimensions to centerline of stirrups.
    # With the app convention for 'cover' (to bar surface), approximate the
    # distance from face to hoop centerline as (cover - stir_d/2), assuming the
    # longitudinal bar sits directly inside the hoop.
    ccl = max(0.0, cover - stir_d / 2.0)
    bc = max(b - 2.0 * ccl, 1.0)
    hc = max(h - 2.0 * ccl, 1.0)

    # Transverse steel area per leg
    Ash_leg = math.pi * (stir_d ** 2) / 4.0
    Ashx = max(int(legs_x), 0) * Ash_leg
    Ashy = max(int(legs_y), 0) * Ash_leg

    s = max(float(s), 1.0)

    # Lateral confining pressures (MPa)
    flx = 2.0 * Ashx * fyh / (s * bc) if bc > 0 else 0.0
    fly = 2.0 * Ashy * fyh / (s * hc) if hc > 0 else 0.0

    # Practical effectiveness factor (ke). This is a simplified Mander-style ke
    # based on tie spacing relative to core dimensions; clamped to [0, 1].
    ke = (1.0 - s / (2.0 * bc)) * (1.0 - s / (2.0 * hc))
    ke = max(0.0, min(1.0, ke))

    fl = ke * 0.5 * (flx + fly)

    # Confined strength (Mander 1988 form)
    if fl <= 0:
        fcc = fc
    else:
        r = fl / fc
        fcc = fc * (2.254 * math.sqrt(1.0 + 7.94 * r) - 2.0 * r - 1.254)
        fcc = max(fc, fcc)

    # Strain at peak confined stress
    epscc0 = epsc0 * (1.0 + 5.0 * (fcc / fc - 1.0))

    # Ultimate strain (practical form)
    # epsccu ≈ 0.004 + 1.4 * rho_s * fyh * eps_su / fcc
    eps_su = 0.09
    rho_s = (Ashx / (s * bc) if bc > 0 else 0.0) + (Ashy / (s * hc) if hc > 0 else 0.0)
    epsccu_mag = 0.004 + 1.4 * rho_s * fyh * eps_su / max(fcc, 1e-6)
    epsccu = -abs(epsccu_mag)

    # Post-peak stress (Concrete02 uses (fcu, epscu))
    fcu = 0.2 * fcc

    return {
        "bcc": bc, "hcc": hc,
        "Ashx": Ashx, "Ashy": Ashy,
        "flx": flx, "fly": fly, "fl": fl, "ke": ke,
        "fcc": fcc, "epscc0": epscc0, "epsccu": epsccu, "fcu": fcu,
    }
def build_two_span_pointload_tcl(params: dict, tcl_path: str | Path) -> dict:
    """Build Tcl model and write to tcl_path. Returns build info for post-processing."""
    tcl_path = Path(tcl_path)
    tcl_path.parent.mkdir(parents=True, exist_ok=True)

    # ---------------- Read params ----------------
    beam = params.get("beam", {})
    plate = params.get("plate", {})
    mats = params.get("materials", {})
    reb = params.get("rebar", {})
    conn = params.get("connection", {})
    ana = params.get("analysis", {})

    b = float(beam.get("b", 400.0))
    h = float(beam.get("h", 600.0))
    span_L = float(beam.get("span_L", 5000.0))
    end_off = float(beam.get("end_offset", 100.0))
    gap = float(beam.get("joint_gap", 40.0))
    cover = float(beam.get("cover", 35.0))
    stir_d = float(beam.get("stirrup_d", 10.0))
    layer_gap = float(beam.get("layer_gap", 25.0))

    t_top = float(plate.get("t_top", 12.0))
    t_side = float(plate.get("t_side", 10.0))
    Lp = float(plate.get("Lp", 800.0))
    Le = float(plate.get("Le", 200.0))

    load_span = str(ana.get("load_span", "Both"))
    n_elem = int(ana.get("n_elem_per_span", 12))
    max_steps = int(ana.get("max_steps", 80))
    dU = float(ana.get("dU_mm", 0.5))
    target_disp = float(ana.get("target_disp_mm", -30.0))
    # Beam integration points for forceBeamColumn/dispBeamColumn sections
    # Reference: Michael H. Scott, "Force-Based Element Integration Options in OpenSees"
    # Gauss-Lobatto integration with 5 points is the recommended minimum for nonlinear analysis
    # Order of accuracy for Gauss-Lobatto is 2N-3, so 5 points gives 7th order accuracy
    # Reference: Neuenhofer & Filippou (1997), ASCE J. Structural Engineering
    n_ip = int(ana.get("n_integration_pts", ana.get("n_ip", ana.get("nip", 5))))
    n_ip = max(5, n_ip)  # Minimum 5 points for accurate distributed plasticity


    # Materials (defaults)
    fc = float(mats.get("fc", 30.0))          # MPa, positive
    Ec = float(mats.get("Ec", 28000.0))
    epsc0 = float(mats.get("epsc0", -0.002))
    epscu = float(mats.get("epscu", -0.006))
    # Tensile strength: if not provided, compute from fc using Eurocode 2 (EN 1992-1-1)
    # fctm = 0.30 * fck^(2/3) for fck <= 50 MPa (Table 3.1)
    # Alternatively ACI 318: ft = 0.62 * sqrt(fc) [MPa]
    # Using Eurocode formula as it's more conservative for lower strength concrete
    ft_input = mats.get("ft", None)
    if ft_input is None or float(ft_input) <= 0:
        # Eurocode 2 formula: fctm = 0.30 * fck^(2/3) for C <= 50/60
        ft = 0.30 * (fc ** (2.0/3.0))  # MPa
    else:
        ft = float(ft_input)
    # Tension softening stiffness: Ets = ft / 0.002 is a common assumption
    # Reference: OpenSees Concrete02 examples typically use Ets ~ ft/0.002
    Ets_input = mats.get("Ets", None)
    if Ets_input is None or float(Ets_input) <= 0:
        Ets = ft / 0.002 if ft > 0 else 200.0
    else:
        Ets = float(Ets_input)
    conf = mats.get("confinement", {}) or {}
    conf_enabled = bool(conf.get("enabled", False))
    epsc0 = -abs(epsc0)
    epscu = -abs(epscu)
    ft = abs(ft)
    # Confinement inputs (defaults)
    conf_s = float(conf.get("spacing_mm", conf.get("s", 100.0)))
    conf_fyh = float(conf.get("fyh_mpa", conf.get("fyh", 300.0)))
    conf_legs_x = int(conf.get("legs_x", 2))
    conf_legs_y = int(conf.get("legs_y", 2))
    fy = float(mats.get("fy", 420.0))
    Es = float(mats.get("Es", 200000.0))
    b_steel = float(mats.get("b_steel", 0.01))

    plate_m = mats.get("plate", {})
    Es_plate = float(plate_m.get("Es", 200000.0))
    fy_plate = float(plate_m.get("fy", 275.0))
    b_plate = float(plate_m.get("b", b_steel))

    epoxy = conn.get("epoxy", {})
    E_ep = float(epoxy.get("E", 3000.0))
    nu_ep = float(epoxy.get("nu", 0.30))
    epoxy_factor = float(epoxy.get("area_factor", 1.0))
    ft_ep = float(epoxy.get("ft", 2.0))
    epoxy_tension = bool(epoxy.get("tension_cracking", True))

    web = conn.get("web_bolts", {})
    web_pat = _parse_pattern_list(web.get("pattern", []))
    web_edge = float(web.get("edge_x", 50.0))
    web_pitch = float(web.get("pitch_x", 80.0))
    web_d = float(web.get("bolt_d", 16.0))
    web_Leff = float(web.get("L_eff", max(b + 2 * t_side, 200.0)))
    web_fy = float(web.get("fy", fy_plate))

    top = conn.get("top_anchors", {})
    top_pat = _parse_pattern_list(top.get("pattern", []))
    top_edge = float(top.get("edge_x", web_edge))
    top_pitch = float(top.get("pitch_x", web_pitch))
    top_d = float(top.get("anchor_d", 20.0))
    top_embed = float(top.get("embed", 150.0))
    top_fy = float(top.get("fy", fy_plate))

    # ---------------- Key x-locations ----------------
    L_total = 2.0 * span_L

    x0 = 0.0
    xL_end = end_off
    xM = end_off + span_L
    xR_end = end_off + 2.0 * span_L
    xEnd = xR_end + end_off  # right overhang end

    xJL = xM - gap / 2.0
    xJR = xM + gap / 2.0

    # Plate extent about joint center (symmetric)
    xP0 = xM - Lp / 2.0
    xP1 = xM + Lp / 2.0

    # Load points
    xLoadL = end_off + 0.5 * span_L
    xLoadR = end_off + 1.5 * span_L

    # ---------------- Bolt x positions ----------------
    bolt_xs: List[float] = []
    if web_pat:
        # Pattern is defined for ONE side (from joint face outward), then mirrored.
        # Values are "number of bolts per longitudinal row"; rows with 0 are skipped.
        for side in (-1.0, +1.0):
            for i, nmult in enumerate(web_pat):
                if int(nmult) <= 0:
                    continue
                x = (xJR + web_edge + i * web_pitch) if side > 0 else (xJL - web_edge - i * web_pitch)
                if xP0 - 1e-6 <= x <= xP1 + 1e-6:
                    bolt_xs.append(float(x))

    top_xs: List[float] = []
    if top_pat:
        # Same convention as web bolts: rows with 0 are skipped, symmetric about the joint center.
        for side in (-1.0, +1.0):
            for i, nmult in enumerate(top_pat):
                if int(nmult) <= 0:
                    continue
                x = (xJR + top_edge + i * top_pitch) if side > 0 else (xJL - top_edge - i * top_pitch)
                if xP0 - 1e-6 <= x <= xP1 + 1e-6:
                    top_xs.append(float(x))

    # Deduplicate and sort
    bolt_xs = sorted(set([round(x, 6) for x in bolt_xs]))
    top_xs = sorted(set([round(x, 6) for x in top_xs]))

    # ---------------- Mesh x positions for RC beam ----------------
    def _lin(a, b, n):
        n = max(int(n), 2)
        return list(np.linspace(a, b, n))

    n_over = max(2, int(n_elem / 2))

    xs: List[float] = []
    xs += _lin(x0, xL_end, n_over)[:-1]
    xs += _lin(xL_end, xLoadL, max(2, n_elem // 2))[:-1]
    xs += _lin(xLoadL, xJL, max(3, n_elem // 2))[:-1]
    xs += [xJL]
    xs += [xJR]
    xs += _lin(xJR, xLoadR, max(3, n_elem // 2))[:-1]
    xs += _lin(xLoadR, xR_end, max(2, n_elem // 2))[:-1]
    xs += _lin(xR_end, xEnd, n_over)

    # Add important points (supports, loads, joint faces)
    xs += [xM, xP0, xP1, xLoadL, xLoadR, xL_end, xR_end, xJL, xJR]
    xs += bolt_xs + top_xs

    # Remove points inside gap (except faces) from RC nodes
    xs = sorted(set([round(x, 6) for x in xs]))
    xs_rc = [x for x in xs if (x <= xJL + 1e-9) or (x >= xJR - 1e-9)]

    # Plate nodes: include all bolt + anchor positions + plate ends + joint center
    xp = sorted(set([round(x, 6) for x in ([xP0, xP1, xM, xJL, xJR] + bolt_xs + top_xs)]))

    # ---------------- RC sections (fiber) ----------------
    hog = reb.get("hogging", {})
    sag = reb.get("sagging", {})

    hog_zone = float(hog.get("zone_len", 0.35 * span_L))
    sag_zone = float(sag.get("zone_len", span_L))
    hog_comp_len = float(hog.get("comp_len", hog_zone))
    sag_comp_len = float(sag.get("comp_len", sag_zone))

    # Convert layer lists to internal tuples
    def _layers_to_tuples(layers):
        out = []
        for L in layers or []:
            try:
                n = int(L.get("n", 0))
                d = float(L.get("dia", 0.0))
            except Exception:
                continue
            if n > 0 and d > 0:
                out.append((n, d))
        return out

    hog_top = _layers_to_tuples(hog.get("top_layers", []))
    hog_bot = _layers_to_tuples(hog.get("bottom_layers", []))
    sag_top = _layers_to_tuples(sag.get("top_layers", []))
    sag_bot = _layers_to_tuples(sag.get("bottom_layers", []))

    # If user didn't provide compression steel, keep nominal
    if not hog_bot:
        hog_bot = [(2, 16.0)]
    if not sag_top:
        sag_top = [(2, 16.0)]

    # ---------------- Plate props ----------------
    Apl, Izpl, y_plate = _u_plate_section_props(b=b, h=h, t_top=t_top, t_side=t_side)

    # ---------------- Bolt materials ----------------
    web_props = _bolt_spring_props(web_d, Es_plate, web_fy, web_Leff)
    top_props = _bolt_spring_props(top_d, Es_plate, top_fy, max(top_embed, 10.0))

    # ---------------- Write Tcl ----------------
    out_lines: List[str] = []
    w = out_lines.append

    w("wipe")
    w("model BasicBuilder -ndm 2 -ndf 3")
    w("# ---- Folders ----")
    # Robust results directory: prefer env(RESULTS_DIR) if provided, else use ./results
    w("if {[info exists ::env(RESULTS_DIR)]} {")
    w("    set resultsDir $::env(RESULTS_DIR)")
    w("} else {")
    w("    set resultsDir \"results\"")
    w("}")
    w("file mkdir $resultsDir")

    # Materials
    w("# ---- Uniaxial Materials ----")
    # Concrete02: (tag fpc epsc0 fpcu epsU lambda ft Ets)
    # Use default values for residual and softening
    # Concrete02: (tag fc epsc0 fcu epsU lambda ft Ets)
    # Cover / unconfined concrete
    w(f"uniaxialMaterial Concrete02 1 {-fc:.6g} {epsc0:.6g} {-0.2*fc:.6g} {epscu:.6g} 0.1 {ft:.6g} {Ets:.6g}")
    # Core / confined concrete (optional)
    if conf_enabled:
        mconf = _mander_confined_concrete(fc, epsc0, b, h, cover, stir_d, conf_s, conf_fyh, conf_legs_x, conf_legs_y)
        fcc = float(mconf.get("fcc", fc))
        epscc0 = float(mconf.get("epscc0", epsc0))
        epsccu = float(mconf.get("epsccu", epscu))
        fcu_c = float(mconf.get("fcu", 0.2*fcc))
        # modest tension enhancement (optional)
        ft_c = ft * math.sqrt(max(fcc, 1e-9) / max(fc, 1e-9)) if ft > 0 else 0.0
        w(f"uniaxialMaterial Concrete02 4 {-fcc:.6g} {epscc0:.6g} {-fcu_c:.6g} {epsccu:.6g} 0.1 {ft_c:.6g} {Ets:.6g}")

    # Steel02: (tag fy E0 b)
    w(f"uniaxialMaterial Steel02 2 {fy:.6g} {Es:.6g} {b_steel:.6g}")
    # Plate steel (separate tag so plate can yield independently)
    w(f"uniaxialMaterial Steel02 3 {fy_plate:.6g} {Es_plate:.6g} {b_plate:.6g}")

    # Bolt/anchor link materials: ElasticPP (tag k fy)
    w(f"uniaxialMaterial ElasticPP 11 {web_props['k_sh']:.6g} {web_props['Vy']:.6g}")
    w(f"uniaxialMaterial ElasticPP 12 {web_props['k_ax']:.6g} {web_props['Py']:.6g}")
    w(f"uniaxialMaterial ElasticPP 21 {top_props['k_sh']:.6g} {top_props['Vy']:.6g}")
    w(f"uniaxialMaterial ElasticPP 22 {top_props['k_ax']:.6g} {top_props['Py']:.6g}")

    # Epoxy across the cut joint (gap filler)
    # We model the epoxy as a normal (axial-x) spring per half-joint (left half / right half).
    # The spring stiffness uses: k = E_ep * A_face / t_half
    # where A_face = b*h*area_factor, and t_half = gap/2.
    # If epoxy_tension is enabled: tension is carried up to ft_ep then it "cracks" (tension stiffness -> 0).
    # Compression remains elastic (ENT).
    A_face = max(b * h * epoxy_factor, 1.0)
    A_each = 0.5 * A_face  # split into TOP/BOT links (two springs in parallel)
    t_half = max(gap/2.0, 1.0)
    k_ep = E_ep * A_each / t_half  # [force/length] for twoNodeLink
    d_fail = 0.0
    if E_ep > 1e-9:
        d_fail = max(ft_ep * t_half / E_ep, 1e-6)  # [length] deformation at ft (brittle crack)
    else:
        d_fail = 1e-6
    # Compression-only elastic part
    w(f"uniaxialMaterial ENT 37 {k_ep:.6g}")
    if epoxy_tension:
        # Tension-only elastic part (Eneg=0) + brittle crack at d_fail
        w(f"uniaxialMaterial Elastic 35 {k_ep:.6g} 0.0 0.0")
        w(f"uniaxialMaterial MinMax 36 35 -max {d_fail:.6g}")
        w("uniaxialMaterial Parallel 38 36 37")
    else:
        # Fully linear epoxy in tension+compression
        w(f"uniaxialMaterial Elastic 38 {k_ep:.6g}")
# Bearing vertical links (stiff, but not rigid to avoid singularities)
    bearing = params.get("support_bearing", {}) or {}
    enable_bearing = bool(bearing.get("enabled", True))
    k_bear = float(bearing.get("k_vert_N_per_mm", bearing.get("k_vert", 1e12)))
    tie_ux_support = bool(bearing.get("tie_ux", False))
    if enable_bearing:
        w(f"uniaxialMaterial Elastic 41 {k_bear:.6g}")

    # Geom transf
    w("geomTransf Linear 1")

    # Fiber sections (HOG and SAG)
    w("# ---- Fiber Sections ----")

    def _fiber_section(sec_tag: int, top_layers, bot_layers):
        # Very simple fiber discretization
        nfY = 20
        nfZ = 20
        y0 = -h / 2.0
        y1 = +h / 2.0
        z0 = -b / 2.0
        z1 = +b / 2.0
        w(f"section Fiber {sec_tag} {{")
        # Concrete fibers: either a single patch (unconfined) or core/cover (confined)
        if conf_enabled:
            core_mat = 4
            cover_mat = 1
            # 'cover' in this application is defined as clear cover to the
            # surface of the first longitudinal bar layer (not to the hoop).
            # For confined core dimensions (Mander-style), use the hoop
            # centerline. With the common detailing assumption that the
            # longitudinal bar sits directly inside the hoop, the distance
            # from concrete face to hoop centerline is approx (cover - stir_d/2).
            ccl = max(0.0, cover - stir_d / 2.0)
            y0c = y0 + ccl
            y1c = y1 - ccl
            z0c = z0 + ccl
            z1c = z1 - ccl
            w(f"  patch rect {core_mat} {nfY} {nfZ} {y0c:.6g} {z0c:.6g} {y1c:.6g} {z1c:.6g}")
            # cover regions
            w(f"  patch rect {cover_mat} {nfY} {nfZ} {y0:.6g} {z0:.6g} {y0c:.6g} {z1:.6g}")
            w(f"  patch rect {cover_mat} {nfY} {nfZ} {y1c:.6g} {z0:.6g} {y1:.6g} {z1:.6g}")
            w(f"  patch rect {cover_mat} {nfY} {nfZ} {y0c:.6g} {z0:.6g} {y1c:.6g} {z0c:.6g}")
            w(f"  patch rect {cover_mat} {nfY} {nfZ} {y0c:.6g} {z1c:.6g} {y1c:.6g} {z1:.6g}")
        else:
            w(f"  patch rect 1 {nfY} {nfZ} {y0:.6g} {z0:.6g} {y1:.6g} {z1:.6g}")

        # helper: place a single rebar layer at a given y
        def _place_layer(y, n, dia):
            area = math.pi * (dia ** 2) / 4.0
            # distribute bars along z between covers (2D fiber section uses y-z coords)
            # Longitudinal bar locations: do NOT include stirrup diameter.
            zL = z0 + cover + dia / 2.0
            zR = z1 - cover - dia / 2.0
            if n <= 1:
                zs = [0.5 * (zL + zR)]
            else:
                zs = np.linspace(zL, zR, n)
            for z in zs:
                w(f"  fiber {y:.6g} {float(z):.6g} {area:.6g} 2")

        # Stack top layers downward (separated by layer_gap)
        if top_layers:
            y = y1 - (cover + top_layers[0][1] / 2.0)
            prev_d = top_layers[0][1]
            _place_layer(y, top_layers[0][0], top_layers[0][1])
            for (n, dia) in top_layers[1:]:
                y -= (prev_d / 2.0 + layer_gap + dia / 2.0)
                _place_layer(y, n, dia)
                prev_d = dia

        # Stack bottom layers upward (separated by layer_gap)
        if bot_layers:
            y = y0 + (cover + bot_layers[0][1] / 2.0)
            prev_d = bot_layers[0][1]
            _place_layer(y, bot_layers[0][0], bot_layers[0][1])
            for (n, dia) in bot_layers[1:]:
                y += (prev_d / 2.0 + layer_gap + dia / 2.0)
                _place_layer(y, n, dia)
                prev_d = dia
        w("}")

    _fiber_section(101, hog_top, hog_bot)
    _fiber_section(102, sag_top, sag_bot)

    # ---- Recorder fiber coordinates (match how fibers are generated above) ----
    # Concrete patch discretization (nfY=nfZ=20 in _fiber_section)
    nfY_rec = 20
    nfZ_rec = 20
    dy_rec = h / nfY_rec
    dz_rec = b / nfZ_rec
    # Concrete extreme fibers (cover zone): pick the center of the top/bottom row, and near mid-width
    yConcTop = (h / 2.0) - (dy_rec / 2.0)
    yConcBot = (-h / 2.0) + (dy_rec / 2.0)
    zConcPick = (-b / 2.0) + (nfZ_rec / 2 - 0.5) * dz_rec  # ~ -dz/2 (exists even when nfZ even)

    # Rebar fiber coords (use the first bar of the first layer to guarantee exact match)
    # Hogging top rebar (material tag 2)
    if hog_top:
        nbar_hog_top, dia_hog_top = hog_top[0]
        yHogTopRebar = (h / 2.0) - (cover + dia_hog_top / 2.0)
        zL_hog = (-b / 2.0) + cover + dia_hog_top / 2.0
        zR_hog = (b / 2.0) - cover - dia_hog_top / 2.0
        if int(nbar_hog_top) % 2 == 1:
            zHogTopRebar = 0.0  # odd -> includes center
        else:
            zHogTopRebar = zL_hog
    else:
        yHogTopRebar = (h / 2.0) - (cover + 16.0 / 2.0)
        zHogTopRebar = (-b / 2.0) + cover + 16.0 / 2.0

    # Sagging bottom rebar at midspan (material tag 2)
    if sag_bot:
        nbar_sag_bot, dia_sag_bot = sag_bot[0]
        ySagBotRebar = (-h / 2.0) + (cover + dia_sag_bot / 2.0)
        zL_sag = (-b / 2.0) + cover + dia_sag_bot / 2.0
        zR_sag = (b / 2.0) - cover - dia_sag_bot / 2.0
        if int(nbar_sag_bot) % 2 == 1:
            zSagBotRebar = 0.0
        else:
            zSagBotRebar = zL_sag
    else:
        ySagBotRebar = (-h / 2.0) + (cover + 16.0 / 2.0)
        zSagBotRebar = (-b / 2.0) + cover + 16.0 / 2.0

    # Plate top fiber (steel plate material tag 3). The plate section is built with nfZp=4, so z=0 may not exist.
    Wpl = b + 2.0 * t_side
    zPlatePick = -Wpl / 8.0  # nearest-to-center fiber for nfZp=4
    # Plate section local coordinates use origin at the plate centroid.
    # y_plate is the global y-coordinate of that centroid (measured from RC centroid).
    # Therefore the local coordinate of the top plate surface is (y_top_surface - y_plate).
    yPlateTop = (h / 2.0 + t_top) - y_plate  # top surface of plate, local to plate section

    # Nodes
    w("# ---- Nodes (RC) ----")
    node_ids: Dict[str, int] = {}

    node_tag = 1
    rc_nodes: Dict[float, int] = {}
    for x in xs_rc:
        key = round(x, 6)
        rc_nodes[key] = node_tag
        w(f"node {node_tag} {x:.6g} 0.0")
        node_tag += 1

    # Plate nodes
    w("# ---- Nodes (Plate) ----")
    plate_nodes: Dict[float, int] = {}
    for x in xp:
        key = round(x, 6)
        plate_nodes[key] = node_tag
        w(f"node {node_tag} {x:.6g} {y_plate:.6g}")
        node_tag += 1

    # Supports (RC line)
    nLS = rc_nodes.get(round(xL_end, 6))
    nRS = rc_nodes.get(round(xR_end, 6))
    nJL = rc_nodes.get(round(xJL, 6))
    nJR = rc_nodes.get(round(xJR, 6))
    
    # Ensure support nodes exist (create if missing due to rounding)
    if nLS is None:
        nLS = node_tag
        rc_nodes[round(xL_end, 6)] = nLS
        w(f"node {nLS} {xL_end:.6g} 0.0  ;# Left support (created)")
        node_tag += 1
    
    if nRS is None:
        nRS = node_tag
        rc_nodes[round(xR_end, 6)] = nRS
        w(f"node {nRS} {xR_end:.6g} 0.0  ;# Right support (created)")
        node_tag += 1
    
    if nJL is None:
        nJL = node_tag
        rc_nodes[round(xJL, 6)] = nJL
        w(f"node {nJL} {xJL:.6g} 0.0  ;# Left joint face (created)")
        node_tag += 1
    
    if nJR is None:
        nJR = node_tag
        rc_nodes[round(xJR, 6)] = nJR
        w(f"node {nJR} {xJR:.6g} 0.0  ;# Right joint face (created)")
        node_tag += 1
    
    # Middle support node at joint center (always create - no RC there)
    nMS = node_tag
    w(f"node {nMS} {xM:.6g} 0.0  ;# Middle support")
    node_tag += 1

    node_ids.update({"nLS": nLS, "nMS": nMS, "nRS": nRS, "nJL": nJL, "nJR": nJR})

    # Load nodes (RC line)
    nLoadL = rc_nodes.get(round(xLoadL, 6))
    nLoadR = rc_nodes.get(round(xLoadR, 6))
    
    # Ensure load nodes exist
    if nLoadL is None:
        nLoadL = node_tag
        rc_nodes[round(xLoadL, 6)] = nLoadL
        w(f"node {nLoadL} {xLoadL:.6g} 0.0  ;# Left load point (created)")
        node_tag += 1
    
    if nLoadR is None:
        nLoadR = node_tag
        rc_nodes[round(xLoadR, 6)] = nLoadR
        w(f"node {nLoadR} {xLoadR:.6g} 0.0  ;# Right load point (created)")
        node_tag += 1
        
    node_ids.update({"nLoadL": nLoadL, "nLoadR": nLoadR})

    # Tie plate at joint center into the support frame (both translations),
    # representing that the plate side-bottom at mid is within the support seat/frame.
    nPM = plate_nodes.get(round(xM, 6))
    if nPM is not None:
        w("# ---- Support frame tie: plate @ mid -> support node (ux, uy) ----")
        if tie_ux_support:
            w(f"equalDOF {nMS} {nPM} 1")
    # BCs: 3 supports
    w("# ---- Boundary Conditions ----")
    w(f"# Support nodes: nLS={nLS} @ x={xL_end:.2f}, nMS={nMS} @ x={xM:.2f}, nRS={nRS} @ x={xR_end:.2f}")
    w(f"# Load nodes: nLoadL={nLoadL} @ x={xLoadL:.2f}, nLoadR={nLoadR} @ x={xLoadR:.2f}")
    w(f"# Joint faces: nJL={nJL} @ x={xJL:.2f}, nJR={nJR} @ x={xJR:.2f}")
    # Left: Roller (vertical only), allows sliding in x and free rotation
    w(f"fix {nLS} 0 1 0  ;# Left roller: Uy fixed")
    # Mid: Pin support at joint center (no x/y translation, free rotation)
    w(f"fix {nMS} 1 1 0  ;# Middle pin: Ux,Uy fixed")
    # Right: Roller (vertical only)
    w(f"fix {nRS} 0 1 0  ;# Right roller: Uy fixed")

    # ---- Epoxy layer inside joint gap (Option A: no void) ----
    # Physical meaning (as requested):
    # - There is NO empty gap/void in the structural model.
    # - Concrete ends at xJL and xJR.
    # - The *epoxy layer* occupies the full joint thickness (gap) between xJL and xJR.
    # - The middle support is located at the mid-thickness of the epoxy (node nMS at xM).
    #
    # We represent the epoxy by two short elastic beam elements (left half + right half).
    # This gives the joint a realistic bending/shear/axial path through the epoxy layer,
    # instead of only discrete face springs.
    #
    # Units: E in MPa = N/mm^2, A in mm^2, I in mm^4.
    e_tag = 10001
    w("# ---- Epoxy layer elements (elasticBeamColumn) ----")
    A_ep = max(b * h * epoxy_factor, 1.0)
    I_ep = max((b * (h ** 3)) / 12.0 * epoxy_factor, 1.0)
    w(f"element elasticBeamColumn {e_tag} {nJL} {nMS} {A_ep:.6g} {E_ep:.6g} {I_ep:.6g} 1")
    e_tag += 1
    w(f"element elasticBeamColumn {e_tag} {nMS} {nJR} {A_ep:.6g} {E_ep:.6g} {I_ep:.6g} 1")
    e_tag += 1

    # NOTE about bearing links:
    # In Option A the support is applied directly at the epoxy mid-node (nMS),
    # so we do NOT add additional bearing links between the (upper) plate line and the support.
    # If later you want a physical support plate/contact under the U-plate bottom flange,
    # we can add a dedicated "support plate" node at the correct y-level and connect it.

    # Elements: RC beams
    w("# ---- RC Beam Elements ----")
    w(f"set np {n_ip}")
    w("set beamIntTag 1")
    w("beamIntegration Lobatto $beamIntTag 101 $np")
    w("set beamIntTag2 2")
    w("beamIntegration Lobatto $beamIntTag2 102 $np")

    # Determine section by x location (hog around mid support, sag elsewhere)
    def _sec_for_x(xmid: float) -> int:
        if abs(xmid - xM) <= hog_zone:
            return 101
        return 102

    # Create forceBeamColumn elements between consecutive RC nodes, skipping inside gap
    rc_xs = sorted(rc_nodes.keys())
    # Ensure ordering
    rc_xs = [float(x) for x in rc_xs]
    rc_xs.sort()

    # Track RC sections for M-φ recorders (hogging near joint faces, sagging at midspans)
    hog_ele_L = hog_ele_R = None
    hog_ip_L = hog_ip_R = None
    sag_ele_L = sag_ele_R = None
    sag_ip_L = sag_ip_R = None

    hog_post_ele = None
    hog_post_ip = None
    hog_post_err = 1e99
    target_x_hog = xP1 + 1e-3  # just after plate end on right side
    
    # Integration point indices: 1=first, n_ip=last, mid=(n_ip+1)//2
    ip_first = 1
    ip_last = n_ip
    ip_mid = (n_ip + 1) // 2  # e.g., 3 for n_ip=5

    for xa, xb in zip(rc_xs[:-1], rc_xs[1:]):
        # --- Option A: skip any RC element that would lie inside the epoxy layer region ---
        # (Concrete should NOT exist between xJL and xJR; epoxy elements handle that segment.)
        if (xa >= xJL - 1e-9) and (xb <= xJR + 1e-9):
            continue
        # skip within gap interior
        if (xa < xJL - 1e-9 and xb > xJR + 1e-9):
            continue
        # also skip segments that cross gap interior
        if (xa < xJL - 1e-9 and xb > xJL + 1e-9 and xb < xJR - 1e-9):
            xb = xJL
        if (xa > xJL + 1e-9 and xa < xJR - 1e-9 and xb > xJR + 1e-9):
            xa = xJR
        if (xa > xJL + 1e-9 and xb < xJR - 1e-9):
            continue
        # Get node tags
        ni = rc_nodes[xa]
        nj = rc_nodes[xb]
        xmid = 0.5 * (xa + xb)
        sec = _sec_for_x(xmid)
        beamInt = 1 if sec == 101 else 2
        this_e = e_tag
        w(f"element forceBeamColumn {this_e} {ni} {nj} 1 {beamInt}")
        # Select representative RC sections for moment-curvature output
        #   Hogging: elements that use section 101 and connect to joint faces (nJL/nJR)
        #   Sagging: elements that use section 102 and connect to load nodes (nLoadL/nLoadR)
        # Use actual IP numbers (1=first, n_ip=last)
        if sec == 101:
            if (ni == nJL or nj == nJL) and hog_ele_L is None:
                hog_ele_L = this_e
                hog_ip_L = ip_first if ni == nJL else ip_last
            if (ni == nJR or nj == nJR) and hog_ele_R is None:
                hog_ele_R = this_e
                hog_ip_R = ip_first if ni == nJR else ip_last
            # Hogging section right after plate end (right span) - used for stress/strain recording
            if xmid >= xP1 - 1e-9 and abs(xmid - target_x_hog) < hog_post_err:
                hog_post_err = abs(xmid - target_x_hog)
                hog_post_ele = this_e
                # pick integration point near xP1 end if that node is part of element
                if abs(xa - xP1) < 1e-6:
                    hog_post_ip = ip_first
                elif abs(xb - xP1) < 1e-6:
                    hog_post_ip = ip_last
                else:
                    hog_post_ip = ip_mid
        if sec == 102:
            if (ni == nLoadL or nj == nLoadL) and sag_ele_L is None:
                sag_ele_L = this_e
                sag_ip_L = ip_first if ni == nLoadL else ip_last
            if (ni == nLoadR or nj == nLoadR) and sag_ele_R is None:
                sag_ele_R = this_e
                sag_ip_R = ip_first if ni == nLoadR else ip_last

        e_tag += 1

    # Debug: print selected elements for M-φ recorders
    w("")
    w("# ---- M-φ recorder elements ----")
    w(f"# Hogging elements: hog_ele_L={hog_ele_L}, hog_ele_R={hog_ele_R}")
    w(f"# Sagging elements: sag_ele_L={sag_ele_L}, sag_ele_R={sag_ele_R}")
    w(f"# Integration points: ip_first={ip_first}, ip_mid={ip_mid}, ip_last={ip_last}")
    w("")

    # Plate elements
    w("# ---- Plate Elements (separate line) ----")
    # Nonlinear plate section (Steel fiber) so the plate can yield / harden
    # Section coordinates are in y-z with origin at the plate centroid (y_c).
    w("# ---- Plate Section (nonlinear Steel fiber) ----")
    w("section Fiber 201 {")
    nfYp = 18
    nfZp = 4
    y_c = y_plate  # plate centroid above RC centroid
    # Global y bounds of components relative to RC centroid:
    y_side_bot = -h/2.0
    y_side_top = +h/2.0
    y_top_bot = +h/2.0
    y_top_top = +h/2.0 + t_top
    # Convert to section local y' = y - y_c
    ys0 = y_side_bot - y_c
    ys1 = y_side_top - y_c
    yt0 = y_top_bot - y_c
    yt1 = y_top_top - y_c
    zW0 = -(b/2.0 + t_side)
    zW1 = +(b/2.0 + t_side)
    # Side plates are the outer strips
    zL0 = zW0
    zL1 = -b/2.0
    zR0 = +b/2.0
    zR1 = zW1
    # Left side plate patch
    w(f"  patch rect 3 {nfYp} {max(1, nfZp//2)} {ys0:.6g} {zL0:.6g} {ys1:.6g} {zL1:.6g}")
    # Right side plate patch
    w(f"  patch rect 3 {nfYp} {max(1, nfZp//2)} {ys0:.6g} {zR0:.6g} {ys1:.6g} {zR1:.6g}")
    # Top plate patch (full width)
    w(f"  patch rect 3 {max(4, nfYp//4)} {nfZp} {yt0:.6g} {zW0:.6g} {yt1:.6g} {zW1:.6g}")
    w("}")
    # Beam integration for plate
    w("set beamIntTagPl 3")
    w("beamIntegration Lobatto $beamIntTagPl 201 $np")

    w(f"set Apl {Apl:.6g}")
    w(f"set Epl {Es_plate:.6g}")
    w(f"set Izpl {Izpl:.6g}")


    plate_mid_ele = None
    plate_mid_err = 1e99
    xp_sorted = sorted(plate_nodes.keys())
    xp_sorted = [float(x) for x in xp_sorted]
    xp_sorted.sort()
    for xa, xb in zip(xp_sorted[:-1], xp_sorted[1:]):
        ni = plate_nodes[xa]
        nj = plate_nodes[xb]
        xmid = 0.5 * (xa + xb)
        if abs(xmid - xM) < plate_mid_err:
            plate_mid_err = abs(xmid - xM)
            plate_mid_ele = e_tag
        w(f"element forceBeamColumn {e_tag} {ni} {nj} 1 3")
        e_tag += 1

    # Material tag counter to avoid collisions (starts at 1000 to avoid conflict with standard materials 1-100)
    material_tag = 1000

    # Bolt links between plate and RC (web bolts)
    w("# ---- Web bolts: plate-to-RC links (shear+tension) ----")
    def _mult_for_x(x: float, which: str) -> int:
        # Map x to pattern multiplicity; pattern order is from gap edge outward
        if which == 'web':
            pat = web_pat
            edge = web_edge
            pitch = web_pitch
        else:
            pat = top_pat
            edge = top_edge
            pitch = top_pitch
        if not pat:
            return 0
        # Determine side by x relative to joint center
        if x >= xM:
            dist = x - xJR
        else:
            dist = xJL - x
        if dist < edge - 1e-6:
            return 0
        i = int(round((dist - edge) / max(pitch, 1e-6)))
        if i < 0 or i >= len(pat):
            return 0
        return int(pat[i])

    for x in bolt_xs:
        x = float(x)
        if x not in plate_nodes:
            continue
        # Ensure RC node exists at x (may not if x inside gap)
        if x < xJL - 1e-6 or x > xJR + 1e-6:
            if x not in rc_nodes:
                continue
            nrc = rc_nodes[x]
        else:
            # if x is at face, ok
            nrc = rc_nodes.get(xJL if x < xM else xJR)
            if nrc is None:
                continue
        npl = plate_nodes[x]
        mult = _mult_for_x(x, 'web')
        if mult <= 0:
            continue
        # scale stiffness and strength by multiplicity
        # Web bolts can carry interaction in BOTH X and Y (due to joint rotation).
        # We represent:
        #   - dir=1: shear/transfer along X  (ElasticPP)
        #   - dir=2: combined response in Y  (Parallel = shear_y + axial_y)
        mat_shx = material_tag
        material_tag += 1
        w(f"uniaxialMaterial ElasticPP {mat_shx} {web_props['k_sh']*mult:.6g} {web_props['Vy']*mult:.6g}")

        mat_shy = material_tag
        material_tag += 1
        w(f"uniaxialMaterial ElasticPP {mat_shy} {web_props['k_sh']*mult:.6g} {web_props['Vy']*mult:.6g}")

        mat_ax = material_tag
        material_tag += 1
        w(f"uniaxialMaterial ElasticPP {mat_ax} {web_props['k_ax']*mult:.6g} {web_props['Py']*mult:.6g}")

        mat_y = material_tag
        material_tag += 1
        w(f"uniaxialMaterial Parallel {mat_y} {mat_shy} {mat_ax}")

        w(f"element twoNodeLink {e_tag} {npl} {nrc} -mat {mat_shx} {mat_y} -dir 1 2")
        e_tag += 1

    # Top anchors (modeled similarly)
    w("# ---- Top anchors: plate-to-RC links (shear+tension) ----")
    for x in top_xs:
        x = float(x)
        if x not in plate_nodes:
            continue
        # RC node exists only outside gap
        if x < xJL - 1e-6 or x > xJR + 1e-6:
            if x not in rc_nodes:
                continue
            nrc = rc_nodes[x]
        else:
            nrc = rc_nodes.get(xJL if x < xM else xJR)
            if nrc is None:
                continue
        npl = plate_nodes[x]
        mult = _mult_for_x(x, 'top')
        if mult <= 0:
            continue
        # Create unique material tags for shear and axial behavior
        mat_sh = material_tag
        material_tag += 1
        w(f"uniaxialMaterial ElasticPP {mat_sh} {top_props['k_sh']*mult:.6g} {top_props['Vy']*mult:.6g}")
        
        mat_ax = material_tag
        material_tag += 1
        w(f"uniaxialMaterial ElasticPP {mat_ax} {top_props['k_ax']*mult:.6g} {top_props['Py']*mult:.6g}")
        
        w(f"element twoNodeLink {e_tag} {npl} {nrc} -mat {mat_sh} {mat_ax} -dir 1 2")
        e_tag += 1

    # Loads
    w("# ---- Loads ----")
    # Load nodes exist on RC line

    w("timeSeries Linear 1")
    w("pattern Plain 1 1 {")
    if load_span.lower().startswith('l') or load_span.lower().startswith('b'):
        w(f"  load {nLoadL} 0.0 -1.0 0.0")
    if load_span.lower().startswith('r') or load_span.lower().startswith('b'):
        w(f"  load {nLoadR} 0.0 -1.0 0.0")
    w("}")

    # Choose control node (used for DisplacementControl and a generic curve_disp recorder)
    ctl = str(ana.get('control_node', 'Auto') or 'Auto').strip().lower()
    if ctl.startswith('l'):
        ctl_node = nLoadL
    elif ctl.startswith('r'):
        ctl_node = nLoadR
    else:
        if load_span.lower().startswith('l'):
            ctl_node = nLoadL
        elif load_span.lower().startswith('r'):
            ctl_node = nLoadR
        else:
            ctl_node = nLoadL  # default for Both

    # Recorders
    w("# ---- Recorders ----")

    # Manual output files (avoid relying on reaction recorder state)
    w('set fhDispL [open "$resultsDir/disp_L.out" w]')
    w('set fhDispR [open "$resultsDir/disp_R.out" w]')
    w('set fhCurveDisp [open "$resultsDir/curve_disp.out" w]')
    w('set fhRot [open "$resultsDir/rotations.out" w]')
    w('set fhReac [open "$resultsDir/reactions.out" w]')
    w('set fhCurveLoad [open "$resultsDir/curve_load.out" w]')
    w('puts $fhDispL "# lam disp_y(mm) (down=-)"')
    w('puts $fhDispR "# lam disp_y(mm) (down=-)"')
    w('puts $fhCurveDisp "# lam disp_y(mm) (down=-) at control node"')
    w('puts $fhRot "# lam rot_z(rad) at control node"')
    w('puts $fhReac "# lam R_Ly(N) R_My(N) R_Ry(N)"')
    w('puts $fhCurveLoad "# lam R_Ly(N) R_My(N) R_Ry(N)"')
    # Compatibility aliases (same content, generic names)

    # Rotations: joint faces, mid support, plate at center
    nPlMid = plate_nodes.get(round(xM, 6))

    # ---- Moment–Curvature recorders (RC sections) ----
    # Recorder outputs:
    #   deformation -> [axial_strain, curvature]  (curvature in 1/mm)
    #   force       -> [axial_force(N), moment(N·mm)]
    # Hogging (near joint faces)
    if hog_ele_L is not None and hog_ip_L is not None:
        w(f"recorder Element -file $resultsDir/mphi_hog_L_def.out -time -ele {hog_ele_L} section {hog_ip_L} deformation")
        w(f"recorder Element -file $resultsDir/mphi_hog_L_force.out -time -ele {hog_ele_L} section {hog_ip_L} force")
    if hog_ele_R is not None and hog_ip_R is not None:
        w(f"recorder Element -file $resultsDir/mphi_hog_R_def.out -time -ele {hog_ele_R} section {hog_ip_R} deformation")
        w(f"recorder Element -file $resultsDir/mphi_hog_R_force.out -time -ele {hog_ele_R} section {hog_ip_R} force")
    # Sagging (near midspan load nodes)
    if sag_ele_L is not None and sag_ip_L is not None:
        w(f"recorder Element -file $resultsDir/mphi_sag_L_def.out -time -ele {sag_ele_L} section {sag_ip_L} deformation")
        w(f"recorder Element -file $resultsDir/mphi_sag_L_force.out -time -ele {sag_ele_L} section {sag_ip_L} force")
    if sag_ele_R is not None and sag_ip_R is not None:
        w(f"recorder Element -file $resultsDir/mphi_sag_R_def.out -time -ele {sag_ele_R} section {sag_ip_R} deformation")
        w(f"recorder Element -file $resultsDir/mphi_sag_R_force.out -time -ele {sag_ele_R} section {sag_ip_R} force")

    # ---- Local stress/strain recorders at key points ----
    # 1) Top fiber of upper steel plate at mid-joint (x ≈ xM)
    if plate_mid_ele is not None:
        pl_ip = int(math.ceil(n_ip / 2.0))
        w(f"recorder Element -file $resultsDir/ss_plateTop_mid.out -time -ele {plate_mid_ele} section {pl_ip} fiber {yPlateTop:.6g} {zPlatePick:.6g} 3 stressStrain")

    # 2) Hogging region: top rebar + top/bottom concrete, just after plate end (right side)
    if hog_post_ele is not None and hog_post_ip is not None:
        w(f"recorder Element -file $resultsDir/ss_rebarTop_hogPost.out -time -ele {hog_post_ele} section {hog_post_ip} fiber {yHogTopRebar:.6g} {zHogTopRebar:.6g} 2 stressStrain")
        w(f"recorder Element -file $resultsDir/ss_concTop_hogPost.out -time -ele {hog_post_ele} section {hog_post_ip} fiber {yConcTop:.6g} {zConcPick:.6g} 1 stressStrain")
        w(f"recorder Element -file $resultsDir/ss_concBot_hogPost.out -time -ele {hog_post_ele} section {hog_post_ip} fiber {yConcBot:.6g} {zConcPick:.6g} 1 stressStrain")

    # 3) Sagging region: bottom rebar at midspan (use left span as representative)
    if sag_ele_L is not None and sag_ip_L is not None:
        w(f"recorder Element -file $resultsDir/ss_rebarBot_sagMid.out -time -ele {sag_ele_L} section {sag_ip_L} fiber {ySagBotRebar:.6g} {zSagBotRebar:.6g} 2 stressStrain")


    # Analysis setup
    w("# ---- Analysis ----")
    w("constraints Transformation")
    w("numberer RCM")
    w("system BandGeneral")
    tol = float(params.get("tol", 1.0e-6))

    max_iter = int(params.get("max_iter", 60))

    w(f"test NormDispIncr {tol:.6g} {max_iter}")
    w("algorithm Newton")
    w(f"set controlNode {ctl_node}")
    w("set controlDOF 2")
    w(f"set dU_init {dU:.6g}")
    w("set dU_curr $dU_init")
    w("analysis Static")

    w("set ok 0")
    w("for {set i 1} {$i <= %d} {incr i} {" % max_steps)
    w("  integrator DisplacementControl $controlNode $controlDOF $dU_curr")
    w("  set ok [analyze 1]")

    w("  if {$ok != 0} {")
    w('    puts "Step $i: Newton failed, trying NewtonLineSearch..." ')
    w("    algorithm NewtonLineSearch 0.8")
    w("    set ok [analyze 1]")
    w("  }")

    w("  if {$ok != 0} {")
    w('    puts "Step $i: LineSearch failed, trying KrylovNewton..." ')
    w("    algorithm KrylovNewton")
    w("    set ok [analyze 1]")
    w("  }")

    w("  if {$ok != 0} {")
    w("    # Adaptive step reduction")
    w("    set dU_curr [expr $dU_curr/2.0]")
    w("    if {abs($dU_curr) < 1.0e-4} {")
    w('      puts "Analysis stopped: dU too small at step $i" ')
    w("      break")
    w("    }")
    w('    puts "Reducing dU to $dU_curr and retrying step $i..." ')
    w("    integrator DisplacementControl $controlNode $controlDOF $dU_curr")
    w("    algorithm Newton")
    w("    set ok [analyze 1]")
    w("    if {$ok != 0} {")
    w("      algorithm NewtonLineSearch 0.8")
    w("      set ok [analyze 1]")
    w("    }")
    w("    if {$ok != 0} {")
    w("      algorithm KrylovNewton")
    w("      set ok [analyze 1]")
    w("    }")
    w("  }")

    w("  if {$ok != 0} {")
    w('    puts "FAILED at step $i" ')
    w("    break")
    w("  }")

    w("  # Reset algorithm and step for next increment")
    w("  algorithm Newton")
    w("  set dU_curr $dU_init")

    w("  # Compute constrained reactions explicitly (important with MP constraints)")
    w("  reactions")
    w("  set lam [getTime]")
    w(f"  set dL [nodeDisp {nLoadL} 2]")
    w(f"  set dR [nodeDisp {nLoadR} 2]")
    # Use a consistent deflection measure for curve_disp:
    # - If load_span == Both: use average of left/right midspan deflections
    # - Otherwise: use the selected control node deflection
    if load_span.lower().startswith('b'):
        w(f"  set dC_L [nodeDisp {nLoadL} 2]")
        w(f"  set dC_R [nodeDisp {nLoadR} 2]")
        w("  set dC [expr 0.5*($dC_L + $dC_R)]")
    else:
        w(f"  set dC [nodeDisp {ctl_node} 2]")
    w(f"  set rC [nodeDisp {ctl_node} 3]")
    w(f"  set RL [nodeReaction {nLS} 2]")
    w(f"  set RM [nodeReaction {nMS} 2]")
    w(f"  set RR [nodeReaction {nRS} 2]")
    w('  puts $fhDispL "$lam $dL"')
    w('  puts $fhDispR "$lam $dR"')
    w('  puts $fhCurveDisp "$lam $dC"')
    w('  puts $fhRot "$lam $rC"')
    w('  puts $fhReac "$lam $RL $RM $RR"')
    w('  puts $fhCurveLoad "$lam $RL $RM $RR"')
    w("}")
    # Close manual output files
    w("close $fhDispL")
    w("close $fhDispR")
    w("close $fhCurveDisp")
    w("close $fhRot")
    w("close $fhReac")
    w("close $fhCurveLoad")

    
    # ---- Standalone section M-φ scripts (for results page) ----
    # These scripts run a zeroLengthSection moment-curvature analysis for:
    #  (1) Sagging RC section (with rebar) and
    #  (2) Hogging composite section (concrete + U-plate; no rebar)
    try:
        res_dir = tcl_path.parent / "results"
        res_dir.mkdir(parents=True, exist_ok=True)

        # Precompute confined concrete if enabled
        mconf = None
        if conf_enabled:
            mconf = _mander_confined_concrete(fc, epsc0, b, h, cover, stir_d, conf_s, conf_fyh, conf_legs_x, conf_legs_y)

        def _write_mphi_script(path: Path, kind: str):
            L: List[str] = []
            w2 = L.append
            w2("wipe")
            w2("model BasicBuilder -ndm 2 -ndf 3")
            w2("")

            # Materials
            w2(f"uniaxialMaterial Concrete02 1 {-fc:.6g} {epsc0:.6g} {-0.2*fc:.6g} {epscu:.6g} 0.1 {ft:.6g} {Ets:.6g}")
            if conf_enabled and mconf:
                fcc = float(mconf.get('fcc', fc))
                epscc0 = float(mconf.get('epscc0', epsc0))
                epsccu = float(mconf.get('epsccu', epscu))
                fcu_c = float(mconf.get('fcu', 0.2*fcc))
                ft_c = ft * math.sqrt(max(fcc, 1e-9) / max(fc, 1e-9)) if ft > 0 else 0.0
                w2(f"uniaxialMaterial Concrete02 4 {-fcc:.6g} {epscc0:.6g} {-fcu_c:.6g} {epsccu:.6g} 0.1 {ft_c:.6g} {Ets:.6g}")

            # Steel
            w2(f"uniaxialMaterial Steel02 2 {fy:.6g} {Es:.6g} {b_steel:.6g}")
            w2(f"uniaxialMaterial Steel02 3 {fy_plate:.6g} {Es_plate:.6g} {b_plate:.6g}")
            w2("")

            # Section
            secTag = 1
            nfY = 30
            nfZ = 30
            y0 = -h/2.0
            y1 = +h/2.0
            z0 = -b/2.0
            z1 = +b/2.0

            w2(f"section Fiber {secTag} {{")
            if conf_enabled:
                core_mat = 4
                cover_mat = 1
                ccl = max(0.0, cover - stir_d/2.0)
                y0c = y0 + ccl
                y1c = y1 - ccl
                z0c = z0 + ccl
                z1c = z1 - ccl
                w2(f"  patch rect {core_mat} {nfY} {nfZ} {y0c:.6g} {z0c:.6g} {y1c:.6g} {z1c:.6g}")
                w2(f"  patch rect {cover_mat} {nfY} {nfZ} {y0:.6g} {z0:.6g} {y0c:.6g} {z1:.6g}")
                w2(f"  patch rect {cover_mat} {nfY} {nfZ} {y1c:.6g} {z0:.6g} {y1:.6g} {z1:.6g}")
                w2(f"  patch rect {cover_mat} {nfY} {nfZ} {y0c:.6g} {z0:.6g} {y1c:.6g} {z0c:.6g}")
                w2(f"  patch rect {cover_mat} {nfY} {nfZ} {y0c:.6g} {z1c:.6g} {y1c:.6g} {z1:.6g}")
            else:
                w2(f"  patch rect 1 {nfY} {nfZ} {y0:.6g} {z0:.6g} {y1:.6g} {z1:.6g}")

            def _place_layer(y, n, dia, matTag=2, zL=None, zR=None):
                area = math.pi * (dia**2) / 4.0
                if zL is None:
                    # Longitudinal bar locations: do NOT include stirrup diameter.
                    zL = z0 + cover + dia/2.0
                if zR is None:
                    zR = z1 - cover - dia/2.0
                if n <= 1:
                    zs = [0.5*(zL+zR)]
                else:
                    zs = list(np.linspace(zL, zR, int(n)))
                for z in zs:
                    w2(f"  fiber {y:.6g} {float(z):.6g} {area:.6g} {matTag}")

            if kind == "sag":
                # RC rebar layers (sagging)
                top_layers = _layers_to_tuples(reb.get("sagging", {}).get("top_layers", []))
                bot_layers = _layers_to_tuples(reb.get("sagging", {}).get("bottom_layers", []))

                if top_layers:
                    y = y1 - (cover + top_layers[0][1]/2.0)
                    prev_d = top_layers[0][1]
                    _place_layer(y, top_layers[0][0], top_layers[0][1], 2)
                    for (n, dia) in top_layers[1:]:
                        y -= (prev_d/2.0 + layer_gap + dia/2.0)
                        _place_layer(y, n, dia, 2)
                        prev_d = dia

                if bot_layers:
                    y = y0 + (cover + bot_layers[0][1]/2.0)
                    prev_d = bot_layers[0][1]
                    _place_layer(y, bot_layers[0][0], bot_layers[0][1], 2)
                    for (n, dia) in bot_layers[1:]:
                        y += (prev_d/2.0 + layer_gap + dia/2.0)
                        _place_layer(y, n, dia, 2)
                        prev_d = dia

            elif kind == "hog":
                # Composite hogging section: add U-plate fibers (no rebar)
                # Side plates
                zL0 = z0 - t_side
                zL1 = z0
                zR0 = z1
                zR1 = z1 + t_side
                # Left side
                w2(f"  patch rect 3 {nfY} 2 {y0:.6g} {zL0:.6g} {y1:.6g} {zL1:.6g}")
                # Right side
                w2(f"  patch rect 3 {nfY} 2 {y0:.6g} {zR0:.6g} {y1:.6g} {zR1:.6g}")
                # Top plate
                yT0 = y1
                yT1 = y1 + t_top
                w2(f"  patch rect 3 2 {nfZ} {yT0:.6g} {zL0:.6g} {yT1:.6g} {zR1:.6g}")

            w2("}")
            w2("")

            # Zero-length section analysis
            w2("node 1 0.0 0.0")
            w2("node 2 0.0 0.0")
            w2("fix 1 1 1 1")
            w2("fix 2 0 1 0")
            w2("element zeroLengthSection 1 1 2 1")
            w2("")

            # Recorders
            if kind == "sag":
                def_file = res_dir / "mphi_section_sag_def.out"
                force_file = res_dir / "mphi_section_sag_force.out"
            else:
                def_file = res_dir / "mphi_section_hog_def.out"
                force_file = res_dir / "mphi_section_hog_force.out"
            w2(f'recorder Node -file "{def_file.as_posix()}" -time -node 2 -dof 3 disp')
            w2(f'recorder Node -file "{force_file.as_posix()}" -time -node 1 -dof 3 reaction')
            w2("")

            # Loading and analysis setup
            w2("timeSeries Constant 1")
            w2("pattern Plain 1 1 {")
            w2("  load 2 0.0 0.0 0.0")
            w2("}")
            w2("constraints Plain")
            w2("numberer Plain")
            w2("system BandGeneral")
            w2("test NormDispIncr 1e-10 200")
            w2("algorithm Newton")
            w2("integrator LoadControl 0.1")
            w2("analysis Static")
            w2("analyze 5")
            w2("loadConst -time 0.0")
            w2("")

            # Moment-curvature via displacement control (rotation DOF=3)
            w2("timeSeries Linear 2")
            w2("pattern Plain 2 2 {")
            w2("  load 2 0.0 0.0 1.0")
            w2("}")
            # Target curvature based on concrete ultimate strain
            epsU = abs(epscu)
            if conf_enabled and mconf:
                epsU = max(epsU, abs(float(mconf.get("epsccu", epscu))))
            Ku = (epsU / max(h/2.0, 1.0)) * (25.0 if kind == "hog" else 20.0)
            numIncr = 500
            dK = Ku / numIncr
            w2(f"integrator DisplacementControl 2 3 {dK:.6g}")
            w2("system SparseGeneral -piv")
            w2("test NormDispIncr 1e-10 200")
            w2("algorithm Newton")
            w2("analysis Static")
            w2("")
            w2(f"set numIncr {numIncr}")
            w2("for {set i 0} {$i < $numIncr} {incr i} {")
            w2("  set ok [analyze 1]")
            w2("  if {$ok != 0} {")
            w2('    puts "FAILED at step $i"')
            w2("    break")
            w2("  }")
            w2("}")
            Path(path).write_text("\\n".join(L) + "\\n", encoding="utf-8")

        _write_mphi_script(tcl_path.parent / "mphi_section_sag.tcl", "sag")
        _write_mphi_script(tcl_path.parent / "mphi_section_hog.tcl", "hog")
    except Exception:
        # Don't fail model build if section script generation fails
        pass


    tcl_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    return {
        "node_ids": node_ids,
        "x": {
            "xJL": xJL, "xJR": xJR, "xM": xM,
            "xLoadL": xLoadL, "xLoadR": xLoadR,
            "xSupportL": xL_end, "xSupportM": xM, "xSupportR": xR_end,
            "xPlate0": xP0, "xPlate1": xP1,
            "bolt_xs": bolt_xs,
            "top_xs": top_xs,
        },
    }
