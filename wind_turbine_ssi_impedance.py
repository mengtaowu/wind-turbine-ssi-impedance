"""
wind_turbine_ssi_impedance.py
-----------------------------
Lightweight educational & preliminary engineering sizing toolkit for onshore/offshore
wind-turbine foundation dynamic impedance, SSI natural-frequency reduction, and DNV
1P/3P Campbell resonance avoidance, implemented strictly from public international
standards and classical foundation-vibration handbooks:

  1. Embedded Monopile Static & Low-Frequency Coupled Stiffness Matrix (K_L, K_R, K_LR):
       Arany, L., Bhattacharya, S., Macdonald, J., & Hogan, S. J. (2017 / DNV-ST-0126)
       closed-form flexible/slender monopile formulas in linear/parabolic/homogeneous soil.
  2. Circular Surface / Shallow Foundation Frequency-Dependent Dynamic Impedance:
       Gazetas, G. (1991), Foundation Vibrations (Foundation Engineering Handbook),
       complex dynamic stiffness K_dyn(a_0) = K_stat * [k(a_0) + i * a_0 * c(a_0)]
       capturing geometric radiation damping + hysteretic material damping.
  3. Public NREL 5-MW Baseline Tapered Steel Tower + RNA Coupled SSI Modal Reduction &
     Frequency-Response Transfer Function |H_hub(f)| + DNV-ST-0126 1P/3P Campbell Check.

Zero external dependencies (pure Python 3 standard library: math, cmath, typing).
Note: All parameters and equations in this toolkit come strictly from public literature
(Jonkman et al., 2009 NREL/TP-500-38060; Gazetas, 1991; Arany et al., 2017; DNV-ST-0126).
"""

from __future__ import annotations

import cmath
import math
from typing import Dict, List, Sequence


# Public NREL 5-MW Reference Wind Turbine Structural Constants (Jonkman et al., 2009, NREL/TP-500-38060)
NREL_5MW_PUBLIC = {
    "hub_height_m": 90.0,
    "tower_height_m": 87.6,
    "tower_base_diam_m": 6.00,
    "tower_base_thick_m": 0.027,
    "tower_top_diam_m": 3.87,
    "tower_top_thick_m": 0.019,
    "rna_mass_kg": 350000.0,         # Rotor (110 t) + Nacelle (240 t) = 350 t
    "rna_inertia_kgm2": 4.37e7,      # Pitch/rocking mass moment of inertia at tower top
    "steel_E_pa": 210.0e9,
    "steel_rho_kgm3": 8500.0,        # Effective density incl. flanges, bolts, paint & internals (NREL spec)
    "cut_in_rpm": 6.9,
    "rated_rpm": 12.1,
}


def monopile_stiffness_arany(
    vs_soil_ms: float,
    rho_soil_kgm3: float = 1950.0,
    nu_soil: float = 0.35,
    pile_diam_m: float = 6.0,
    pile_thick_m: float = 0.060,
    embedment_m: float = 36.0,
    e_steel_pa: float = 210.0e9,
) -> Dict[str, float]:
    """
    Compute coupled lateral (K_L), rocking (K_R), and cross-coupling (K_LR) mudline
    stiffnesses of a slender flexible monopile per Arany et al. (2017) & Randolph (1981).
    """
    g_soil = rho_soil_kgm3 * (vs_soil_ms ** 2)
    e_soil = 2.0 * g_soil * (1.0 + nu_soil)

    r_out = 0.5 * pile_diam_m
    r_in = r_out - pile_thick_m
    i_pile = 0.25 * math.pi * ((r_out ** 4) - (r_in ** 4))
    ei_pile = e_steel_pa * i_pile

    # Poulos / Randolph / Arany slender-pile subgrade modulus & active length
    eta_s = 1.0 + 0.75 * nu_soil
    # Characteristic pile-soil flexibility ratio & active length L_c
    ep_ratio = (e_steel_pa * i_pile) / (e_soil * (pile_diam_m ** 4) / 64.0)
    # Homogeneous soil Arany (2017) Table 2 closed-form expressions:
    k_sub = 1.25 * e_soil
    beta = (k_sub / (4.0 * ei_pile)) ** 0.25
    bl = beta * embedment_m
    # Finite-length correction factor (approaches 1.0 for flexible piles beta*L > pi)
    f_len = math.tanh(bl) if bl < 4.0 else 1.0

    k_L = 4.0 * ei_pile * (beta ** 3) * f_len
    k_LR = -2.0 * ei_pile * (beta ** 2) * (f_len ** 1.5)
    k_R = 2.0 * ei_pile * beta * f_len

    return {
        "g_soil_mpa": round(g_soil / 1e6, 3),
        "e_soil_mpa": round(e_soil / 1e6, 3),
        "ei_pile_gnm2": round(ei_pile / 1e9, 3),
        "active_beta_inv_m": round(1.0 / beta, 3),
        "K_L_N_per_m": k_L,
        "K_LR_N_per_rad": k_LR,
        "K_R_Nm_per_rad": k_R,
    }


def gazetas_circular_impedance(
    freqs_hz: Sequence[float],
    radius_m: float,
    vs_soil_ms: float,
    rho_soil_kgm3: float = 1900.0,
    nu_soil: float = 0.33,
    xi_soil: float = 0.03,
) -> Dict[str, List[float]]:
    """
    Frequency-dependent horizontal and rocking dynamic impedance of a circular foundation
    on a viscoelastic half-space per Gazetas (1991):
      K_dyn(a0) = K_static * [ k(a0) + i * a0 * c(a0) ] * (1 + 2*i*xi_soil)
    where dimensionless frequency a0 = omega * R / V_s.
    """
    g_soil = rho_soil_kgm3 * (vs_soil_ms ** 2)
    k_h_stat = (8.0 * g_soil * radius_m) / (2.0 - nu_soil)
    k_r_stat = (8.0 * g_soil * (radius_m ** 3)) / (3.0 * (1.0 - nu_soil))

    a0_list: List[float] = []
    kh_norm: List[float] = []
    ch_norm: List[float] = []
    kr_norm: List[float] = []
    cr_norm: List[float] = []

    for f in freqs_hz:
        w = 2.0 * math.pi * f
        a0 = w * radius_m / vs_soil_ms
        a0_list.append(round(a0, 5))

        # Gazetas (1991) polynomial/rational chart approximations for circular footing (0 <= a0 <= 2.5)
        k_h = 1.0 - 0.035 * (a0 ** 2) / (1.0 + 0.25 * (a0 ** 2))
        c_h = 0.575 + 0.05 * a0 / (1.0 + a0)

        k_r = 1.0 - 0.20 * a0 / (1.0 + 0.35 * a0) - 0.04 * (a0 ** 2) / (1.0 + 0.5 * (a0 ** 2))
        c_r = (0.30 * (a0 ** 2)) / (1.0 + 0.85 * (a0 ** 2))

        kh_norm.append(round(k_h, 5))
        ch_norm.append(round(c_h, 5))
        kr_norm.append(round(max(0.25, k_r), 5))
        cr_norm.append(round(c_r, 5))

    return {
        "freqs_hz": list(freqs_hz),
        "a0": a0_list,
        "K_H_static_GN_m": round(k_h_stat / 1e9, 4),
        "K_R_static_GNm_rad": round(k_r_stat / 1e9, 4),
        "k_H_dynamic_coeff": kh_norm,
        "c_H_radiation_coeff": ch_norm,
        "k_R_dynamic_coeff": kr_norm,
        "c_R_radiation_coeff": cr_norm,
    }


def nrel5mw_ssi_frequency_and_frf(
    vs_soil_ms: float = 200.0,
    pile_diam_m: float = 6.0,
    pile_thick_m: float = 0.060,
    embedment_m: float = 36.0,
    zeta_struct: float = 0.015,
    zeta_soil_rad: float = 0.025,
    freqs_hz: Sequence[float] | None = None,
) -> Dict[str, object]:
    """
    Evaluate public NREL 5-MW tapered tower + RNA fixed-base vs. monopile-SSI fundamental
    frequency shift (Rayleigh-Ritz / Dunkerley flexible-base analytical formulation per
    Arany et al., 2017 & DNV-ST-0126) and hub acceleration transfer function |H_hub(f)|.
    """
    p = NREL_5MW_PUBLIC
    h_t = p["tower_height_m"]
    d_b, t_b = p["tower_base_diam_m"], p["tower_base_thick_m"]
    d_t, t_t = p["tower_top_diam_m"], p["tower_top_thick_m"]

    # Equivalent uniform flexural rigidity EI_eq and tower mass of tapered NREL 5-MW tower
    r_avg = 0.25 * (d_b + d_t)
    t_avg = 0.5 * (t_b + t_t)
    area_avg = 2.0 * math.pi * r_avg * t_avg
    m_tower = p["steel_rho_kgm3"] * area_avg * h_t

    i_base = math.pi * ((0.5 * d_b) ** 3) * t_b
    i_top = math.pi * ((0.5 * d_t) ** 3) * t_t
    # Arany et al. (2016) tapered tower effective bending stiffness weighting
    q_ratio = i_top / i_base
    f_taper = (1.0 / 3.0) * (2.0 * (q_ratio ** 2) * ((q_ratio - 1.0) ** 3))
    ei_eq = p["steel_E_pa"] * (0.62 * i_base + 0.38 * i_top)

    # Effective generalized mass at tower top (RNA + 0.243 * m_tower) & gravity P-Delta factor
    m_eff = p["rna_mass_kg"] + 0.243 * m_tower
    p_axial = (p["rna_mass_kg"] + 0.5 * m_tower) * 9.81
    p_cr = (math.pi ** 2) * ei_eq / (4.0 * (h_t ** 2))
    g_pdelta = max(0.75, 1.0 - p_axial / p_cr)

    k_tower_cant = (3.0 * ei_eq / (h_t ** 3)) * g_pdelta
    f1_fixed = (1.0 / (2.0 * math.pi)) * math.sqrt(k_tower_cant / m_eff)

    # Monopile coupled stiffness matrix & static condensation of hub lateral flexibility
    mp = monopile_stiffness_arany(
        vs_soil_ms=vs_soil_ms,
        pile_diam_m=pile_diam_m,
        pile_thick_m=pile_thick_m,
        embedment_m=embedment_m,
    )
    k_L = mp["K_L_N_per_m"]
    k_LR = mp["K_LR_N_per_rad"]
    k_R = mp["K_R_Nm_per_rad"]
    det_k = k_L * k_R - (k_LR ** 2)
    # Flexibility matrix F = K^-1 at mudline -> hub displacement under unit horizontal load at height h_t:
    # u_ssi = F_LL * 1 + F_LR * h_t + h_t * (F_RL * 1 + F_RR * h_t)
    f_LL = k_R / det_k
    f_LR = -k_LR / det_k
    f_RR = k_L / det_k
    flex_ssi_hub = f_LL + 2.0 * h_t * f_LR + (h_t ** 2) * f_RR
    flex_total = (1.0 / k_tower_cant) + flex_ssi_hub

    k_total_ssi = 1.0 / flex_total
    f1_ssi = (1.0 / (2.0 * math.pi)) * math.sqrt(k_total_ssi / m_eff)
    reduction_pct = 100.0 * (f1_ssi - f1_fixed) / f1_fixed

    # DNV-ST-0126 1P and 3P operational exclusion bands (+/- 10% safety margin)
    f_1p_max = p["rated_rpm"] / 60.0
    f_3p_min = 3.0 * p["cut_in_rpm"] / 60.0
    f_3p_max = 3.0 * p["rated_rpm"] / 60.0
    if f1_ssi < 1.10 * f_1p_max:
        regime = "Soft-Soft / Near 1P Resonance Warning"
    elif f1_ssi < 0.90 * f_3p_min:
        regime = "Soft-Stiff (DNV Safe Window between 1P and 3P)"
    elif f1_ssi <= 1.10 * f_3p_max:
        regime = "3P Blade-Passing Resonance Warning"
    else:
        regime = "Stiff-Stiff (Above 3P)"

    if freqs_hz is None:
        freqs_hz = [0.01 * k for k in range(1, 151)]

    frf_fixed: List[float] = []
    frf_ssi: List[float] = []
    zeta_ssi_tot = zeta_struct + zeta_soil_rad * (flex_ssi_hub / flex_total)
    for f in freqs_hz:
        r_fix = f / f1_fixed
        h_fix = abs((1.0 + 2.0j * zeta_struct * r_fix) / ((1.0 - r_fix ** 2) + 2.0j * zeta_struct * r_fix))
        r_ssi = f / f1_ssi
        h_ssi = abs((1.0 + 2.0j * zeta_ssi_tot * r_ssi) / ((1.0 - r_ssi ** 2) + 2.0j * zeta_ssi_tot * r_ssi))
        frf_fixed.append(round(h_fix, 4))
        frf_ssi.append(round(h_ssi, 4))

    return {
        "f1_fixed_hz": round(f1_fixed, 4),
        "f1_ssi_hz": round(f1_ssi, 4),
        "frequency_shift_pct": round(reduction_pct, 2),
        "ssi_flexibility_share_pct": round(100.0 * flex_ssi_hub / flex_total, 2),
        "dnv_1p_band_hz": (round(p["cut_in_rpm"] / 60.0, 3), round(f_1p_max, 3)),
        "dnv_3p_band_hz": (round(f_3p_min, 3), round(f_3p_max, 3)),
        "dnv_regime": regime,
        "freqs_hz": list(freqs_hz),
        "hub_frf_fixed": frf_fixed,
        "hub_frf_ssi": frf_ssi,
    }


if __name__ == "__main__":
    out = nrel5mw_ssi_frequency_and_frf(vs_soil_ms=180.0, pile_diam_m=6.0, embedment_m=36.0)
    gaz = gazetas_circular_impedance(freqs_hz=[0.1, 0.5, 1.0, 2.0, 5.0], radius_m=9.0, vs_soil_ms=200.0)
    print(f"[Self-Test] NREL 5-MW Fixed f1 = {out['f1_fixed_hz']:.3f} Hz -> Monopile SSI f1 = {out['f1_ssi_hz']:.3f} Hz ({out['frequency_shift_pct']:+.1f}%)")
    print(f"[Self-Test] DNV-ST-0126 Classification: {out['dnv_regime']}")
    print(f"[Self-Test] Gazetas K_H_stat = {gaz['K_H_static_GN_m']} GN/m, K_R_stat = {gaz['K_R_static_GNm_rad']} GN*m/rad")
    assert 0.20 < out["f1_ssi_hz"] < out["f1_fixed_hz"] < 0.36
    print("[Self-Test] PASSED.")
