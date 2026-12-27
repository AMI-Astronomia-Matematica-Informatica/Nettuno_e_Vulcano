import math
import time
import tkinter as tk
from tkinter import messagebox
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.widgets import Button, RadioButtons
import numpy as np

plt.rcParams.update({
    "toolbar": "None",
    "font.family": "serif",
    "axes.edgecolor": "black",
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Parametri astronomici reali di Mercurio
M_SUN = 1.0
A_MERC = 0.3871
E_MERC = 0.2056
B_MERC = A_MERC * math.sqrt(1.0 - E_MERC * E_MERC)
R_PERI = A_MERC * (1.0 - E_MERC)
R_AFEL = A_MERC * (1.0 + E_MERC)

# Pianeti perturbatori da Figura 6 della dispensa:
# (nome, semiasse a_k [UA], contributo secolare di Le Verrier [arcsec/secolo])
LE_VERRIER_PLANETS = (
    ("Venere", 0.7233, 274.5),
    ("Giove", 5.2034, 153.6),
    ("Terra", 1.0000, 92.6),
    ("Saturno", 9.5371, 7.3),
    ("Marte", 1.5237, 2.3),
    ("Altri", 19.1913, 0.2),
)

GR_PRECESSION_BASE = 42.98
DEFAULT_ORBITS = 0

_PSI = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
_COS_PSI = np.cos(_PSI)
_DPSI = 2.0 * np.pi / _PSI.size


def laplace_b32_1(alpha):
  """Coefficiente di Laplace b_{3/2}^{(1)}(alpha) nella teoria secolare di Le Verrier."""
  alpha = min(max(alpha, 1e-4), 0.92)
  denom = (1.0 - 2.0 * alpha * _COS_PSI + alpha * alpha) ** 1.5
  return float(np.sum(_COS_PSI / denom) * (_DPSI / math.pi))


def _raw_secular_factor(a, a_k, m_sun):
  alpha = a / a_k
  n_rel = math.sqrt(m_sun / (a**3))
  return n_rel * (alpha * alpha) * laplace_b32_1(alpha)


_PLANET_WEIGHTS = tuple(
    (name, a_k, ref_arcsec / _raw_secular_factor(A_MERC, a_k, 1.0))
    for name, a_k, ref_arcsec in LE_VERRIER_PLANETS
)


def leverrier_precession_arcsec_per_century(m_sun=M_SUN, a=A_MERC):
  """Somma dei contributi secolari dei pianeti esterni [arcsec/secolo]."""
  return sum(
      weight * _raw_secular_factor(a, a_k, m_sun)
      for _, a_k, weight in _PLANET_WEIGHTS
  )


def rotated_axes_segments(a, e, omega):
  """Segmenti di asse maggiore e minore dell'ellisse ruotata di un angolo omega."""
  b = a * math.sqrt(1.0 - e * e)
  c = a * e
  cos_w = math.cos(omega)
  sin_w = math.sin(omega)
  cx = -c * cos_w
  cy = -c * sin_w
  major = np.array([
      [cx - a * cos_w, cy - a * sin_w],
      [cx + a * cos_w, cy + a * sin_w],
  ])
  minor = np.array([
      [cx + b * sin_w, cy - b * cos_w],
      [cx - b * sin_w, cy + b * cos_w],
  ])
  return [major, minor]


def kepler_orbit(a, e, n_orbits=0, omega=0.0, n_pts_per_orbit=260):
  turns = 1 if n_orbits <= 0 else n_orbits
  n_pts = int(round(n_pts_per_orbit * turns))
  theta = np.linspace(0.0, 2.0 * np.pi * turns, n_pts)
  r = a * (1.0 - e * e) / (1.0 + e * np.cos(theta))
  phi = theta + omega
  return np.column_stack((r * np.cos(phi), r * np.sin(phi)))


def secular_precessing_orbit(
    a, e, dphi_per_orbit, n_orbits=0, n_pts_per_orbit=320
):
  """Ellisse osculatrice il cui perielio avanza di dphi_per_orbit a ogni rivoluzione."""
  r_p = a * (1.0 - e)
  if n_orbits <= 0:
    return kepler_orbit(a, e, n_orbits=1, omega=0.0), np.array([[r_p, 0.0]])
  n_pts = int(round(n_pts_per_orbit * n_orbits))
  theta = np.linspace(0.0, 2.0 * math.pi * n_orbits, n_pts)
  r = a * (1.0 - e * e) / (1.0 + e * np.cos(theta))
  omega = (dphi_per_orbit / (2.0 * math.pi)) * theta
  phi = theta + omega
  traj = np.column_stack((r * np.cos(phi), r * np.sin(phi)))
  omega_p = dphi_per_orbit * np.arange(0, n_orbits + 1)
  peri = np.column_stack((r_p * np.cos(omega_p), r_p * np.sin(omega_p)))
  return traj, peri


def build_grid_segments(GX, GY, m_sun, relativistic=False):
  """Reticolo 2D deformato dal solo campo solare (coerente con il profilo w(r))."""
  if not relativistic:
    DX, DY = GX, GY
  else:
    soft = 0.14
    rx = -GX
    ry = -GY
    r2 = rx * rx + ry * ry + soft * soft
    pull = np.clip(0.055 * m_sun / r2, 0.0, 0.42)
    DX = GX + rx * pull
    DY = GY + ry * pull
  rows = np.stack((DX, DY), axis=-1)
  cols = np.stack((DX.T, DY.T), axis=-1)
  return np.concatenate((rows, cols), axis=0)


MODES = (
    "Newtoniano puro",
    "Relativistico puro",
    "Newtoniano perturbato",
    "Realtà (Perturbativo + Relativistico)",
)

EXAG_CHOICES = (
    ("500x", 500.0),
    ("2500x", 2500.0),
    ("25000x", 25000.0),
)
EXAG_MAP = dict(EXAG_CHOICES)
DEFAULT_EXAG_LABEL = "500x"

ORBITS_PER_CENTURY = 100.0 / 0.2408467
TRAIL_MAX_ORBITS = 16
ANIM_INTERVAL_MS = 16

VIEW_LIM = 0.82
Z_LIM = 0.24
grid_vals = np.linspace(-1.05, 1.05, 21)
GX, GY = np.meshgrid(grid_vals, grid_vals)

_SIDE_X = np.linspace(-VIEW_LIM, VIEW_LIM, 240)
_WELL_BOTTOM = -0.18
# Raggio di Schwarzschild effettivo scalato a scopo didattico (in UA; reale ~ 2.0e-8 UA)
_R_SCHW_VIS = 0.02


def well_depth_from_radius(r, relativistic=False):
  """Paraboloide di Flamm scalato: w(r) = 2 * sqrt(r_s * (r - r_s)), traslato con bordo a 0 e gola a _WELL_BOTTOM."""
  r_arr = np.asarray(r, dtype=float)
  if not relativistic:
    return np.zeros_like(r_arr, dtype=float)
  r_eff = np.maximum(r_arr, _R_SCHW_VIS)
  flamm = 2.0 * np.sqrt(_R_SCHW_VIS * (r_eff - _R_SCHW_VIS))
  flamm_edge = 2.0 * math.sqrt(_R_SCHW_VIS * (VIEW_LIM - _R_SCHW_VIS))
  return _WELL_BOTTOM * (1.0 - flamm / flamm_edge)


def side_z_coords(x_arr, y_arr, relativistic=False):
  """Quota di Mercurio sul paraboloide di Flamm scalato al raggio vero r = sqrt(x^2 + y^2)."""
  x_a = np.asarray(x_arr, dtype=float)
  if not relativistic:
    return np.zeros_like(x_a, dtype=float)
  return well_depth_from_radius(np.hypot(x_a, y_arr), relativistic=True)


def build_side_well_z(relativistic=False):
  """Profilo di taglio Y = 0 del paraboloide di Flamm scalato."""
  return well_depth_from_radius(np.abs(_SIDE_X), relativistic=relativistic)


def build_side_geodesic_segments(relativistic=False):
  """Sezioni Y = cost. e meridiani radiali sul paraboloide di Flamm scalato."""
  if not relativistic:
    return []
  segments = []
  xs = np.linspace(-VIEW_LIM, VIEW_LIM, 140)
  for y_val in (-0.52, -0.34, -0.20, -0.10, 0.10, 0.20, 0.34, 0.52):
    z = well_depth_from_radius(np.hypot(xs, y_val), relativistic=True)
    segments.append(np.column_stack((xs, z)))
  rs = np.linspace(_R_SCHW_VIS, VIEW_LIM, 80)
  z_rad = well_depth_from_radius(rs, relativistic=True)
  for az_deg in range(0, 180, 22):
    x_proj = rs * math.cos(math.radians(az_deg))
    segments.append(np.column_stack((x_proj, z_rad)))
    segments.append(np.column_stack((-x_proj, z_rad)))
  return segments


_P_MERC = A_MERC * (1.0 - E_MERC * E_MERC)
_RING_THETA = np.linspace(0.0, 2.0 * math.pi, 96)
_RING_SCALES = (1.03, 1.14, 1.27, 1.42, 1.60)
_RING_COLORS = ("#5c5c5c", "#7d7d7d", "#9e9e9e", "#bdbdbd", "#dadada")


def build_perturbation_ring_segments(omega=0.0):
  """Famiglia di 5 ellissi esterne ruotate di omega (sfumatura vettoriale)."""
  phi = _RING_THETA + omega
  cos_p = np.cos(phi)
  sin_p = np.sin(phi)
  r_base = _P_MERC / (1.0 + E_MERC * np.cos(_RING_THETA))
  return [
      np.column_stack((s * r_base * cos_p, s * r_base * sin_p))
      for s in _RING_SCALES
  ]


def build_side_perturbation_ring_segments(omega=0.0, relativistic=False):
  """Proiezione X-w degli stessi 5 anelli ruotati di omega."""
  segs_2d = build_perturbation_ring_segments(omega)
  return [
      np.column_stack((
          seg[:, 0],
          side_z_coords(seg[:, 0], seg[:, 1], relativistic=relativistic),
      ))
      for seg in segs_2d
  ]


##################################################################### BLOCCO 2

FIG_W, FIG_H = 14.0, 8.6
fig = plt.figure(figsize=(FIG_W, FIG_H))
fig.canvas.manager.set_window_title("Mercurio - Newton vs Einstein")

fig.suptitle(
    "Mercurio - Orbita e Precessione Perielio",
    fontsize=13.5,
    fontweight="bold",
    y=0.965,
)

ORB_X0 = 0.065
ORB_Y0 = 0.295
ORB_H = 0.61
ORB_W = ORB_H * (FIG_H / FIG_W)
ORB_TOP = ORB_Y0 + ORB_H

ax_orb = fig.add_axes([ORB_X0, ORB_Y0, ORB_W, ORB_H])
ax_orb.set_aspect("equal", "box")
ax_orb.set_xlim(-VIEW_LIM, VIEW_LIM)
ax_orb.set_ylim(-VIEW_LIM, VIEW_LIM)
ax_orb.set_ylabel("Y Eliocentrico [UA]", fontsize=9.8)
ax_orb.tick_params(labelbottom=False)

pert_rings_lc = LineCollection(
    [],
    colors=_RING_COLORS,
    linewidths=(1.5, 1.3, 1.1, 0.9, 0.7),
    linestyles="--",
    zorder=0.5,
)
ax_orb.add_collection(pert_rings_lc)

grid_lc = LineCollection([], colors="#b8b8b8", linewidths=0.6, zorder=1)
ax_orb.add_collection(grid_lc)

cx_merc = -A_MERC * E_MERC
ax_orb.plot(
    [cx_merc - A_MERC, cx_merc + A_MERC],
    [0.0, 0.0],
    color="#888888",
    ls=":",
    lw=0.85,
    zorder=3,
)
ax_orb.plot(
    [cx_merc, cx_merc],
    [-B_MERC, B_MERC],
    color="#888888",
    ls=":",
    lw=0.85,
    zorder=3,
)

rot_axes_lc = LineCollection(
    [],
    colors="black",
    linewidths=0.95,
    linestyles="-.",
    label="Semiassi",
    zorder=3,
)
ax_orb.add_collection(rot_axes_lc)

(line_merc,) = ax_orb.plot(
    [], [], color="black", ls="-", lw=1.05, label="Mercurio", zorder=4
)
peri_scatter = ax_orb.scatter(
    [],
    [],
    s=26,
    facecolor="white",
    edgecolor="black",
    lw=1.0,
    label="Perieli successivi",
    zorder=5,
)
h_sun = ax_orb.scatter(
    [0.0], [0.0], s=110, color="black", label="Sole", zorder=6
)
merc_marker = ax_orb.scatter([], [], s=40, color="black", zorder=6)

SIDE_H = ORB_W * (FIG_W / FIG_H) * (Z_LIM / VIEW_LIM)
SIDE_Y0 = 0.085
ax_side = fig.add_axes([ORB_X0, SIDE_Y0, ORB_W, SIDE_H])
ax_side.set_aspect("equal", "box")
ax_side.set_xlim(-VIEW_LIM, VIEW_LIM)
ax_side.set_ylim(-Z_LIM, Z_LIM)
ax_side.set_xlabel("X Eliocentrico [UA]", fontsize=9.8)
ax_side.set_ylabel(r"$w(r)$ [UA scalate]", fontsize=9.2)
ax_side.set_title("Paraboloide di Flamm scalato (X–w)", fontsize=9.0, pad=4)
ax_side.axhline(0.0, color="#c8c8c8", ls=":", lw=0.75, zorder=1)

side_pert_rings_lc = LineCollection(
    [],
    colors=_RING_COLORS,
    linewidths=(1.2, 1.0, 0.9, 0.75, 0.6),
    linestyles="--",
    zorder=0.5,
)
ax_side.add_collection(side_pert_rings_lc)

(side_well_line,) = ax_side.plot(
    _SIDE_X,
    build_side_well_z(False),
    color="#555555",
    ls="--",
    lw=1.0,
    zorder=2.2,
)

side_geodesics_lc = LineCollection(
    [], colors="#c4c4c4", linewidths=0.55, zorder=1.6
)
ax_side.add_collection(side_geodesics_lc)
(side_line_merc,) = ax_side.plot(
    [], [], color="black", ls="-", lw=1.0, zorder=4
)
side_peri_scatter = ax_side.scatter(
    [], [], s=18, facecolor="white", edgecolor="black", lw=0.9, zorder=5
)
side_sun_marker = ax_side.scatter([0.0], [0.0], s=80, color="black", zorder=6)
side_merc_marker = ax_side.scatter([], [], s=32, color="black", zorder=6)

# Marcatori etichettati di perielio e afelio correnti sul grafico X-w
side_apsis_peri_marker = ax_side.scatter(
    [], [], s=34, marker="v", facecolor="white", edgecolor="black", lw=1.1, zorder=7
)
side_apsis_afel_marker = ax_side.scatter(
    [], [], s=34, marker="^", facecolor="white", edgecolor="black", lw=1.1, zorder=7
)
side_apsis_peri_label = ax_side.annotate(
    "",
    xy=(0.0, 0.0),
    xytext=(0, -14),
    textcoords="offset points",
    ha="center",
    va="top",
    fontsize=7.1,
    color="black",
    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#666666", lw=0.6),
    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.65),
    zorder=8,
)
side_apsis_afel_label = ax_side.annotate(
    "",
    xy=(0.0, 0.0),
    xytext=(0, 14),
    textcoords="offset points",
    ha="center",
    va="bottom",
    fontsize=7.1,
    color="black",
    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#666666", lw=0.6),
    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.65),
    zorder=8,
)

for x_proj in (cx_merc - A_MERC, cx_merc + A_MERC):
  ax_orb.axvline(x_proj, color="#d0d0d0", ls=":", lw=0.7, zorder=0.8)
  ax_side.axvline(x_proj, color="#d0d0d0", ls=":", lw=0.7, zorder=0.8)


def add_labeled_frame(x, y, w, h, title):
  rect = mpatches.FancyBboxPatch(
      (x, y),
      w,
      h,
      boxstyle="square,pad=0.0",
      transform=fig.transFigure,
      facecolor="none",
      edgecolor="black",
      linewidth=0.95,
      zorder=2,
  )
  fig.patches.append(rect)
  fig.text(
      x + 0.012,
      y + h,
      f" {title} ",
      va="center",
      ha="left",
      fontsize=9.2,
      fontweight="bold",
      backgroundcolor="white",
      zorder=3,
  )


ax_orb.legend(
    handles=[rot_axes_lc, line_merc, peri_scatter, h_sun],
    loc="upper left",
    bbox_to_anchor=(1.02, 1.0),
    borderaxespad=0.0,
    fontsize=8.6,
    frameon=True,
    facecolor="white",
    edgecolor="black",
)

SCEN_X, SCEN_W, SCEN_H = 0.635, 0.315, 0.255
SCEN_Y = ORB_TOP - SCEN_H
add_labeled_frame(SCEN_X, SCEN_Y, SCEN_W, SCEN_H, "Scenari")

mode_buttons = {}
for idx, label in enumerate(MODES):
  y_pos = (SCEN_Y + SCEN_H - 0.064) - idx * 0.054
  ax_btn = fig.add_axes([SCEN_X + 0.015, y_pos, SCEN_W - 0.030, 0.044])
  btn = Button(ax_btn, label, color="#f2f2f2", hovercolor="#dcdcdc")
  btn.label.set_fontsize(8.9)
  mode_buttons[label] = btn

ANIM_X, ANIM_W, ANIM_H = 0.635, 0.315, 0.148
ANIM_Y = SCEN_Y - 0.036 - ANIM_H
add_labeled_frame(ANIM_X, ANIM_Y, ANIM_W, ANIM_H, "Animazione")

ax_anim = fig.add_axes([ANIM_X + 0.015, ANIM_Y + 0.080, ANIM_W - 0.030, 0.048])
btn_anim = Button(ax_anim, "Avvia", color="#f2f2f2", hovercolor="#e0e0e0")
btn_anim.label.set_fontsize(9.3)

ax_reset = fig.add_axes([ANIM_X + 0.015, ANIM_Y + 0.018, ANIM_W - 0.030, 0.048])
btn_reset = Button(ax_reset, "Reset", color="#f2f2f2", hovercolor="#e0e0e0")
btn_reset.label.set_fontsize(9.3)

NOTE_Y = ANIM_Y - 0.018
scenario_note_text = fig.text(
    ANIM_X + ANIM_W * 0.5,
    NOTE_Y,
    "",
    ha="center",
    va="top",
    fontsize=9.0,
    fontweight="bold",
    color="black",
)

EXAG_X, EXAG_W, EXAG_H = 0.635, 0.315, 0.120
EXAG_Y = NOTE_Y - 0.046 - EXAG_H
add_labeled_frame(EXAG_X, EXAG_Y, EXAG_W, EXAG_H, "Fattore Amplificazione")

ax_exag = fig.add_axes(
    [EXAG_X + 0.018, EXAG_Y + 0.010, EXAG_W - 0.036, EXAG_H - 0.026],
    facecolor="white",
)
for _sp in ax_exag.spines.values():
  _sp.set_visible(False)
_exag_labels = [lbl for lbl, _ in EXAG_CHOICES]
radio_exag = RadioButtons(
    ax_exag,
    _exag_labels,
    active=_exag_labels.index(DEFAULT_EXAG_LABEL),
    activecolor="black",
    useblit=False,
)

for _lbl in radio_exag.labels:
  _lbl.set_fontsize(9.0)

################################################################# BLOCCO 3

ORBIT_PERIOD_SEC = 1.0
active_mode = MODES[0]
active_exag_label = DEFAULT_EXAG_LABEL
_resetting = False
_anim_running = False
_exag_locked = False
_anim_orbits = 0.0
_last_tick = 0.0
_last_reported_orbit = DEFAULT_ORBITS
_last_grid_mode = None
_blit_bg = None
_side_bg = None
_in_refresh = False

for _art in (
    pert_rings_lc,
    side_pert_rings_lc,
    grid_lc,
    side_geodesics_lc,
    side_well_line,
    side_sun_marker,
    line_merc,
    merc_marker,
    peri_scatter,
    rot_axes_lc,
    h_sun,
    side_line_merc,
    side_merc_marker,
    side_peri_scatter,
    side_apsis_peri_marker,
    side_apsis_afel_marker,
    side_apsis_peri_label,
    side_apsis_afel_label,
):
  _art.set_animated(True)


def scenario_params(mode):
  pert_arcsec = leverrier_precession_arcsec_per_century(M_SUN, A_MERC)
  if mode == "Newtoniano puro":
    return 0.0, 0.0, 1.0, "Newtoniano puro"
  factor = EXAG_MAP[active_exag_label]
  if mode == "Relativistico puro":
    rate = GR_PRECESSION_BASE
    note = f"Relativistico puro:  $+{rate:.2f}''$/sec"
  elif mode == "Newtoniano perturbato":
    rate = pert_arcsec
    note = f"Newtoniano perturbato: $+{rate:.1f}''$/sec"
  else:
    rate = pert_arcsec + GR_PRECESSION_BASE
    note = f"Realtà (Perturbativo + Relativistico): $+{rate:.2f}''$/sec"
  vis_deg = (rate / (3600.0 * ORBITS_PER_CENTURY)) * factor
  return rate, math.radians(vis_deg), factor, note


def _format_real_count(val):
  return f"{val:.1f}" if val < 10.0 else f"{int(round(val))}"


def show_stop_summary_popup(mode, vis_orbits):
  """Calcola orbite e anni reali coerenti con l'angolo disegnato."""
  rate_arcsec, dphi_rad, factor, _ = scenario_params(mode)
  theta_end = true_anomaly_from_mean(2.0 * math.pi * vis_orbits, E_MERC)
  omega_rad = (
      0.0
      if mode == "Newtoniano puro"
      else (dphi_rad / (2.0 * math.pi)) * theta_end
  )
  vis_angle_deg = math.degrees(omega_rad)
  vis_angle_arcsec = vis_angle_deg * 3600.0

  if mode == "Newtoniano puro":
    exact_orbits = vis_orbits
    exact_years = (vis_orbits / ORBITS_PER_CENTURY) * 100.0
  else:
    exact_years = (vis_angle_arcsec / rate_arcsec) * 100.0
    exact_orbits = (exact_years / 100.0) * ORBITS_PER_CENTURY

  lines = [
      f"Scenario: {mode} - {int(factor)}x",
      f"Angolo visualizzato: +{vis_angle_deg:.2f}°",
      f"Orbite reali corrispondenti: {_format_real_count(exact_orbits)}",
      f"Anni reali corrispondenti: {_format_real_count(exact_years)}",
  ]
  root = tk.Tk()
  root.withdraw()
  root.attributes("-topmost", True)
  messagebox.showinfo(
      "Dati reali corrispondenti all'angolo visualizzato",
      "\n".join(lines),
      parent=root,
  )
  root.destroy()


def true_anomaly_from_mean(mean_anom, e):
  M = mean_anom % (2.0 * math.pi)
  turns = math.floor(mean_anom / (2.0 * math.pi))
  E = M + e * math.sin(M)
  for _ in range(3):
    E -= (E - e * math.sin(E) - M) / (1.0 - e * math.cos(E))
  s = math.sqrt((1.0 + e) / (1.0 - e))
  nu = 2.0 * math.atan2(s * math.sin(0.5 * E), math.cos(0.5 * E))
  if nu < 0.0:
    nu += 2.0 * math.pi
  return turns * 2.0 * math.pi + nu


def style_mode_buttons():
  modes_disabled = _anim_running or _exag_locked
  for label, btn in mode_buttons.items():
    is_active = label == active_mode
    if is_active:
      bg, hover, fg = "black", "black", "white"
    elif modes_disabled:
      bg, hover, fg = "#f5f5f5", "#f5f5f5", "#888888"
    else:
      bg, hover, fg = "#f2f2f2", "#dcdcdc", "black"
    btn.color = bg
    btn.hovercolor = hover
    btn.ax.set_facecolor(bg)
    btn.label.set_color(fg)
    btn.label.set_fontweight("bold" if is_active else "normal")
    for spine in btn.ax.spines.values():
      spine.set_linewidth(1.6 if is_active else 0.9)
      spine.set_edgecolor(
          "#888888" if (modes_disabled and not is_active) else "black"
      )


def style_anim_controls():
  bg_a = "black" if _anim_running else "#f2f2f2"
  fg_a = "white" if _anim_running else "black"
  btn_anim.color = bg_a
  btn_anim.hovercolor = bg_a if _anim_running else "#e0e0e0"
  btn_anim.ax.set_facecolor(bg_a)
  btn_anim.label.set_color(fg_a)
  btn_anim.label.set_text("Ferma" if _anim_running else "Avvia")

  bg_r = "#f5f5f5" if _anim_running else "#f2f2f2"
  fg_r = "#999999" if _anim_running else "black"
  edge_r = "#999999" if _anim_running else "black"
  btn_reset.color = bg_r
  btn_reset.hovercolor = bg_r if _anim_running else "#e0e0e0"
  btn_reset.ax.set_facecolor(bg_r)
  btn_reset.label.set_color(fg_r)
  for spine in btn_reset.ax.spines.values():
    spine.set_edgecolor(edge_r)

  exag_disabled = (
      _anim_running or _exag_locked or active_mode == "Newtoniano puro"
  )
  for lbl in radio_exag.labels:
    lbl.set_color("#888888" if exag_disabled else "black")
#############################
   
  exag_disabled = (
      _anim_running or _exag_locked or active_mode == "Newtoniano puro"
  )
  col_exag = "#888888" if exag_disabled else "black"
  n_exag = len(_exag_labels)
  for lbl in radio_exag.labels:
    lbl.set_color(col_exag)

  radio_exag.set_radio_props({
      "facecolor": [col_exag] * n_exag,
      "edgecolor": [col_exag] * n_exag,
  })

  '''
  if hasattr(radio_exag, "_buttons"):
    radio_exag._buttons.set_edgecolor(col_exag)
    idx_active = _exag_labels.index(active_exag_label)
    fcs = [
        col_exag if i == idx_active else "none"
        for i in range(len(_exag_labels))
    ]
    radio_exag._buttons.set_facecolor(fcs)
  elif hasattr(radio_exag, "circles"):
    idx_active = _exag_labels.index(active_exag_label)
    for i, circ in enumerate(radio_exag.circles):
      circ.set_edgecolor(col_exag)
      circ.set_facecolor(col_exag if i == idx_active else "white")
    '''
  ''' 
  exag_disabled = (
      _anim_running or _exag_locked or active_mode == "Newtoniano puro"
  )
  col_exag = "#888888" if exag_disabled else "black"
  for lbl in radio_exag.labels:
    lbl.set_color(col_exag)

  if hasattr(radio_exag, "set_radio_props"):
    radio_exag.set_radio_props({"edgecolor": [col_exag] * len(_exag_labels)})
  if hasattr(radio_exag, "set_activecolor"):
    radio_exag.set_activecolor(col_exag)
  elif hasattr(radio_exag, "_buttons"):
    radio_exag._buttons.set_edgecolor(col_exag)
    idx_active = _exag_labels.index(active_exag_label)
    fcs = [
        col_exag if i == idx_active else "none"
        for i in range(len(_exag_labels))
    ]
    radio_exag._buttons.set_facecolor(fcs)
    '''
##############################

def set_controls_locked(locked):
  controls_disabled = locked or _exag_locked
  exag_disabled = controls_disabled or active_mode == "Newtoniano puro"
  for btn in mode_buttons.values():
    btn.set_active(not controls_disabled)
  btn_reset.set_active(not locked)
  radio_exag.active = not exag_disabled
  style_mode_buttons()
  style_anim_controls()


def refresh_static_layer(omega=0.0):
  global _last_grid_mode, _blit_bg, _side_bg, _in_refresh
  _in_refresh = True
  try:
    mode = active_mode
    is_rel = mode in ("Relativistico puro", "Realtà (Perturbativo + Relativistico)")
    is_pert = mode in ("Newtoniano perturbato", "Realtà (Perturbativo + Relativistico)")
    _, _, _, subtitle = scenario_params(mode)
    scenario_note_text.set_text(subtitle)
    ax_side.set_title(
        "Paraboloide di Flamm scalato (X–w)" if is_rel else "Piano orbitale (X–w)",
        fontsize=9.0,
        pad=4,
    )
    ax_side.set_ylabel(
        r"$w(r)$ [UA scalate]" if is_rel else r"$w$ [UA scalate]",
        fontsize=9.2,
    )


    pert_rings_lc.set_visible(is_pert)
    side_pert_rings_lc.set_visible(is_pert)
    if is_pert:
      pert_rings_lc.set_segments(build_perturbation_ring_segments(omega))
      side_pert_rings_lc.set_segments(
          build_side_perturbation_ring_segments(omega, relativistic=is_rel)
      )
    if _last_grid_mode != is_rel:
      grid_lc.set_segments(
          build_grid_segments(GX, GY, M_SUN, relativistic=is_rel)
      )
      side_well_line.set_ydata(build_side_well_z(relativistic=is_rel))
      side_geodesics_lc.set_segments(
          build_side_geodesic_segments(relativistic=is_rel)
      )
      z_sun = float(well_depth_from_radius(0.0, relativistic=is_rel))
      side_sun_marker.set_offsets(np.array([[0.0, z_sun]]))
      _last_grid_mode = is_rel

    fig.canvas.draw()

    orb_pos = ax_orb.get_position()
    side_pos = ax_side.get_position()
    fig_w_in, fig_h_in = fig.get_size_inches()
    target_h = orb_pos.width * (fig_w_in / fig_h_in) * (Z_LIM / VIEW_LIM)
    if (
        abs(side_pos.x0 - orb_pos.x0) > 1e-6
        or abs(side_pos.width - orb_pos.width) > 1e-6
        or abs(side_pos.height - target_h) > 1e-6
    ):
      ax_side.set_position([orb_pos.x0, side_pos.y0, orb_pos.width, target_h])
      ax_side.set_xlim(ax_orb.get_xlim())
      ax_side.set_ylim(-Z_LIM, Z_LIM)
      fig.canvas.draw()

    _blit_bg = fig.canvas.copy_from_bbox(ax_orb.bbox)
    _side_bg = fig.canvas.copy_from_bbox(ax_side.bbox)
  finally:
    _in_refresh = False


def blit_dynamic():
  is_pert = active_mode in ("Newtoniano perturbato", "Realtà (Perturbativo + Relativistico)")
  if _blit_bg is not None:
    fig.canvas.restore_region(_blit_bg)
    if is_pert:
      ax_orb.draw_artist(pert_rings_lc)
    ax_orb.draw_artist(grid_lc)
    ax_orb.draw_artist(rot_axes_lc)
    ax_orb.draw_artist(line_merc)
    ax_orb.draw_artist(peri_scatter)
    ax_orb.draw_artist(merc_marker)
    ax_orb.draw_artist(h_sun)
    fig.canvas.blit(ax_orb.bbox)
  if _side_bg is not None:
    fig.canvas.restore_region(_side_bg)
    if is_pert:
      ax_side.draw_artist(side_pert_rings_lc)
    ax_side.draw_artist(side_geodesics_lc)
    ax_side.draw_artist(side_well_line)
    ax_side.draw_artist(side_line_merc)
    ax_side.draw_artist(side_peri_scatter)
    ax_side.draw_artist(side_sun_marker)
    ax_side.draw_artist(side_merc_marker)
    ax_side.draw_artist(side_apsis_peri_marker)
    ax_side.draw_artist(side_apsis_afel_marker)
    ax_side.draw_artist(side_apsis_peri_label)
    ax_side.draw_artist(side_apsis_afel_label)
    fig.canvas.blit(ax_side.bbox)


################################################################### BLOCCO 3

_current_omega = 0.0


def _update_side_apsis_annotations(omega, is_rel):
  """Aggiorna posizione ed etichette di perielio e afelio su X-w."""
  xp = R_PERI * math.cos(omega)
  xa = -R_AFEL * math.cos(omega)
  wp = float(well_depth_from_radius(R_PERI, relativistic=is_rel))
  wa = float(well_depth_from_radius(R_AFEL, relativistic=is_rel))

  side_apsis_peri_marker.set_offsets(np.array([[xp, wp]]))
  side_apsis_afel_marker.set_offsets(np.array([[xa, wa]]))

  side_apsis_peri_label.xy = (xp, wp)
  side_apsis_peri_label.set_position((0, -18 if is_rel else -16))
  side_apsis_peri_label.set_text("Perielio")

  side_apsis_afel_label.xy = (xa, wa)
  side_apsis_afel_label.set_position((0, 18 if is_rel else 16))
  side_apsis_afel_label.set_text("Afelio")


def _set_side_geometry(x_arr, y_arr, peri_xy, omega=0.0):
  is_rel = active_mode in ("Relativistico puro", "Realtà (Perturbativo + Relativistico)")
  z_arr = side_z_coords(x_arr, y_arr, relativistic=is_rel)
  side_line_merc.set_data(x_arr, z_arr)
  side_merc_marker.set_offsets(np.array([[x_arr[-1], z_arr[-1]]]))
  if len(peri_xy) > 0:
    z_peri = side_z_coords(peri_xy[:, 0], peri_xy[:, 1], relativistic=is_rel)
    side_peri_scatter.set_offsets(np.column_stack((peri_xy[:, 0], z_peri)))
  else:
    side_peri_scatter.set_offsets(np.empty((0, 2)))
  _update_side_apsis_annotations(omega, is_rel)


def render_theta(theta_end):
  global _current_omega
  _, dphi, _, _ = scenario_params(active_mode)
  is_kepler = active_mode == "Newtoniano puro"
  theta_start = max(0.0, theta_end - 2.0 * math.pi * TRAIL_MAX_ORBITS)
  span = max(theta_end - theta_start, 1e-6)
  n_pts = max(80, min(900, int(span * 14) + 60))
  theta = np.linspace(theta_start, theta_end, n_pts)
  r = A_MERC * (1.0 - E_MERC * E_MERC) / (1.0 + E_MERC * np.cos(theta))
  omega = (
      np.zeros_like(theta) if is_kepler else (dphi / (2.0 * math.pi)) * theta
  )
  phi = theta + omega
  x = r * np.cos(phi)
  y = r * np.sin(phi)
  line_merc.set_data(x, y)
  merc_marker.set_offsets(np.array([[x[-1], y[-1]]]))

  if is_kepler:
    _current_omega = 0.0
    peri_xy = np.empty((0, 2))
    peri_scatter.set_offsets(peri_xy)
    rot_axes_lc.set_segments(rotated_axes_segments(A_MERC, E_MERC, 0.0))
  else:
    _current_omega = float(omega[-1])
    k_end = int(theta_end // (2.0 * math.pi))
    k_start = max(0, k_end - TRAIL_MAX_ORBITS)
    omega_p = dphi * np.arange(k_start, k_end + 1)
    r_p = A_MERC * (1.0 - E_MERC)
    peri_xy = np.column_stack((r_p * np.cos(omega_p), r_p * np.sin(omega_p)))
    peri_scatter.set_offsets(peri_xy)
    rot_axes_lc.set_segments(
        rotated_axes_segments(A_MERC, E_MERC, _current_omega)
    )
    if active_mode in ("Newtoniano perturbato", "Realtà (Perturbativo + Relativistico)"):
      is_rel = active_mode == "Realtà (Perturbativo + Relativistico)"
      pert_rings_lc.set_segments(
          build_perturbation_ring_segments(_current_omega)
      )
      side_pert_rings_lc.set_segments(
          build_side_perturbation_ring_segments(
              _current_omega, relativistic=is_rel
          )
      )

  _set_side_geometry(x, y, peri_xy, omega=_current_omega)
  blit_dynamic()


def update(_=None):
  global _last_reported_orbit, _current_omega
  if _resetting:
    return
  mode = active_mode
  n_orbits = _last_reported_orbit
  _, dphi, _, _ = scenario_params(mode)
  omega_curr = 0.0 if mode == "Newtoniano puro" else n_orbits * dphi
  _current_omega = omega_curr
  if mode == "Newtoniano puro":
    traj = kepler_orbit(A_MERC, E_MERC, n_orbits=n_orbits)
    peri = np.empty((0, 2))
    peri_scatter.set_offsets(peri)
    rot_axes_lc.set_segments(rotated_axes_segments(A_MERC, E_MERC, 0.0))
  else:
    n_vis = min(n_orbits, TRAIL_MAX_ORBITS)
    traj, peri = secular_precessing_orbit(A_MERC, E_MERC, dphi, n_orbits=n_vis)
    if n_orbits > TRAIL_MAX_ORBITS:
      theta_end = 2.0 * math.pi * n_orbits
      theta_start = 2.0 * math.pi * (n_orbits - TRAIL_MAX_ORBITS)
      theta = np.linspace(theta_start, theta_end, 900)
      r = A_MERC * (1.0 - E_MERC * E_MERC) / (1.0 + E_MERC * np.cos(theta))
      omega = (dphi / (2.0 * math.pi)) * theta
      phi = theta + omega
      traj = np.column_stack((r * np.cos(phi), r * np.sin(phi)))
      omega_p = dphi * np.arange(n_orbits - TRAIL_MAX_ORBITS, n_orbits + 1)
      r_p = A_MERC * (1.0 - E_MERC)
      peri = np.column_stack((r_p * np.cos(omega_p), r_p * np.sin(omega_p)))
    peri_scatter.set_offsets(peri)
    rot_axes_lc.set_segments(
        rotated_axes_segments(A_MERC, E_MERC, omega_curr)
    )
  line_merc.set_data(traj[:, 0], traj[:, 1])
  merc_marker.set_offsets(traj[-1:])
  _set_side_geometry(traj[:, 0], traj[:, 1], peri, omega=omega_curr)
  refresh_static_layer(omega=omega_curr)
  blit_dynamic()


def anim_step():
  global _anim_orbits, _last_tick, _last_reported_orbit
  if not _anim_running:
    return
  now = time.perf_counter()
  dt = min(0.05, max(0.0, now - _last_tick))
  _last_tick = now
  _anim_orbits += dt / ORBIT_PERIOD_SEC
  _last_reported_orbit = int(_anim_orbits)
  theta_end = true_anomaly_from_mean(2.0 * math.pi * _anim_orbits, E_MERC)
  render_theta(theta_end)


timer = fig.canvas.new_timer(interval=ANIM_INTERVAL_MS)
timer.add_callback(anim_step)


def on_draw(event):
  if _in_refresh or event.canvas is not fig.canvas:
    return
  refresh_static_layer(omega=_current_omega)
  blit_dynamic()


fig.canvas.mpl_connect("draw_event", on_draw)


def toggle_anim(_event):
  global _anim_running, _exag_locked, _anim_orbits, _last_tick
  _anim_running = not _anim_running
  if _anim_running:
    _exag_locked = True
  set_controls_locked(_anim_running)
  if _anim_running:
    _anim_orbits = float(_last_reported_orbit)
    _last_tick = time.perf_counter()
    refresh_static_layer(omega=_current_omega)
    blit_dynamic()
    timer.start()
  else:
    timer.stop()
    refresh_static_layer(omega=_current_omega)
    blit_dynamic()
    show_stop_summary_popup(active_mode, _anim_orbits)


def select_mode(new_mode):
  global active_mode
  if _anim_running or _exag_locked:
    return
  active_mode = new_mode
  set_controls_locked(_anim_running)
  update()


def select_exag(new_label):
  global active_exag_label
  if (
      _anim_running
      or _exag_locked
      or _resetting
      or active_mode == "Newtoniano puro"
  ):
    return
  active_exag_label = new_label
  update()


def reset(_event):
  global _resetting, _exag_locked
  global _anim_orbits, _last_reported_orbit, _current_omega
  if _anim_running:
    return
  _resetting = True
  _exag_locked = False
  _anim_orbits = 0.0
  _last_reported_orbit = DEFAULT_ORBITS
  _current_omega = 0.0
  timer.stop()
  set_controls_locked(False)
  _resetting = False
  update()


def maximize_window():
  mgr = plt.get_current_fig_manager()
  try:
    mgr.window.state("zoomed")
  except Exception:
    try:
      mgr.window.showMaximized()
    except Exception:
      try:
        mgr.full_screen_toggle()
      except Exception:
        pass


for label, btn in mode_buttons.items():
  btn.on_clicked(lambda _event, m=label: select_mode(m))

radio_exag.on_clicked(select_exag)
btn_reset.on_clicked(reset)
btn_anim.on_clicked(toggle_anim)

set_controls_locked(False)
maximize_window()
update()
plt.show()
