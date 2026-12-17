"""Auto-generated diagram panels for the ROSA methods section of the paper."""
import math
"""
paper_rosi_panels.py
=====================
Generate the scientific (methods) figures that illustrate the ROSA-based
posture-assessment rules described in the paper.

The script redraws clean stick-figure humans (synthetic skeletons) on a flat
background and overlays:
  * the joint points used by each ROSA section,
  * the geometric lines/arcs that define each measured angle,
  * the numeric angle values,
  * the ROSA score labels (neutral = 1, non-neutral = 2 or 3) as colored badges,
Matching in spirit the `src/rule_provider.py` ROSA mappings:
    chair   = hip-knee-ankle flexion (knee)}
    back    = shoulder-hip-knee recline angle
    monitor = ear-shoulder vertical angle (neck flexion/extension)
    arm     = shoulder-elbow-hip abduction angle
Output is written as publication-ready PNG/PDF figures.

Usage:
    python paper_rosi_panels.py
    python paper_rosi_panels.py --out ./PaperImages --dpi 300 --fmt png
"""

import os
import math
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, Rectangle, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MplPolygon

# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------


def ang(a, b, c):
    """Angle in degrees at vertex b formed by points a-b-c."""
    v1 = np.array(a) - np.array(b)
    v2 = np.array(c) - np.array(b)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cosv = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return math.degrees(math.acos(cosv))


def polar(center, angle_deg, dist):
    """Point at given (angle_deg, dist) from center, matplotlib coords."""
    a = math.radians(angle_deg)
    return (round(center[0] + dist * math.cos(a), 3),
            round(center[1] + dist * math.sin(a), 3))


def mid(p, q):
    return ((p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0)


def vec(p, q):
    v = np.array(q) - np.array(p)
    return v / (np.linalg.norm(v) + 1e-9)

# ---------------------------------------------------------------------------
# Drawing toolkit (all figures share the same visual language)
# ---------------------------------------------------------------------------

# Matplotlib color palette (matches the red/green/grey ergonomic language)
C_NEUTRAL = "#2e8b57"   # green   - ROSA score 1 (neutral)
C_WARN    = "#e8a33d"   # amber   - borderline
C_RISK    = "#c0392b"   # red     - ROSA score 2/3 (non-neutral)
C_BLUE    = "#2471a3"   # construction / reference
C_SKEL    = "#1f1f1f"   # skeleton lines
C_JOINT   = "#111111"   # joint markers
C_BG      = "#fbfbfb"   # panel background


def setup_ax(ax, xlim, ylim, title, bg=C_BG):
    """Configure a publication-style axis: no ticks, clean frame."""
    ax.set_facecolor(bg)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10, color="#222222")
    return ax


def seg(ax, p, q, color=C_SKEL, lw=3.4, zorder=3, ls="-", alpha=1.0):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw,
            ls=ls, alpha=alpha, zorder=zorder, solid_capstyle="round")


def joint(ax, p, color=C_JOINT, r=18, zorder=6, ec="white", lw=2.2):
    ax.scatter([p[0]], [p[1]], s=r ** 2, c=color, edgecolors=ec,
               linewidths=lw, zorder=zorder, clip_on=False)


def label(ax, p, text, color="#2c3e50", fs=13, dx=0, dy=0, ha="left", zorder=7, **kw):
    ax.text(p[0] + dx, p[1] + dy, text, fontsize=fs, color=color,
            ha=ha, va="center", zorder=zorder, fontweight="bold", **kw)


def arc(ax, center, r, t1, t2, color=C_BLUE, lw=3.2, zorder=5, angle=None):
    """Sector arc between two angles at a center (matplotlib degrees; CCW)."""
    ax.add_patch(Arc((center[0], center[1]), width=2 * r, height=2 * r,
                     angle=angle or 0.0, theta1=t1, theta2=t2,
                     edgecolor=color, lw=lw, linestyle="-", zorder=zorder))


def dash(ax, p, q, color="#8aa0b4", lw=2.0, zorder=2):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, ls=(0, (6, 5)),
            alpha=0.95, zorder=zorder)


def badge(ax, p, text, color=C_RISK, fs=14, dx=0, dy=0, ha="center", zorder=9):
    """Round colored label (white text) pinned at data position `p`."""
    ax.scatter([p[0] + dx], [p[1] + dy], s=19 ** 2, c=color,
               edgecolors="white", linewidths=1.6, zorder=zorder + 1, marker="o")
    ax.text(p[0] + dx, p[1] + dy, text, fontsize=fs, color="white",
            ha="center", va="center", zorder=zorder + 2, fontweight="bold")
# ---------------------------------------------------------------------------
# Synthetic (schematic) skeleton definitions
# ---------------------------------------------------------------------------


def draw_side_human(ax, joints, color=C_SKEL, lw=3.4, zorder=3, dash_pairs=()):
    """Draw a stick-figure human from a dict of named joints (side view).

    Expected keys: ear nose shoulder_ax hip knee ankle front_hand hand elbow
    """
    bones = [
        ("ear",      "shoulder_ax"),   # neck
        ("shoulder_ax", "hip"),       # trunk
        ("hip",      "knee"),         # thigh
        ("knee",     "ankle"),        # shank
        ("shoulder_ax", "elbow"),    # upper arm
        ("elbow",    "hand"),         # forearm
        ("hip",      "hand"),         # reference for arm-abduction/arm height
        ("knee",     "ankle"),
    ]
    for a, b in bones:
        if a in joints and b in joints:
            seg(ax, joints[a], joints[b], color=color, lw=lw, zorder=zorder)
    for a, b in dash_pairs:
        if a in joints and b in joints:
            dash(ax, joints[a], joints[b])
    # face hint
    if "ear" in joints and "nose" in joints:
        seg(ax, joints["ear"], joints["nose"], color=color, lw=lw * 0.55, zorder=zorder)
    for k in ["ear", "shoulder_ax", "hip", "knee", "ankle", "elbow", "hand", "nose"]:
        if k in joints:
            joint(ax, joints[k], r=(16 if k != "hand" else 12))


def draw_front_human(ax, joints, color=C_SKEL, lw=3.4, zorder=3):
    """Draw a front-view stick figure; joints have left/right pairs."""
    pairs = [
        ("lsho", "rsho"), ("lsho", "lhip"), ("rsho", "rhip"),
        ("lhip", "rhip"), ("lsho", "lelbow"), ("lelbow", "lhand"),
        ("rsho", "relbow"), ("relbow", "rhand"),
        ("lhip", "lknee"), ("lknee", "lankle"),
        ("rhip", "rknee"), ("rknee", "rankle"),
        ("lsho", "lhip"),
    ]
    for a, b in pairs:
        if a in joints and b in joints:
            seg(ax, joints[a], joints[b], color=color, lw=lw, zorder=zorder)
    for k in ["lsho", "rsho", "lhip", "rhip", "lelbow", "relbow",
              "lhand", "rhand", "lknee", "rknee", "lankle", "rankle"]:
        if k in joints:
            joint(ax, joints[k], r=(14 if k.endswith("hand") else 16))

# ---------------------------------------------------------------------------
# Figure definitions (one function per figure group -> returns a Figure)
# ---------------------------------------------------------------------------


def figure_methodology_overview():
    """Figure 1: pipeline — synchronized side+front streams -> joint angles ->
    per-frame soft scores -> ROSA risk levels, with temporal integration."""
    fig, ax = plt.subplots(figsize=(11.5, 1.75))
    ax.set_xlim(0, 100); ax.set_ylim(0, 10)
    ax.axis("off"); ax.set_facecolor("white")
    boxes = [
        (1,  14, "Side camera\nsynchronized stream"),
        (14, 27, "Front camera\nsynchronized stream"),
        (27, 43, "Joint angles\n(knee, back, neck, arm)"),
        (43, 60, "ROSA thresholds\nper rule"),
        (60, 77, "Soft label 1/2/3\nper frame"),
        (77, 99, "Risk level\n(temporal integration)"),
    ]
    colors = ["#dbe9f6", "#dbe9f6", "#d8ecd9", "#d8ecd9", "#f6e6c9", "#f6b8b0"]
    for (x0, x1, t), c in zip(boxes, colors):
        ax.add_patch(Rectangle((x0, 1.5), x1 - x0, 7, facecolor=c, edgecolor="#888", lw=1.4, zorder=2))
        ax.text((x0 + x1) / 2, 5, t, ha="center", va="center", fontsize=10.5, zorder=3)
    for i in range(len(boxes) - 1):
        ax.annotate("", xy=(boxes[i + 1][0] - 0.06, 5), xytext=(boxes[i][1] + 0.06, 5),
                    arrowprops=dict(arrowstyle="->", color="#444", lw=1.8))
    fig.tight_layout()
    return fig

# ---------------------------------------------------------------------------
# Section A -- Chair
# ---------------------------------------------------------------------------


# --- (replacement body begins) ---


def _chair_knee_human(tilt):
    """Side-view seated human; shank angle `tilt` (deg) alters knee flexion."""
    hip = (38, 66)
    knee = (74, 60)
    ankle = polar(knee, -99.5 + tilt, 38)
    J = {
        "hip": hip, "knee": knee,
        "ankle": ankle,
        "shoulder_ax": (hip[0] - 2, hip[1] + 42),
        "ear": (hip[0] - 5, hip[1] + 70),
        "nose": (hip[0] + 3, hip[1] + 68),
        "elbow": (hip[0] + 26, hip[1] + 36),
        "hand": (hip[0] + 44, hip[1] + 20),
    }
    return J


def figure_chair_knee():
    """Knee (chair-height) panel: neutral 90 deg vs. low/high seat hazards."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
    # Neutral
    ax = axes[0]
    setup_ax(ax, (0, 100), (0, 100), "Neutral knee -- 90\u00b0 (Score 1)")
    J = _chair_knee_human(0)
    draw_side_human(ax, J)
    a, b, c = J["ankle"], J["knee"], J["hip"]
    joint(ax, b, color=C_NEUTRAL, r=20)
    # small arc between shank ray (-99.5\u00b0) and thigh ray (170.5\u00b0)
    arc(ax, b, 18, 170.5, 260.5, color=C_NEUTRAL, lw=3.4)
    badge(ax, mid(b, c) if False else (b[0] + 26, b[1] - 30), "90\u00b0", C_NEUTRAL, fs=14)
    ax.text(4, 8, "chair height aligned with\nknee \u2248 90\u00b0 flexion", fontsize=11, color="#555")
    # Risk: seat too low
    ax = axes[1]
    setup_ax(ax, (0, 100), (0, 100), "Low seat -- 134\u00b0 flexion (Score 2)")
    J = _chair_knee_human(44.5)  # 44.5 deg more taros = 134.5 deg knee
    draw_side_human(ax, J)
    a, b, c = J["ankle"], J["knee"], J["hip"]
    joint(ax, b, color=C_RISK, r=20)
    val = round(ang(a, b, c), 0)
    arc(ax, b, 18, 170.5, 305.0, color=C_RISK, lw=3.4)
    badge(ax, (b[0] + 30, b[1] - 30), f"{val:.0f}\u00b0", C_RISK, fs=14)
    ax.text(4, 8, "seat pan too low\nknee over-flexed / extension", fontsize=11, color="#a33")
    fig.tight_layout()
    return fig


def figure_chair_back():
    """Back-support (recline) panel: 95-110 deg adequate; outside -> risk."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
    # Neutral recline 105
    ax = axes[0]
    setup_ax(ax, (0, 100), (0, 100), "Adequate recline -- 105\u00b0 (Score 1)")
    hip = (52, 58); knee = (88, 58); ankle = (92, 24)
    J = {"hip": hip, "knee": knee, "ankle": ankle,
         "shoulder_ax": (40, 102), "ear": (36, 126), "nose": (44, 124),
         "elbow": (72, 104), "hand": (86, 92)}
    draw_side_human(ax, J)
    b = J["hip"]
    joint(ax, b, color=C_NEUTRAL, r=20)
    t1 = 0.0                       # ray toward knee (along +x)
    t2 = 105.3                     # ray toward shoulder
    arc(ax, b, 20, t1, t2, color=C_NEUTRAL, lw=3.4)
    badge(ax, polar(b, (t1 + t2) / 2, 30), "105\u00b0", C_NEUTRAL, fs=14)
    ax.text(4, 8, "95\u00b0 \u2264 recline \u2264 110\u00b0\nlumbar support adequate", fontsize=11, color="#555")
    # Risk: excessive recline 140
    ax = axes[1]
    setup_ax(ax, (0, 100), (0, 100), "Excessive recline -- 140\u00b0 (Score 2)")
    hip = (52, 58); knee = (88, 58); ankle = (92, 30)
    J = {"hip": hip, "knee": knee, "ankle": ankle,
         "shoulder_ax": (17, 88), "ear": (12, 112), "nose": (20, 110),
         "elbow": (56, 102), "hand": (72, 94)}
    draw_side_human(ax, J)
    b = J["hip"]
    joint(ax, b, color=C_RISK, r=20)
    t1 = 0.0
    t2 = 139.4
    val = round(ang(J["shoulder_ax"], b, J["knee"]), 0)
    arc(ax, b, 20, t1, t2, color=C_RISK, lw=3.4)
    badge(ax, polar(b, (t1 + t2) / 2, 30), f"{val:.0f}\u00b0", C_RISK, fs=14)
    ax.text(4, 8, "recline > 110\u00b0\nloss of lumbar support", fontsize=11, color="#a33")
    fig.tight_layout()
    return fig

def figure_monitor_neck():
    """Neck flexion (side view): neutral vs. forward-flexion risk."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
    # Neutral
    ax = axes[0]
    setup_ax(ax, (0, 100), (0, 100), "Neutral neck -- \u2248 0\u00b0 (Score 1)")
    shoulder = (40, 60); ear = (40, 92); nose = (48, 90)
    J = {"shoulder_ax": shoulder, "ear": ear, "nose": nose,
         "hip": (42, 34), "knee": (80, 30), "ankle": (82, 2),
         "elbow": (70, 60), "hand": (90, 50)}
    draw_side_human(ax, J)
    vert_ref = (shoulder[0], shoulder[1] + 40)
    dash(ax, shoulder, vert_ref, color="#5b7d9a")
    joint(ax, shoulder, color=C_NEUTRAL, r=20)
    # ray-to-ear = 90, ray-to-vert = 90 (coincident) => 0 deg
    badge(ax, (shoulder[0] + 26, shoulder[1] + 30), "0\u00b0", C_NEUTRAL, fs=14)
    ax.text(4, 8, "ear-shoulder aligned with\nvertical reference", fontsize=11, color="#555")
    # Risk: forward flexion (47 deg)
    ax = axes[1]
    setup_ax(ax, (0, 100), (0, 100), "Forward flexion -- 47\u00b0 (Score 2)")
    shoulder = (40, 60); ear = (63, 80); nose = (71, 78)
    J = {"shoulder_ax": shoulder, "ear": ear, "nose": nose,
         "hip": (46, 34), "knee": (84, 30), "ankle": (86, 2),
         "elbow": (76, 60), "hand": (96, 50)}
    draw_side_human(ax, J)
    vert_ref = (shoulder[0], shoulder[1] + 40)
    dash(ax, shoulder, vert_ref, color="#5b7d9a")
    joint(ax, shoulder, color=C_RISK, r=20)
    t_ear = math.degrees(math.atan2(ear[1] - shoulder[1], ear[0] - shoulder[0]))
    arc(ax, shoulder, 24, t_ear, 90.0, color=C_RISK, lw=3.4)
    val = round(ang(vert_ref, shoulder, ear), 0)
    badge(ax, (shoulder[0] + 34, shoulder[1] + 34), f"{val:.0f}\u00b0", C_RISK, fs=14)
    ax.text(4, 8, "forward head > 30\u00b0\nmonitor too low / too far", fontsize=11, color="#a33")
    fig.tight_layout()
    return fig


def figure_monitor_lateral():
    """Front-view neck lateral twist: inter-ocular line vs shoulder line."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
    # Neutral
    ax = axes[0]
    setup_ax(ax, (0, 100), (0, 100), "Aligned -- \u2248 0\u00b0 (Score 1)")
    eyes = [(36, 88), (48, 88)]
    sh = [(34, 66), (50, 66)]
    for pt, col in zip(eyes, [C_BLUE, C_BLUE]):
        joint(ax, pt, color=col, r=14)
    for pt in sh:
        joint(ax, pt, color=C_NEUTRAL, r=16)
    seg(ax, eyes[0], eyes[1], color=C_BLUE, lw=2.6)
    seg(ax, sh[0], sh[1], color=C_NEUTRAL, lw=3.2)
    for e, s in zip(eyes, sh):
        seg(ax, e, s, color=C_SKEL, lw=2.0)
    badge(ax, (42, 46), "~0\u00b0", C_NEUTRAL, fs=14)
    ax.text(4, 8, "gaze and shoulder line\nparallel (no twist)", fontsize=11, color="#555")
    # Risk: twisted head
    ax = axes[1]
    setup_ax(ax, (0, 100), (0, 100), "Lateral twist -- 35\u00b0 (Score 2)")
    eyes = [(50, 92), (58, 78)]
    sh = [(36, 66), (50, 66)]
    for pt in eyes:
        joint(ax, pt, color=C_BLUE, r=14)
    for pt in sh:
        joint(ax, pt, color=C_RISK, r=16)
    seg(ax, eyes[0], eyes[1], color=C_BLUE, lw=2.6)
    seg(ax, sh[0], sh[1], color=C_NEUTRAL, lw=3.2)
    dash(ax, sh[0], (sh[0][0], sh[0][1] + 40), color="#5b7d9a")
    for e, s in zip(eyes, sh):
        seg(ax, e, s, color=C_SKEL, lw=2.0)
    v1 = vec(sh[0], sh[1]); v2 = vec(eyes[0], eyes[1])
    ang_g = math.degrees(math.acos(np.clip(np.dot(v1, v2), -1, 1)))
    badge(ax, (54, 56), f"{ang_g:.0f}\u00b0", C_RISK, fs=14)
    ax.text(4, 8, "neck rotation / viewing\noff-axis > 30\u00b0", fontsize=11, color="#a33")
    fig.tight_layout()
    return fig

def figure_telephone():
    """Telephone cradling (front view): lateral neck bend + trunk tilt."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
    # Neutral
    ax = axes[0]
    setup_ax(ax, (0, 100), (0, 100), "Symmetrical -- neutral (Score 1)")
    J = {"lsho": (38, 84), "rsho": (58, 84),
         "lhip": (40, 46), "rhip": (56, 46),
         "lelbow": (34, 66), "relbow": (62, 66),
         "lhand": (28, 50), "rhand": (68, 50),
         "lknee": (42, 20), "rknee": (54, 20),
         "lankle": (44, 2), "rankle": (52, 2)}
    draw_front_human(ax, J)
    dash(ax, (48, 96), (48, 2), color="#5b7d9a")
    badge(ax, (48, 92), "~0\u00b0", C_NEUTRAL, fs=13)
    ax.text(6, 5, "shoulder line horizontal\nno lateral tilt", fontsize=11, color="#555")
    # Risk: phone cradling
    ax = axes[1]
    setup_ax(ax, (0, 100), (0, 100), "Cradling phone -- 25\u00b0 (Score 2)")
    J = {"lsho": (38, 84), "rsho": (60, 74),
         "lhip": (42, 46), "rhip": (56, 44),
         "lelbow": (34, 66), "relbow": (66, 62),
         "lhand": (72, 56), "rhand": (74, 46),
         "lknee": (42, 20), "rknee": (54, 20),
         "lankle": (44, 2), "rankle": (52, 2)}
    draw_front_human(ax, J)
    ear_pt = (56, 92)
    joint(ax, ear_pt, color=C_RISK, r=12)
    dash(ax, (48, 98), (48, 2), color="#5b7d9a")
    sh_mid = mid((38, 84), (60, 74))
    seg(ax, sh_mid, ear_pt, color=C_RISK, lw=2.2, ls=(0, (4, 3)))
    badge(ax, (68, 88), "25\u00b0", C_RISK, fs=13)
    ax.text(6, 5, "ear-to-shoulder / lateral neck\nbending from cradling phone", fontsize=11, color="#a33")
    dash(ax, (42, 88), (42, 2), color=C_WARN, lw=2.0)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Section C -- Mouse and Keyboard
# ---------------------------------------------------------------------------


def figure_arm_abduction():
    """Arm abduction (front view): <30 deg neutral vs >=30 deg risk."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
    # Neutral: upper arm vertical (abduction 0 deg)
    ax = axes[0]
    setup_ax(ax, (0, 100), (0, 100), "Upper arms relaxed -- 0\u00b0 (Score 1)")
    J = {"lsho": (36, 84), "rsho": (58, 84),
         "lhip": (40, 46), "rhip": (56, 46),
         "lelbow": (36, 58), "relbow": (58, 58),
         "lhand": (34, 42), "rhand": (64, 42),
         "lknee": (42, 20), "rknee": (54, 20),
         "lankle": (44, 2), "rankle": (52, 2)}
    draw_front_human(ax, J)
    dash(ax, (36, 96), (36, 20), color="#5b7d9a")
    # angle between vertical ref and upper-arm (shoulder->elbow)
    a = J["lsho"]; b = J["lelbow"]
    joint(ax, b, color=C_NEUTRAL, r=18)
    val = 0.0   # vertical upper arm
    badge(ax, (b[0] - 18, b[1] + 10), f"{val:.0f}\u00b0", C_NEUTRAL, fs=13)
    ax.text(6, 5, "upper arms close to trunk\nshoulders relaxed", fontsize=11, color="#555")
    # Risk: abduction ~40 deg (elbow out, hip ref)
    ax = axes[1]
    setup_ax(ax, (0, 100), (0, 100), "Arm abduction -- 40\u00b0 (Score 2)")
    J = {"lsho": (36, 84), "rsho": (58, 84),
         "lhip": (40, 46), "rhip": (56, 46),
         "lelbow": (38, 54), "relbow": (76, 62),
         "lhand": (34, 40), "rhand": (84, 50),
         "lknee": (42, 20), "rknee": (54, 20),
         "lankle": (44, 2), "rankle": (52, 2)}
    draw_front_human(ax, J)
    dash(ax, (58, 96), (58, 24), color="#5b7d9a")
    a = J["rsho"]; b = J["relbow"]
    joint(ax, b, color=C_RISK, r=18)
    # abduction = angle between vertical (up) and upper-arm vector
    v_up = np.array([0.0, 1.0])
    v_arm = vec(b, a)  # shoulder->elbow = a->b reversed? we want elbow from shoulder
    v_arm = np.array(b) - np.array(a)
    v_arm = v_arm / (np.linalg.norm(v_arm) + 1e-9)
    val = math.degrees(math.acos(np.clip(np.dot(v_up, v_arm), -1, 1)))
    seg(ax, a, b, color=C_RISK, lw=3.2)
    arc(ax, a, 16, 90 - val, 90.0, color=C_RISK, lw=3.0)
    badge(ax, (b[0] + 8, b[1] + 14), f"{val:.0f}\u00b0", C_RISK, fs=13)
    ax.text(6, 5, "elbow moves away from trunk\nshoulder abduction risk", fontsize=11, color="#a33")
    fig.tight_layout()
    return fig


def figure_arm_elevation():
    """Arm elevation (side view): horizontal forearms (neutral) vs. raised elbow."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
    # Neutral: elbow at shoulder height (forearm horizontal)
    ax = axes[0]
    setup_ax(ax, (0, 100), (0, 100), "Forearms horizontal -- 0\u00b0 (Score 1)")
    J = {"shoulder_ax": (38, 66), "ear": (44, 92), "nose": (52, 90),
         "hip": (44, 42), "knee": (82, 36), "ankle": (84, 6),
         "elbow": (66, 66), "hand": (86, 66)}
    draw_side_human(ax, J)
    dash(ax, (60, 74), (92, 74), color="#5b7d9a")
    badge(ax, (78, 79), "0\u00b0", C_NEUTRAL, fs=13)
    ax.text(6, 6, "elbow at shoulder height\nforearm horizontal", fontsize=11, color="#555")
    # Risk: raised arm
    ax = axes[1]
    setup_ax(ax, (0, 100), (0, 100), "Arm elevation -- 25\u00b0 (Score 2)")
    J = {"shoulder_ax": (38, 70), "ear": (44, 96), "nose": (52, 94),
         "hip": (46, 42), "knee": (84, 36), "ankle": (86, 6),
         "elbow": (66, 84), "hand": (82, 88)}
    draw_side_human(ax, J)
    dash(ax, (60, 92), (92, 92), color="#8aa0b4")
    # elevation angle between upper-arm (shoulder->elbow) and horizontal
    a = J["shoulder_ax"]; b = J["elbow"]
    v_arm = np.array(b) - np.array(a)
    v_hor = np.array([1.0, 0.0])
    el = math.degrees(math.acos(np.clip(np.dot(v_hor, v_arm) / (np.linalg.norm(v_arm) + 1e-9), -1, 1)))
    # above horizontal when elbow is higher (dy negative downward). We want positive up-tilt:
    dy = -(b[1] - a[1])
    val = math.degrees(math.atan2(dy, (b[0] - a[0]))) if (b[0] - a[0]) != 0 else 90.0
    arc(ax, b, 16, -90.0, -(90 - val), color=C_RISK, lw=3.2)
    joint(ax, a, color=C_RISK, r=16)
    seg(ax, a, b, color=C_RISK, lw=3.2)
    badge(ax, mid(a, b), f"{val:.0f}\u00b0", C_RISK, fs=13)
    ax.text(6, 6, "elbows above shoulder line\nshrugging indicator", fontsize=11, color="#a33")
    fig.tight_layout()
    return fig
def figure_annotation_labels():
    """The discrete per-angle scoring scheme (labels 1/2/3)."""
    fig, ax = plt.subplots(figsize=(10.5, 2.2))
    ax.set_xlim(0, 100); ax.set_ylim(0, 10)
    ax.axis("off"); ax.set_facecolor("white")
    items = [
        (1,     30, "Label 1", "Neutral", "within recommended\nergonomic bounds", C_NEUTRAL),
        (36,    65, "Label 2", "Non-neutral", "problematic posture\nexceeding thresholds", C_RISK),
        (70,    99, "Label 3", "Asymmetric / bilateral", "independent left-right\nlimb evaluation", "#e8a33d"),
    ]
    for x0, x1, t, st, d, col in items:
        ax.add_patch(Rectangle((x0, 1), x1 - x0, 8, facecolor=col, edgecolor="#555", lw=1.3, zorder=2))
        ax.text((x0 + x1) / 2, 7.2, t, ha="center", fontsize=12, fontweight="bold", zorder=3, color="white")
        ax.text((x0 + x1) / 2, 4.6, st, ha="center", fontsize=11, color="white", zorder=3)
        ax.text((x0 + x1) / 2, 2.2, d, ha="center", fontsize=10, color="white", zorder=3)
    fig.tight_layout()
    return fig


def figure_temporal_integration():
    """Temporal accumulation of neutral/risk frames across time (violin/strip)."""
    rng = np.random.default_rng(7)
    n = 60
    t = np.arange(n)
    # two scenarios: occasional risk (safe) vs. sustained (hazard)
    risk1 = (t % 9 < 2)
    risk2 = (t >= 22) & (t < 42)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1))
    for ax, risk, title, colr in [
        (axes[0], risk1, "Occasional risk", "#2e8b57"),
        (axes[1], risk2, "Prolonged risk", "#c0392b")]:
        ax.plot(t, np.full(n, 1.0), color="#2e8b57", lw=2.2, label="neutral (1)")
        ax.scatter(t[risk], np.ones(risk.sum()), c="#c0392b", s=42, zorder=5, marker="|", lw=2)
        ax.set_yticks([1, 2, 3]); ax.set_yticklabels(["1\nneutral", "2\nrisk", "3\nbilat."])
        ax.set_xlabel("frame / time"); ax.set_title(title, fontsize=12)
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    return fig

# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


#: name -> figure factory
FIGURES = [
    ("fig1_methodology_overview",  figure_methodology_overview),
    ("fig2_chair_knee",            figure_chair_knee),
    ("fig3_chair_back",            figure_chair_back),
    ("fig4_monitor_neck",          figure_monitor_neck),
    ("fig5_monitor_lateral",       figure_monitor_lateral),
    ("fig6_telephone",             figure_telephone),
    ("fig7_arm_abduction",         figure_arm_abduction),
    ("fig8_arm_elevation",         figure_arm_elevation),
    ("fig9_annotation_labels",     figure_annotation_labels),
    ("fig10_temporal_integration", figure_temporal_integration),
]


def generate_all(out_dir, dpi=300, fmt="png"):
    """Render every figure to `out_dir`. Returns list of written paths."""
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for name, factory in FIGURES:
        fig = factory()
        path = os.path.join(out_dir, f"{name}.{fmt}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white",
                    transparent=False)
        plt.close(fig)
        written.append(path)
        print(f"  wrote {path}")
    return written


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_out = os.path.join(here, "..", "PaperImages")
    parser = argparse.ArgumentParser(
        description="Generate ROSA-methods scientific figures for the paper.")
    parser.add_argument("--out", default=default_out,
                        help="output directory (default: <repo>/PaperImages)")
    parser.add_argument("--dpi", type=int, default=300, help="raster resolution")
    parser.add_argument("--fmt", default="png", choices=["png", "pdf", "svg"],
                        help="output format")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out)
    print(f"Rendering ROSA method figures to: {out_dir}")
    paths = generate_all(out_dir, dpi=args.dpi, fmt=args.fmt)
    print(f"\nDone -- {len(paths)} figures written.")
    for p in paths:
        print("   " + p)


if __name__ == "__main__":
    main()