"""Schematic of the graphene superlattice geometry (convention of Kryuchkov & Kukhar', Physica B 408 (2013) 188):
graphene sheet in the xz plane, strips parallel to x, superlattice axis z, sheet normal y.
Writes fig0_gsl_geometry.pdf (vector) and a PNG preview."""
import sys
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch

mpl.rcParams.update({
    "font.family": "serif", "font.size": 9, "mathtext.fontset": "cm",
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300,
})

out = sys.argv[1] if len(sys.argv) > 1 else "."
S, TH = 0.60, np.deg2rad(36.0)          # oblique projection of the x direction

def P(z, y, x):
    return (z + S * x * np.cos(TH), y + S * x * np.sin(TH))

nper, wI, wII = 3, 1.0, 1.0             # three periods; strip widths (arbitrary units)
d = wI + wII
Lz, Lx, H = nper * d, 4.4, 0.70
C_SIO2, C_SIC = "#e3e3e3", "#9fb9d6"
C_SIO2_T, C_SIC_T = "#efefef", "#bfd0e6"
EDGE = "#4d4d4d"

fig, ax = plt.subplots(figsize=(5.0, 2.9))
ax.set_aspect("equal"); ax.axis("off")

# substrate: front face (cross-section) and top face (strips running along x)
z = 0.0
for i in range(2 * nper):
    w = wI if i % 2 == 0 else wII
    cf, ct = (C_SIO2, C_SIO2_T) if i % 2 == 0 else (C_SIC, C_SIC_T)
    ax.add_patch(Polygon([P(z, 0, 0), P(z + w, 0, 0), P(z + w, H, 0), P(z, H, 0)],
                         closed=True, fc=cf, ec=EDGE, lw=0.6, zorder=2))
    ax.add_patch(Polygon([P(z, H, 0), P(z + w, H, 0), P(z + w, H, Lx), P(z, H, Lx)],
                         closed=True, fc=ct, ec=EDGE, lw=0.5, zorder=2))
    zc = P(z + 0.5 * w, 0.5 * H, 0)
    ax.text(zc[0], zc[1], "SiO$_2$" if i % 2 == 0 else "SiC", ha="center", va="center", fontsize=7.5, zorder=5)
    z += w
# right side face
ax.add_patch(Polygon([P(Lz, 0, 0), P(Lz, 0, Lx), P(Lz, H, Lx), P(Lz, H, 0)],
                     closed=True, fc="#8aa6c6", ec=EDGE, lw=0.6, zorder=2))

# graphene sheet: honeycomb lattice in the (z, x) plane, drawn on top of the substrate (schematic)
a = 0.26                                 # hexagon side (not to scale)
segs = []
dz, dx = np.sqrt(3) * a, 1.5 * a
nz, nx = int(Lz / dz) + 2, int(Lx / dx) + 2
for j in range(-1, nx):
    for i in range(-1, nz):
        cz = i * dz + (0.5 * dz if j % 2 else 0.0)
        cx = j * dx
        ang = np.deg2rad(np.arange(6) * 60 + 30)
        vz, vx = cz + a * np.cos(ang), cx + a * np.sin(ang)
        for k in range(3):               # three edges per hexagon cover the lattice
            segs.append(((vz[k], vx[k]), (vz[k + 1], vx[k + 1])))
yg = H + 0.012
for (z1, x1), (z2, x2) in segs:
    # clip to the sheet
    if min(z1, z2) < -1e-9 or max(z1, z2) > Lz + 1e-9 or min(x1, x2) < -1e-9 or max(x1, x2) > Lx + 1e-9:
        continue
    p1, p2 = P(z1, yg, x1), P(z2, yg, x2)
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#3a3a3a", lw=0.35, zorder=3, solid_capstyle="round")
ax.add_patch(Polygon([P(0, yg, 0), P(Lz, yg, 0), P(Lz, yg, Lx), P(0, yg, Lx)],
                     closed=True, fc="none", ec="#1a1a1a", lw=0.9, zorder=4))
g = P(0.02 * Lz, yg, Lx)
ax.annotate("graphene", xy=P(0.55, yg, 0.80 * Lx), xytext=(g[0] - 1.45, g[1] + 0.28), fontsize=8,
            arrowprops=dict(arrowstyle="-", lw=0.5, color="#1a1a1a", shrinkA=1, shrinkB=1), zorder=6)

def arrow(p, q, style="-|>", lw=0.9, color="k", z=7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, zorder=z))

# period d under the front face
y0 = -0.20
arrow(P(wI, y0, 0), P(wI + d, y0, 0), style="<|-|>", lw=0.7)
for zz in (wI, wI + d):
    ax.plot([zz, zz], [y0 - 0.07, -0.02], color="k", lw=0.5, zorder=6)
ax.text(wI + 0.5 * d, y0 - 0.06, "$d$", ha="center", va="top", fontsize=9)

# high-frequency field: uniform, along z (double-headed arrow above the sheet)
ye = H + 1.30
p1, p2 = P(1.9, ye, 0.5 * Lx), P(4.1, ye, 0.5 * Lx)
arrow(p1, p2, style="<|-|>", lw=1.0, color="#c0392b")
ax.text(0.5 * (p1[0] + p2[0]), p1[1] + 0.10, r"$\mathbf{E}_{\rm HF}(t)$", ha="center", va="bottom",
        fontsize=9, color="#c0392b")

# wave: propagation along x, electric field along z
zw = Lz + 1.25
pw1, pw2 = P(zw, 0.0, 0.02 * Lx), P(zw, 0.0, 0.98 * Lx)
arrow(pw1, pw2, lw=1.0, color="#1f4e79")
mid = P(zw, 0.0, 0.50 * Lx)
arrow((mid[0] - 0.48, mid[1]), (mid[0] + 0.48, mid[1]), style="<|-|>", lw=0.8, color="#1f4e79")
ax.text(pw2[0] + 0.08, pw2[1] + 0.02, "wave", ha="left", va="bottom", fontsize=8, color="#1f4e79")
ax.text(mid[0] + 0.56, mid[1], r"$\mathbf{E}$", ha="left", va="center", fontsize=9, color="#1f4e79")

# coordinate axes
o = (-1.55, -0.05)
L = 0.85
arrow(o, (o[0] + L, o[1]), lw=0.8); ax.text(o[0] + L + 0.07, o[1], "$z$", va="center", ha="left")
arrow(o, (o[0], o[1] + L), lw=0.8); ax.text(o[0], o[1] + L + 0.05, "$y$", va="bottom", ha="center")
q = (o[0] + L * 1.25 * S * np.cos(TH) / S * 0.8, o[1] + L * 1.25 * S * np.sin(TH) / S * 0.8)
arrow(o, q, lw=0.8); ax.text(q[0] + 0.05, q[1] + 0.03, "$x$", va="bottom", ha="left")

ax.set_xlim(-2.0, Lz + S * Lx * np.cos(TH) + 2.6)
ax.set_ylim(-0.62, H + S * Lx * np.sin(TH) + 0.95)
fig.savefig(f"{out}/fig0_gsl_geometry.pdf")
fig.savefig(f"{out}/fig0_gsl_geometry.png", dpi=220)
print("written", out)
