import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from Solver import FVM

# 1. Physical properties (Water, Variant 11)
rho = 1000.0        # Density [kg/m^3]
cv  = 4180.6        # Specific heat capacity [J/(kg*K)]
lam = 0.6           # Thermal conductivity [W/(m*K)]

# 2. Geometry & Grid
lx = 2.5            # Length [m]
ly = 1.0            # Height [m]
nx = 250            # dx = 0.01 m
ny = 20             # dy = 0.05 m

# 3. 5 nights at the pool
t_total = 5.0 * 86400.0   # 432,000 s
nt = 4320                 

# 4. Boundary conditions
y_centers = np.linspace(0.5 * (ly / ny), ly - 0.5 * (ly / ny), ny)

# West (x = 0)
bcw = 20.0 * (y_centers ** 2)

# East (x = lx)
bce = 20.0 * y_centers

# North (y = ly)
bcn = np.full(nx, 5.0)

# South (y = 0)
bcs = np.full(nx, np.nan)
bcs[nx // 2] = 50.0

initial_T = 0.0

# 5. Solver
T = FVM(
    lx=lx, ly=ly, t=t_total,
    nx=nx, ny=ny, nt=nt,
    rho=rho, cv=cv, l=lam,
    bcw=bcw, bce=bce, bcn=bcn, bcs=bcs,
    initial_T=initial_T
)

# 6. Export to clipboard for Excel
df = pd.DataFrame(T.T)
df.to_clipboard(excel=True, sep='\t', index=False, header=False)
print(f"Computed matrix {T.T.shape} successfully copied to clipboard.")

# 7. Visualization
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.autolayout": True
})

dx = lx / nx
dy = ly / ny
x = np.linspace(0.5 * dx, lx - 0.5 * dx, nx)
y = np.linspace(0.5 * dy, ly - 0.5 * dy, ny)
X, Y = np.meshgrid(x, y)
T_plot = T.T

fig, ax = plt.subplots(figsize=(9, 4), dpi=150)

levels = np.linspace(T_plot.min(), T_plot.max(), 35)
cf = ax.contourf(X, Y, T_plot, levels=levels, cmap='inferno')
cs = ax.contour(X, Y, T_plot, levels=10, colors='white', alpha=0.35, linewidths=0.7)
ax.clabel(cs, inline=True, fontsize=7.5, fmt=r'$%d\,^\circ\mathrm{C}$')

cbar = fig.colorbar(cf, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label(r'$T \; [^\circ\mathrm{C}]$', rotation=90)

ax.set_xlim(0, lx)
ax.set_ylim(0, ly)
ax.set_aspect('equal')
ax.set_xlabel(r'$x \; [\mathrm{m}]$')
ax.set_ylabel(r'$y \; [\mathrm{m}]$')
ax.set_title(
    rf'$T(x, y)$ at $t = 5.0\,\mathrm{{days}}$'
    rf' $\quad (N_x \times N_y = {nx} \times {ny}, \; \Delta t = {t_total/nt:.1f}\,\mathrm{{s}})$',
    pad=10
)

# Annotations of applied boundary conditions
kw_box = dict(fontsize=7.5, color='white', weight='semibold',
              bbox=dict(boxstyle='square,pad=0.15', fc='black', ec='none', alpha=0.45))

ax.text(lx / 2, ly - 0.04, r'$\varphi_m = 5\,^\circ\mathrm{C}$', ha='center', va='top', **kw_box)
ax.text(lx / 2, 0.04, r'$T(l/2, 0) = 50\,^\circ\mathrm{C}$', ha='center', va='bottom', **kw_box)
ax.text(0.04, ly / 2, r'$\psi_0(y) = 20y^2$', ha='left', va='center', rotation=90, **kw_box)
ax.text(lx - 0.04, ly / 2, r'$\psi_l(y) = 20y$', ha='right', va='center', rotation=-90, **kw_box)

plt.show()

# --- 3D Surface Plot (z = T) ---
fig_3d = plt.figure(figsize=(9.5, 5.5), dpi=150)
ax_3d = fig_3d.add_subplot(111, projection='3d')

surf = ax_3d.plot_surface(
    X, Y, T_plot,
    cmap='inferno',
    edgecolor='none',
    antialiased=True,
    rstride=1,
    cstride=2,
    alpha=0.95
)

cbar_3d = fig_3d.colorbar(surf, ax=ax_3d, shrink=0.55, aspect=14, pad=0.08)
cbar_3d.set_label(r'$T \; [^\circ\mathrm{C}]$', rotation=90)

ax_3d.set_xlabel(r'$x \; [\mathrm{m}]$', labelpad=6)
ax_3d.set_ylabel(r'$y \; [\mathrm{m}]$', labelpad=6)
ax_3d.set_zlabel(r'$T \; [^\circ\mathrm{C}]$', labelpad=6)
ax_3d.set_title(
    rf'3D Temperature Profile $T(x, y)$ at $t = 5.0\,\mathrm{{days}}$',
    pad=14
)

# Isometric-like camera viewpoint and scaling
ax_3d.view_init(elev=28, azim=-62)
ax_3d.set_box_aspect((lx, ly, 0.7))

plt.show()