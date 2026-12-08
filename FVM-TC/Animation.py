import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -----------------------------------------------------------------------------
# 1. SOLVER FUNCTION (Finite Volume Method)
# -----------------------------------------------------------------------------
def solve_2d_heat_fvm(lx, ly, t_total, nx, ny, nt, rho, cv, lam, 
                       bc_w, bc_e, bc_s, bc_n, t_init, n_frames=100, lz=1.0):
    """
    2D Transient Heat Conduction Solver using Cell-Centered FVM.
    Returns spatial snapshots: shape (n_frames, nx, ny) and timestamps.
    """
    # Cell geometry
    dx = lx / nx
    dy = ly / ny
    dt = t_total / nt
    V  = dx * dy * lz

    # Face areas normal to x and y axes
    Sx = dy * lz
    Sy = dx * lz

    # Base internal face conductances (F = lambda * S / delta)
    Fw_int = lam * Sx / dx
    Fe_int = lam * Sx / dx
    Fs_int = lam * Sy / dy
    Fn_int = lam * Sy / dy

    # Face conductance matrices
    FW = np.full((nx, ny), Fw_int)
    FE = np.full((nx, ny), Fe_int)
    FS = np.full((nx, ny), Fs_int)
    FN = np.full((nx, ny), Fn_int)

    # Static boundary influx array (Q_bc = F_boundary * T_boundary)
    Q_bc = np.zeros((nx, ny))

    def apply_bc(side, bc):
        nonlocal FW, FE, FS, FN, Q_bc
        is_dirichlet = isinstance(bc, tuple) and bc[0] == 'Dirichlet'
        val = bc[1] if is_dirichlet else 0.0

        if side == 'W':  # West (x = 0)
            if is_dirichlet:
                FW[0, :] = 2.0 * Fw_int
                Q_bc[0, :] += FW[0, :] * val
            else:
                FW[0, :] = 0.0

        elif side == 'E':  # East (x = lx)
            if is_dirichlet:
                FE[-1, :] = 2.0 * Fe_int
                Q_bc[-1, :] += FE[-1, :] * val
            else:
                FE[-1, :] = 0.0

        elif side == 'S':  # South (y = 0)
            if is_dirichlet:
                FS[:, 0] = 2.0 * Fs_int
                Q_bc[:, 0] += FS[:, 0] * val
            else:
                FS[:, 0] = 0.0

        elif side == 'N':  # North (y = ly)
            if is_dirichlet:
                FN[:, -1] = 2.0 * Fn_int
                Q_bc[:, -1] += FN[:, -1] * val
            else:
                FN[:, -1] = 0.0

    apply_bc('W', bc_w)
    apply_bc('E', bc_e)
    apply_bc('S', bc_s)
    apply_bc('N', bc_n)

    # Central balance coefficient and time-stepping factor
    FC = FW + FE + FS + FN
    coef = dt / (rho * cv * V)

    # Initial state
    T_old = np.full((nx, ny), float(t_init))

    # Snapshot recording parameters
    save_every = max(1, nt // n_frames)
    history = [T_old.copy()]
    times = [0.0]

    # Explicit time-stepping loop
    for step in range(1, nt + 1):
        # Flux balance: -F_C * T_C + Q_boundaries
        flux = -FC * T_old + Q_bc

        # Neighbor cell contributions
        flux[:-1, :] += FE[:-1, :] * T_old[1:, :]   # from East
        flux[1:, :]  += FW[1:, :]  * T_old[:-1, :]  # from West
        flux[:, :-1] += FN[:, :-1] * T_old[:, 1:]   # from North
        flux[:, 1:]  += FS[:, 1:]  * T_old[:, :-1]  # from South

        # State update
        T_new = T_old + coef * flux
        T_old[:] = T_new

        if step % save_every == 0 or step == nt:
            history.append(T_old.copy())
            times.append(step * dt)

    return np.array(history), np.array(times)


# -----------------------------------------------------------------------------
# 2. SIMULATION SETUP & PARAMETERS
# -----------------------------------------------------------------------------
# Physical properties (Structural steel)
rho_mat = 7800.0   # Density [kg/m^3]
cv_mat  = 460.0    # Specific heat capacity [J/(kg*K)]
lam_mat = 50.0     # Thermal conductivity [W/(m*K)]

# Spatial domain
lx_dim, ly_dim = 0.2, 0.2
nx_cells, ny_cells = 60, 60

# Temporal domain
t_end = 90.0
n_steps = 3000
frames_count = 120

# Boundary conditions
bc_west  = ('Dirichlet', 80.0)
bc_east  = 'Neumann'
bc_north = ('Dirichlet', 150.0)
bc_south = ('Dirichlet', 10.0)
initial_temp = 20.0

# Compute solution
history, times = solve_2d_heat_fvm(
    lx=lx_dim, ly=ly_dim, t_total=t_end,
    nx=nx_cells, ny=ny_cells, nt=n_steps,
    rho=rho_mat, cv=cv_mat, lam=lam_mat,
    bc_w=bc_west, bc_e=bc_east, bc_s=bc_south, bc_n=bc_north,
    t_init=initial_temp, n_frames=frames_count
)


# -----------------------------------------------------------------------------
# 3. ANIMATION RENDERING (Matplotlib)
# -----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.autolayout": True
})

# DPI explicitly set to 150
fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)

# Global color scale bounds
t_min_val = min(initial_temp, 10.0)
t_max_val = max(150.0, 80.0)

# Temperature field display
im = ax.imshow(
    history[0].T,
    origin='lower',
    extent=[0, lx_dim, 0, ly_dim],
    cmap='inferno',
    vmin=t_min_val,
    vmax=t_max_val,
    interpolation='bicubic'
)

# Colorbar
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label(r'$T \; [^\circ\mathrm{C}]$', rotation=90)
cbar.ax.tick_params(labelsize=8.5)

# Domain boundaries and labels
ax.set_xlim(0, lx_dim)
ax.set_ylim(0, ly_dim)
ax.set_aspect('equal')
ax.set_xlabel(r'$x \; [\mathrm{m}]$')
ax.set_ylabel(r'$y \; [\mathrm{m}]$')

# Boundary condition annotations
kw_box = dict(
    fontsize=8,
    color='white',
    weight='semibold',
    bbox=dict(boxstyle='square,pad=0.15', fc='black', ec='none', alpha=0.45)
)
ax.text(lx_dim / 2, ly_dim - 0.007, r'$\Gamma_N:\; T = 150\,^\circ\mathrm{C}$', ha='center', va='top', **kw_box)
ax.text(lx_dim / 2, 0.007, r'$\Gamma_S:\; T = 10\,^\circ\mathrm{C}$', ha='center', va='bottom', **kw_box)
ax.text(0.007, ly_dim / 2, r'$\Gamma_W:\; T = 80\,^\circ\mathrm{C}$', ha='left', va='center', rotation=90, **kw_box)
ax.text(lx_dim - 0.007, ly_dim / 2, r'$\Gamma_E:\; \mathbf{q}\cdot\mathbf{n} = 0$', ha='right', va='center', rotation=-90, **kw_box)

# Title updated per frame
title_label = ax.set_title(rf'$T(x, y, t) \quad \text{{at}} \quad t = {times[0]:.2f}\,\mathrm{{s}}$', pad=10)

def update(frame_idx):
    im.set_data(history[frame_idx].T)
    title_label.set_text(rf'$T(x, y, t) \quad \text{{at}} \quad t = {times[frame_idx]:.2f}\,\mathrm{{s}}$')
    return [im, title_label]

# blit=False prevents text ghosting and overlapping artifacts
anim = FuncAnimation(
    fig,
    update,
    frames=len(history),
    interval=30,  # ~33 FPS
    blit=False
)

plt.show()
