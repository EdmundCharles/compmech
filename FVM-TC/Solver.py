import numpy as np

def FVM(lx, ly, t, nx, ny, nt, rho, cv, l, bcw, bce, bcn, bcs, initial_T, lz=1.0):

    # Parameters
    dx = lx / nx
    dy = ly / ny
    dt = t / nt
    V = dx * dy * lz
    
    # Face areas
    Sx = dy * lz
    Sy = dx * lz

    # Face coefficients F_internal
    Fw_int = l * Sx / dx
    Fe_int = l * Sx / dx
    Fn_int = l * Sy / dy
    Fs_int = l * Sy / dy

    FW = np.full((nx, ny), Fw_int)
    FE = np.full((nx, ny), Fe_int)
    FN = np.full((nx, ny), Fn_int)
    FS = np.full((nx, ny), Fs_int)

    # Static boundary influx array
    Q_bc = np.zeros((nx, ny))

    # Western boundary 
    for j in range(ny):
        if np.isnan(bcw[j]):
            FW[0, j] = 0.0
        else:
            FW[0, j] = 2.0 * Fw_int
            Q_bc[0, j] = FW[0, j] * bcw[j]

    # Eastern boundary
    for j in range(ny):
        if np.isnan(bce[j]):
            FE[-1, j] = 0.0
        else:
            FE[-1, j] = 2.0 * Fe_int
            Q_bc[-1, j] = FE[-1, j] * bce[j]

    # Southern boundary
    for i in range(nx):
        if np.isnan(bcs[i]):
            FS[i, 0] = 0.0
        else:
            FS[i, 0] = 2.0 * Fs_int
            Q_bc[i, 0] = FS[i, 0] * bcs[i]

    # Northern boundary
    for i in range(nx):
        if np.isnan(bcn[i]):
            FN[i, -1] = 0.0
        else:
            FN[i, -1] = 2.0 * Fn_int
            Q_bc[i, -1] = FN[i, -1] * bcn[i]

    # Coefficients
    FC = FW + FE + FN + FS
    coef = dt / (rho * cv * V)

    # T
    T_old = np.full((nx, ny), float(initial_T))
    T_new = np.empty((nx, ny))

    # Explicit scheme
    for step in range(nt):
        # Outflux from cell center and static influx from boundaries
        flux = -FC * T_old + Q_bc

        # Internal fluxes
        flux[:-1, :] += FE[:-1, :] * T_old[1:, :]   # from East
        flux[1:, :]  += FW[1:, :]  * T_old[:-1, :]  # from West
        flux[:, :-1] += FN[:, :-1] * T_old[:, 1:]   # from North
        flux[:, 1:]  += FS[:, 1:]  * T_old[:, :-1]  # from South

        # Temperature update
        T_new = T_old + coef * flux
        T_old[:] = T_new

    return T_old