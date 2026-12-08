
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
from fem import TrussElement, assemble_global_stiffness, solve, write_inp, read_abaqus

# constants
E = 2e10
S = 1e-4
P = 1000.0

# nodes and connections
nodes = np.array([
    # lower chord
    [0.0,  0.00],
    [3.0,  0.45],
    [6.0,  0.90],
    [9.0,  1.05],
    [12.0, 1.20],
    [18.0, 0.90],
    [21.0, 0.45],
    [24.0, 0.00],

    # upper chord
    [3.0,  1.50],
    [6.0,  3.00],
    [9.0,  4.50],
    [12.0, 6.00],
    [15.0, 4.50],
    [18.0, 3.00],
    [21.0, 1.50]
])

connectivity = [
    # lower chord
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 6),
    (6, 7),

    # upper chord
    (0, 8),
    (8, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (12, 13),
    (13, 14),
    (14, 7),

    # vertical members
    (1, 8),
    (2, 9),
    (3, 10),
    (4, 11),
    (5, 13),
    (6, 14),

    # diagonal members
    (8, 2),
    (2, 10),
    (10, 4),
    (4, 12),
    (12, 5),
    (5, 14)
]

# dof
n_dof = 2 * len(nodes)

# force application
F = np.zeros(n_dof)

loaded_nodes = [8, 9, 10, 11, 12, 13, 14]

for i in loaded_nodes:
    F[2*i+1] = -P

# bc

fixed_dofs = [0, 1, 14, 15]

# creating finite elements
elements = [
    TrussElement(i, j, nodes, E, S)
    for i, j in connectivity
]
# global stiffness matrix K
K = assemble_global_stiffness(elements, n_dof)
# solving for nodal displacements
u = solve(K, F, fixed_dofs)
# extracting results
forces = np.array([el.force(u) for el in elements])
stresses = np.array([el.stress(u) for el in elements])
strains = np.array([el.strain(u) for el in elements])
# reaction
R = K @ u - F

# .inp for abaqus
write_inp("variant11.inp", nodes, elements, F, fixed_dofs)

print(np.linalg.norm(u.reshape(-1, 2), axis=1).max())


def copy_results():
    U = u.reshape(-1, 2)
    U_abaqus, N_abaqus = read_abaqus("variant11(1).dat",nodes,elements)

    # copy results
    results = [
        ("Ux Code", U[:, 0], "%.9f"),
        ("Ux Abaqus", U_abaqus[:, 0], "%.9f"),
        ("Uy Code", U[:, 1], "%.9f"),
        ("Uy Abaqus", U_abaqus[:, 1], "%.9f"),
        ("N Code", forces, "%.4f"),
        ("N Abaqus", N_abaqus, "%.4f")
    ]

    for name, values, fmt in results:
        pd.DataFrame(values).to_clipboard(
            index=False,
            header=False,
            decimal=".",
            sep="\t",
            float_format=fmt
        )

        input(f"{name} copied. Press Enter to continue...")
# copy_results()
#plots

from matplotlib.collections import LineCollection

scale = 15
U = u.reshape(-1, 2)
deformed = nodes + scale * U


def plot_field(values, title, label, filename, nodal=True):
    fig, ax = plt.subplots(figsize=(10, 5))

    segments = []
    colors = []

    for k, el in enumerate(elements):
        i, j = el.i, el.j
        ids = [i, j]

        # plot undeformed frame
        ax.plot(
            nodes[ids, 0],
            nodes[ids, 1],
            "--",
            color="gray",
            linewidth=1,
            alpha=0.6
        )

        # interpolate nodal values
        if nodal:
            points = np.linspace(deformed[i], deformed[j], 101)
            vals = np.linspace(values[i], values[j], 101)

            segments.extend(
                np.stack((points[:-1], points[1:]), axis=1)
            )
            colors.extend((vals[:-1] + vals[1:]) / 2)

        # use constant element values
        else:
            segments.append(deformed[ids])
            colors.append(values[k])

    # create contour
    lc = LineCollection(
        segments,
        cmap="jet",
        linewidths=3
    )

    lc.set_array(np.array(colors))
    lc.set_clim(values.min(), values.max())
    ax.add_collection(lc)

    # configure axes
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.margins(0.06)

    ax.set_title(title, fontsize=13)

    # create legend
    ax.plot(
        [], [], "--",
        color="gray",
        label="Undeformed frame"
    )
    # ax.legend(loc="lower left", frameon=False)

    # create colorbar
    cbar = fig.colorbar(
    lc, ax=ax,
    location="bottom",
    shrink=0.5,
    pad=0.03
    )

    cbar.set_label(label)
    cbar.ax.tick_params(labelsize=10)


    # fig.tight_layout()
    fig.savefig(filename, dpi=300)


# plot results
plot_field(
    U[:, 0],
    f"Horizontal displacement (scale {scale}:1)",
    "$U_x$ [m]",
    "Ux_code.png"
)

plot_field(
    U[:, 1],
    f"Vertical displacement (scale {scale}:1)",
    "$U_y$ [m]",
    "Uy_code.png"
)

plot_field(
    forces,
    f"Axial force (scale {scale}:1)",
    "$N$ [N]",
    "N_code.png",
    nodal=False
)

# plt.show()

def write_vtk(filename, nodes, elements, u, forces):
    U = u.reshape(-1, 2)

    n_nodes = len(nodes)
    n_elements = len(elements)

    with open(filename, "w") as f:
        # write header
        f.write("# vtk DataFile Version 1.0\n")
        f.write("Truss FEM results\n")
        f.write("ASCII\n\n")
        f.write("DATASET POLYDATA\n")

        # write nodes
        f.write(f"POINTS {n_nodes} float\n")
        for x, y in nodes:
            f.write(f"{x:.12e} {y:.12e} 0.0\n")

        # write elements
        f.write(f"\nLINES {n_elements} {3 * n_elements}\n")
        for el in elements:
            f.write(f"2 {el.i} {el.j}\n")

        # write displacements
        f.write(f"\nPOINT_DATA {n_nodes}\n")
        f.write("VECTORS Displacements float\n")
        for ux, uy in U:
            f.write(f"{ux:.12e} {uy:.12e} 0.0\n")

        # write axial forces
        f.write(f"\nCELL_DATA {n_elements}\n")
        f.write("SCALARS Forces float\n")
        f.write("LOOKUP_TABLE default\n")
        for N in forces:
            f.write(f"{N:.12e}\n")


write_vtk("variant11.vtk", nodes, elements, u, forces)

