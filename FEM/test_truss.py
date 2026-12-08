import numpy as np
from fem import TrussElement, assemble_global_stiffness, solve

# input data
nodes = np.array([
    [0.0, 0.0],
    [3.0, 0.0],
    [6.0, 0.0],
    [1.5, 2.0],
    [4.5, 2.0]
])

connectivity = [
    (0, 1),
    (1, 2),
    (3, 4),
    (0, 3),
    (3, 1),
    (1, 4),
    (4, 2)
]

E = 2e10
S = 1e-4
n_dof = 2 * len(nodes)

# create elements
elements = [
    TrussElement(i, j, nodes, E, S)
    for i, j in connectivity
]

# apply loads
F = np.zeros(n_dof)

F[2*1+1] = -500
F[2*3] = 500
F[2*3+1] = -1000
F[2*4+1] = -2000

# fix supports
fixed_dofs = [0, 1, 5]

# assemble and solve
K = assemble_global_stiffness(elements, n_dof)
u = solve(K, F, fixed_dofs)

# compute results
strains = np.array([el.strain(u) for el in elements])
stresses = np.array([el.stress(u) for el in elements])
forces = np.array([el.force(u) for el in elements])

R = K @ u - F
energy = 0.5 * u @ K @ u

# print results
np.set_printoptions(precision=6, suppress=True)

print("Global stiffness matrix [N/m]:")
print(K)

print("\nNodal displacements [mm]:")
print(u.reshape(-1, 2) * 1000)

print("\nStrains:")
print(strains)

print("\nStresses [MPa]:")
print(stresses / 1e6)

print("\nAxial forces [N]:")
print(forces)

print("\nReactions [N]:")
print(R.reshape(-1, 2))

print("\nStrain energy [J]:")
print(energy)

# check residual
free_dofs = [
    i for i in range(n_dof)
    if i not in fixed_dofs
]

print("\nMaximum residual [N]:")
print(np.max(np.abs(R[free_dofs])))

print("\nMatrix rank:")
print(np.linalg.matrix_rank(K))

# verify solver
K_ff = K[np.ix_(free_dofs, free_dofs)]
u_ref = np.linalg.solve(K_ff, F[free_dofs])

print("\nSolver verification:")
print(np.allclose(u[free_dofs], u_ref))