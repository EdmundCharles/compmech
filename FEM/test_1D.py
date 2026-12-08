import numpy as np
from fem import TrussElement, assemble_global_stiffness, solve

# input data
nodes = np.array([
    [0.0, 0.0],
    [5.0, 0.0]
])

E = 2e10
S = 1e-4

connectivity = [(0, 1)]
n_dof = 2 * len(nodes)

# create elements
elements = [
    TrussElement(i, j, nodes, E, S)
    for i, j in connectivity
]

# loads and boundary conditions
F = np.array([0.0, 0.0, 1000.0, 0.0])
fixed_dofs = [0, 1, 3]

# assemble and solve
K = assemble_global_stiffness(elements, n_dof)
u = solve(K, F, fixed_dofs)

# compute results
strains = np.array([el.strain(u) for el in elements])
stresses = np.array([el.stress(u) for el in elements])
forces = np.array([el.force(u) for el in elements])
R = K @ u - F

# print matrices
print("Gradient matrix:")
print(elements[0].grad_matrix())

print("\nLocal stiffness matrix:")
print(elements[0].local_fe_stiffness())

print("\nTransformation matrix:")
print(elements[0].transformation_matrix())

print("\nGlobal stiffness matrix:")
print(K)

# print results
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

# compute strain energy
energy = 0.5 * u @ K @ u

print("\nStrain energy [J]:")
print(energy)

# verify results
assert np.allclose(K, K.T)
assert np.allclose(u, [0, 0, 0.0025, 0])
assert np.allclose(strains, [0.0005])
assert np.allclose(stresses, [1e7])
assert np.allclose(forces, [1000])
assert np.allclose(R, [-1000, 0, 0, 0])
assert np.isclose(energy, 1.25)

print("\nAll checks passed")