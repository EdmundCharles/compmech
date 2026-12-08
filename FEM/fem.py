import numpy as np
import matplotlib.pyplot as plt


class TrussElement:
    def __init__(self, i, j, nodes, E, S):
        self.i = i
        self.j = j
        self.E = E
        self.S = S

        dx, dy = nodes[j] - nodes[i]
        self.L = np.hypot(dx, dy)
        self.l = dx / self.L
        self.m = dy / self.L

        self.dofs = [2*i, 2*i+1, 2*j, 2*j+1]

    def grad_matrix(self):
        B = np.array([[-1,1]])/self.L
        return B
    
    def local_fe_stiffness(self):
        k_e = self.E*self.S/self.L*np.array([[1,-1],[-1,1]])
        return k_e

    def transformation_matrix(self):
        T = np.array([[self.l,self.m,0,0],[0,0,self.l,self.m]])
        return T

    def global_fe_stiffness(self):
        T = self.transformation_matrix()
        k_e = self.local_fe_stiffness()
        k_e_g = T.T @ k_e @ T
        return k_e_g
    
    def strain(self, u):
        B = self.grad_matrix()
        T = self.transformation_matrix()
        u_e_g = u[self.dofs]
        eps = B@T@u_e_g
        return eps[0]

    def stress(self,u):
        eps = self.strain(u)
        sigma = self.E*eps
        return sigma

    def force(self,u):
        sigma = self.stress(u)
        N = sigma*self.S
        return N

    
    

def rotations_np(A, b):
    n = len(A)
    Ab = np.column_stack((A, b)).astype(float)

    # forward elimination
    for i in range(n):
        for j in range(i+1, n):
            aii = Ab[i, i]
            aji = Ab[j, i]

            if aji == 0:
                continue

            r = np.hypot(aii, aji)
            c = aii / r
            s = aji / r

            Ab[i], Ab[j] = (
                c*Ab[i] + s*Ab[j],
                -s*Ab[i] + c*Ab[j]
            )

    # back substitution
    x = np.zeros(n)

    for i in range(n-1, -1, -1):
        x[i] = (
            Ab[i, n] - Ab[i, i+1:n] @ x[i+1:n]
        ) / Ab[i, i]

    return x

def assemble_global_stiffness(elements, n_dof):

    K = np.zeros((n_dof,n_dof))

    for el in elements:
        k_e_g = el.global_fe_stiffness()
        dofs = el.dofs

        for a in range(4):
            for b in range(4):
                K[dofs[a], dofs[b]] += k_e_g[a, b]

    return K

def solve(K, F, fixed_dofs):

    free_dofs = [
    i for i in range(len(F))
    if i not in fixed_dofs
    ]

    K_ff = K[np.ix_(free_dofs,free_dofs)]
    F_f = F[free_dofs]

    u_f = rotations_np(K_ff, F_f)

    u = np.zeros(len(F))
    u[free_dofs] = u_f

    return u


def write_inp(filename, nodes, elements, F, fixed_dofs):
    E = elements[0].E
    S = elements[0].S

    with open(filename, "w") as f:

        # heading
        f.write("*Heading\n")
        f.write("Truss FEM verification\n")

        # nodes
        f.write("*Node\n")
        for i, (x, y) in enumerate(nodes, start=1):
            f.write(f"{i}, {x}, {y}\n")

        # elements
        f.write("*Element, type=T2D2, elset=TRUSS\n")
        for e, el in enumerate(elements, start=1):
            f.write(f"{e}, {el.i+1}, {el.j+1}\n")

        # material
        f.write("*Material, name=MAT\n")
        f.write("*Elastic\n")
        f.write(f"{E}, 0.3\n")

        # section
        f.write("*Solid Section, elset=TRUSS, material=MAT\n")
        f.write(f"{S}\n")

        # boundary conditions
        f.write("*Boundary\n")
        for dof in fixed_dofs:
            node = dof // 2 + 1
            direction = dof % 2 + 1
            f.write(f"{node}, {direction}, {direction}, 0.0\n")

        # static step
        f.write("*Step, name=Load, nlgeom=NO\n")
        f.write("*Static\n")
        f.write("1.0, 1.0\n")

        # loads
        f.write("*Cload\n")
        for dof, force in enumerate(F):
            if force != 0:
                node = dof // 2 + 1
                direction = dof % 2 + 1
                f.write(f"{node}, {direction}, {force}\n")

        # field output
        f.write("*Output, field\n")
        f.write("*Node Output\n")
        f.write("U, RF\n")
        f.write("*Element Output\n")
        f.write("S, E\n")

        # text output
        f.write("*Node Print\n")
        f.write("U, RF\n")
        f.write("*El Print, elset=TRUSS\n")
        f.write("S, E\n")

        f.write("*End Step\n")

def read_abaqus(filename, nodes, elements):
    U_abaqus = np.zeros((len(nodes), 2))
    N_abaqus = np.zeros(len(elements))

    mode = None

    with open(filename, "r") as f:
        for line in f:
            parts = line.split()

            if "NODE" in parts and "U1" in parts:
                mode = "nodes"
                continue

            if "ELEMENT" in parts and "S11" in parts:
                mode = "elements"
                continue

            if not parts:
                continue

            if parts[0] == "MAXIMUM":
                mode = None

            if not parts[0].isdigit():
                continue

            if mode == "nodes" and len(parts) == 5:
                i = int(parts[0]) - 1
                U_abaqus[i] = [float(parts[1]), float(parts[2])]

            elif mode == "elements" and len(parts) == 4:
                i = int(parts[0]) - 1
                N_abaqus[i] = float(parts[2]) * elements[i].S
        return U_abaqus, N_abaqus
