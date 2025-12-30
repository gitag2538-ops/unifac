import numpy as np
import matplotlib.pyplot as plt


# ======================================================
# Classe décrivant une molécule selon UNIFAC
# ======================================================
class MoleculeUNIFAC:
    def _init_(self, name, groups):
        self.name = name
        self.groups = groups

        self.R = {
            'CH3': 0.9011,
            'CH2': 0.6744,
            'CH': 0.4469,
            'OH': 1.0000,
            'H2O': 0.9200,
            'CH3CO': 1.6724
        }

        self.Q = {
            'CH3': 0.848,
            'CH2': 0.540,
            'CH': 0.228,
            'OH': 1.200,
            'H2O': 1.400,
            'CH3CO': 1.488
        }

        self.r = sum(n * self.R[g] for g, n in groups.items())
        self.q = sum(n * self.Q[g] for g, n in groups.items())

    def _repr_(self):
        return f"{self.name} : r = {self.r:.4f}, q = {self.q:.4f}"


# ======================================================
# UNIFAC – partie combinatorielle
# ======================================================
def unifac_combinatorial(x1, mol1, mol2):

    eps = 1e-12
    x1 = np.clip(x1, eps, 1 - eps)
    x2 = 1 - x1
    z = 10

    r1, r2 = mol1.r, mol2.r
    q1, q2 = mol1.q, mol2.q

    phi1 = x1 * r1 / (x1 * r1 + x2 * r2)
    phi2 = x2 * r2 / (x1 * r1 + x2 * r2)

    theta1 = x1 * q1 / (x1 * q1 + x2 * q2)
    theta2 = x2 * q2 / (x1 * q1 + x2 * q2)

    l1 = (z / 2) * (r1 - q1) - (r1 - 1)
    l2 = (z / 2) * (r2 - q2) - (r2 - 1)

    ln_gamma1 = (
        np.log(phi1 / x1)
        + (z / 2) * q1 * np.log(theta1 / phi1)
        + l1
        - (phi1 / x1) * (x1 * l1 + x2 * l2)
    )

    ln_gamma2 = (
        np.log(phi2 / x2)
        + (z / 2) * q2 * np.log(theta2 / phi2)
        + l2
        - (phi2 / x2) * (x1 * l1 + x2 * l2)
    )

    return ln_gamma1, ln_gamma2


# ======================================================
# Molécules
# ======================================================
ethanol = MoleculeUNIFAC("Éthanol", {'CH3': 1, 'CH2': 1, 'OH': 1})
eau = MoleculeUNIFAC("Eau", {'H2O': 1})

print(ethanol)
print(eau)


# ======================================================
# Calcul
# ======================================================
x = np.linspace(0.01, 0.99, 99)
ln_g1, ln_g2 = unifac_combinatorial(x, ethanol, eau)

g1 = np.exp(ln_g1)
g2 = np.exp(ln_g2)


# ======================================================
# Plot
# ======================================================
plt.figure(figsize=(9, 6))
plt.plot(x, g1, label="γ éthanol (comb.)", linewidth=2)
plt.plot(x, g2, label="γ eau (comb.)", linewidth=2)
plt.axhline(1, linestyle="--", alpha=0.4)

plt.xlabel("Fraction molaire d’éthanol")
plt.ylabel("Coefficient d’activité")
plt.title("UNIFAC – Partie combinatorielle (Éthanol / Eau)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()