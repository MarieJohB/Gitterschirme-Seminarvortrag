"""
Shielding effectiveness (SE) of a hexagonal honeycomb mesh.

Based on:
  K.-W. Lee, Y.-C. Cheong, I.-P. Hong, J.-G. Yook,
  "Design Equation of Shielding Effectiveness of Honeycomb", ISAP 2005.

Implemented equations
---------------------
1) Single hexagonal waveguide cell (Table 1):
       SE_unit = 17.5 * (d/g) * sqrt(1 - (fc/f)^2)      [dB]
       fc = 17580 / g   [MHz],  g in mm, d in mm, f in MHz

2) Infinite array of parallel-plate waveguides (Eq. 2):
       SE_array = -20*log10( (2*k*g/pi) * cos(phi) )    [dB]
       k = 2*pi*f/c  (rad/mm, f in MHz, c = 3e8 m/s)

3) Honeycomb SE (Eq. 3):
       SE = SE_unit + SE_array

4) Low-frequency correction (Eq. 4, paper's modification):
   The paper adds a third term so that SE converges to a finite
   floor at low frequency (FEM converges to ~85 dB, Fig. 2b)
   instead of Eq. (3) rising without bound. The correction is
   applied for f/fc > 5*R with R = 3.18/g. Since the exact
   algebraic form of the third term is not fully legible in the
   paper, it is modeled here as a floor:
       SE = min(SE_unit + SE_array, SE_floor)

Note: below cutoff (f < fc) the waveguide is evanescent; the
attenuation term uses sqrt((fc/f)^2 - 1), which is the physical
evanescent decay and yields the flat, high-SE low-frequency
plateau seen in the paper's Fig. 3c.

The number of honeycomb cells N is computed from the mesh area
(1 m x 1 m) and the single-cell area. As demonstrated in the
paper (Fig. 4), the SE is essentially independent of N and is
governed by g and d.
"""

import numpy as np
import matplotlib.pyplot as plt

# ------------------------- user parameters -------------------------
F_MIN_GHZ   = 1.0          # start frequency [GHz]
F_MAX_GHZ   = 5.0          # end frequency [GHz]
N_POINTS    = 500          # number of frequency samples

G_VALUES_MM = [3.18, 1.59, 1.25]   # transverse dimension g [mm]
D_MM        = 6.35                 # honeycomb (waveguide) length d [mm]
PHI_DEG     = 90.0                 # angle of incidence [deg]

MESH_SIDE_MM = 1000.0              # mesh size: 1 m x 1 m
SE_FLOOR_DB  = 85.0                # low-frequency floor [dB] (paper Fig. 2b)
APPLY_FLOOR  = True                # enable Eq. (4) correction
SAVE_PLOT    = True                # save figure as PDF/PNG


# ------------------------- core equations --------------------------
def f_c_hex(g_mm):
    """Cutoff frequency of a hexagonal waveguide [MHz]. g in mm."""
    return 17580.0 / g_mm


def se_unit_hex(g_mm, d_mm, f_mhz):
    """SE of one hexagonal cell [dB] (Table 1, Eq. 1)."""
    fc = f_c_hex(g_mm)
    x = (fc / f_mhz) ** 2
    # above cutoff: sqrt(1 - x); below cutoff: evanescent sqrt(x - 1)
    term = np.sqrt(np.abs(1.0 - x))
    return 17.5 * (d_mm / g_mm) * term


def se_array(g_mm, f_mhz, phi_deg):
    """SE of the infinite waveguide array [dB] (Eq. 2)."""
    k = 2.0 * np.pi * f_mhz / 3.0e8          # wavenumber [rad/mm]
    arg = (2.0 * k * g_mm / np.pi) * np.cos(np.deg2rad(phi_deg))
    return -20.0 * np.log10(arg)


def se_honeycomb(g_mm, d_mm, f_mhz, phi_deg=90.0,
                 floor_db=None, apply_floor=True):
    """Total honeycomb SE [dB] (Eq. 3 + low-frequency correction)."""
    se = se_unit_hex(g_mm, d_mm, f_mhz) + se_array(g_mm, f_mhz, phi_deg)
    if apply_floor and floor_db is not None:
        se = np.minimum(se, floor_db)
    return se


def honeycomb_count(g_mm, mesh_side_mm):
    """
    Number of hexagonal cells needed to tile a square mesh.

    g = width across flats of the hexagon, so the hexagon side is
    a = g/2 and the area of one cell is (3*sqrt(3)/2) * a^2.
    """
    a = g_mm / 2.0
    a_cell = (3.0 * np.sqrt(3.0) / 2.0) * a ** 2      # mm^2
    n = int(np.ceil(mesh_side_mm ** 2 / a_cell))
    return n, a_cell


# ------------------------- main ------------------------------------
def main():
    f_mhz = np.linspace(F_MIN_GHZ * 1e3, F_MAX_GHZ * 1e3, N_POINTS)

    print(f"Mesh: {MESH_SIDE_MM/1000:.1f} m x {MESH_SIDE_MM/1000:.1f} m | "
          f"d = {D_MM} mm | phi = {PHI_DEG} deg | "
          f"floor = {SE_FLOOR_DB} dB (on: {APPLY_FLOOR})\n")
    print(f"{'g [mm]':>8} {'fc [MHz]':>10} {'N cells':>9} "
          f"{'SE@1GHz':>9} {'SE@3GHz':>9} {'SE@5GHz':>9}")

    fig, ax = plt.subplots(figsize=(8, 5))

    for g in G_VALUES_MM:
        n_cells, a_cell = honeycomb_count(g, MESH_SIDE_MM)
        se = se_honeycomb(g, D_MM, f_mhz, PHI_DEG,
                          floor_db=SE_FLOOR_DB, apply_floor=APPLY_FLOOR)

        f_chk = np.array([1e3, 3e3, 5e3])
        se_chk = se_honeycomb(g, D_MM, f_chk, PHI_DEG,
                              floor_db=SE_FLOOR_DB, apply_floor=APPLY_FLOOR)
        print(f"{g:8.2f} {f_c_hex(g):10.0f} {n_cells:9d} "
              f"{se_chk[0]:9.1f} {se_chk[1]:9.1f} {se_chk[2]:9.1f}")

        label = (f"g = {g:.2f} mm  (N = {n_cells:,})")
        ax.semilogx(f_mhz / 1e3, se, label=label)

    ax.set_xlabel("Frequency [GHz]")
    ax.set_ylabel("Shielding effectiveness [dB]")
    ax.set_title(f"Honeycomb mesh {MESH_SIDE_MM/1000:.0f} m x "
                 f"{MESH_SIDE_MM/1000:.0f} m, d = {D_MM} mm, "
                 f"phi = {PHI_DEG:.0f} deg")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    if SAVE_PLOT:
        plt.savefig("honeycomb_se.pdf", bbox_inches="tight")
        plt.savefig("honeycomb_se.png", bbox_inches="tight", dpi=150)
        print("\nSaved: honeycomb_se.pdf / honeycomb_se.png")
    plt.show()


if __name__ == "__main__":
    main()
