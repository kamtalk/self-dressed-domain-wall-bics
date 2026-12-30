r"""
make_bic_fig1_extended.py
-------------------------
Self-contained, zero-override generator for Fig. 1:
  bic_fig1_sequence_and_threshold.pdf

Sweeps g_c from 0.05 to 8.00 at eps = 0.35 (N = 2, p = 2, Higgs threshold
eps^-1 = 2.857143) on L = 65, L_cap = 50, M = 1301 (du = 0.10):
  (a) Full decay-width curve Gamma_H(g_c) showing lobes 1-4, all 4 verified
      CAP-free BVP BIC roots, and shading of the above-threshold regime.
  (b) Binding eps^-1 - Re(Om_H) showing the threshold crossing that terminates
      the sequence, with the kappa_H * L_cap ~ 2 box-limit marker.

Saves PDF only (no PNG).
"""

import numpy as np
from scipy.integrate import solve_bvp
from scipy import sparse
from scipy.sparse.linalg import eigs, eigsh
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.8,
    "legend.fontsize": 6.6,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "lines.linewidth": 1.5,
    "savefig.bbox": "tight",
})


def radial_potential_q(s, N, eps):
    pref = N**2 / (2.0 * eps**2)
    return 0.25 * pref * (s**2 - 1.0) ** 2, pref * (s**2 - 1.0) * s, pref * (3.0 * s**2 - 1.0)


def solve_static_wall(N, eps, L_w=22.0, tol=1e-10):
    steps = np.linspace(0.10, eps, max(1, int(np.ceil((eps - 0.10) / 0.06)) + 1))
    sol = None
    for i, e in enumerate(steps):
        def ode(u, y):
            s, ds, p, dp = y
            ss = np.maximum(s, 1e-6)
            _, dV, _ = radial_potential_q(ss, N, float(e))
            return np.vstack([ds, (ss * dp**2 + dV) / N**2, dp, (np.sin(p) - 2.0 * ss * ds * dp) / ss**2])

        def bc(ya, yb):
            return np.array([ya[1], ya[2] - np.pi, yb[0] - 1.0, yb[2] - 2.0 * np.pi])

        u0 = np.linspace(0.0, L_w, 400)
        if sol is not None:
            y0 = sol.sol(u0)
        else:
            sech = 1.0 / np.cosh(u0)
            y0 = np.vstack([
                np.clip(1.0 - (4.0 * float(e) ** 2 / N**2) * sech**2, 0.25, 1.0),
                (8.0 * float(e) ** 2 / N**2) * (sech**2) * np.tanh(u0),
                4.0 * np.arctan(np.exp(u0)),
                2.0 * sech,
            ])
        sol = solve_bvp(ode, bc, u0, y0, tol=(tol if i == len(steps) - 1 else 1e-8), max_nodes=80000)
        if not sol.success:
            raise RuntimeError(sol.message)
    return sol


def eval_wall_full(sol_w, u_grid):
    L_w = sol_w.x[-1]
    ua = np.minimum(np.abs(u_grid), L_w)
    far = np.abs(u_grid) > L_w
    yw = sol_w.sol(ua)
    s = np.where(far, 1.0, yw[0])
    phi = np.where(far, np.where(u_grid < 0.0, 0.0, 2.0 * np.pi),
                   np.where(u_grid < 0.0, 2.0 * np.pi - yw[2], yw[2]))
    dphi = np.where(far, 0.0, yw[3])
    return s, phi, dphi


def main():
    N, eps = 2, 0.35
    thresh = 1.0 / eps
    L, L_cap, M, W0 = 65.0, 50.0, 1301, 6.0

    # All 4 CAP-free continuum BVP roots (prove_exact_bic_nocap.py + prove_bic4_strictly_bound.py)
    bvp_roots = [1.2724143366, 2.3311185941, 3.3001833039, 4.241636324]

    sol_w = solve_static_wall(N, eps, L_w=22.0, tol=1e-10)
    u_grid = np.linspace(-L, L, M)
    du = u_grid[1] - u_grid[0]
    s, phi, dphi = eval_wall_full(sol_w, u_grid)
    n = M - 2
    u_i, s_i, phi_i, dphi_i = u_grid[1:-1], s[1:-1], phi[1:-1], dphi[1:-1]
    _, _, d2V_i = radial_potential_q(s_i, N, eps)

    off1 = np.ones(n - 1) / (2.0 * du)
    D1 = sparse.diags([-off1, off1], [-1, 1], format="csr")
    D2 = sparse.diags([np.ones(n - 1), -2.0 * np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="csr") / du**2
    H11 = -(N**2) * D2 + sparse.diags(dphi_i**2 + d2V_i, 0, format="csr")
    s_half2 = 0.5 * (s[:-1] ** 2 + s[1:] ** 2)
    H22 = sparse.diags(
        [-s_half2[1:-1] / du**2,
         (s_half2[:-1] + s_half2[1:]) / du**2 + np.cos(phi_i),
         -s_half2[1:-1] / du**2],
        [-1, 0, 1], format="csr"
    )
    H12 = sparse.diags(2.0 * s_i * dphi_i, 0, format="csr") @ D1
    inv_sqrt_M = sparse.diags(np.concatenate([np.full(n, 1.0 / float(N)), 1.0 / s_i]), 0, format="csr")
    W_cap = W0 * (np.maximum((np.abs(u_i) - L_cap) / (L - L_cap), 0.0) ** 3)
    W_mat = 1j * sparse.diags(np.concatenate([W_cap, W_cap]), 0, format="csr")

    ev0_a, ec0 = eigsh((H11 / (N**2)).tocsc(), k=2, sigma=eps**-2 - 1.0, which="LM")
    idx0 = int(np.argmin(ev0_a))
    v0 = ec0[:, idx0].astype(complex)
    v0 /= np.linalg.norm(v0)
    v_prev = np.concatenate([v0, np.zeros(n, dtype=complex)])
    ev_prev = complex(float(ev0_a[idx0]), 0.0)

    g_grid = np.linspace(0.05, 8.00, 160)
    gs, omrs, gams, frs, ovs = [], [], [], [], []
    for g_c in g_grid:
        H_g = sparse.bmat([[H11, g_c * H12], [g_c * H12.T, H22]], format="csr")
        A_g = (inv_sqrt_M @ H_g @ inv_sqrt_M - W_mat).tocsc()
        ev, ec = eigs(A_g, k=24, sigma=ev_prev, which="LM")
        best = None
        for k in range(len(ev)):
            vk = ec[:, k] / np.linalg.norm(ec[:, k])
            fr = float(np.sum(np.abs(vk[:n]) ** 2))
            ep = float(np.sum(np.abs(0.5 * (vk[:n] + vk[:n][::-1])) ** 2) / max(fr, 1e-30))
            ov = abs(np.vdot(v_prev, vk))
            om = np.sqrt(ev[k])
            if om.real < 0:
                om = -om
            if ep > 0.70 and fr > 0.15 and (best is None or ov > best[0]):
                best = (ov, vk, om, ev[k], fr)
        if best is None:
            print(f"Stopped at g_c={g_c:.2f}: mode lost.")
            break
        ov, v_prev, om, ev_prev, fr = best
        gs.append(float(g_c))
        omrs.append(float(om.real))
        gams.append(float(-2.0 * om.imag))
        frs.append(fr)
        ovs.append(float(ov))

    gs = np.array(gs)
    omrs = np.array(omrs)
    gams = np.array(gams)
    frs = np.array(frs)
    binds = thresh - omrs

    neg_idx = np.where(binds < 0.0)[0]
    g_thresh = None
    if len(neg_idx) > 0 and neg_idx[0] > 0:
        j = int(neg_idx[0])
        g_thresh = gs[j - 1] + binds[j - 1] * (gs[j] - gs[j - 1]) / (binds[j - 1] - binds[j])
        print(f"Higgs threshold crossing (eps^-1 = {thresh:.6f}): g_c = {g_thresh:.4f}")

    print(f"Box: L={L}, L_cap={L_cap}, M={M} (du={du:.3f}) | min overlap = {min(ovs):.3f}")
    for i in range(1, len(gams) - 1):
        if gams[i] > gams[i - 1] and gams[i] > gams[i + 1]:
            print(f"  MAX: g_c={gs[i]:.2f}, Om={omrs[i]:.6f}, bind={binds[i]:+.2e}, Gamma={gams[i]:.3e}, f_r={frs[i]:.3f}")
        if gams[i] < gams[i - 1] and gams[i] < gams[i + 1]:
            print(f"  MIN: g_c={gs[i]:.2f}, Om={omrs[i]:.6f}, bind={binds[i]:+.2e}, Gamma={gams[i]:.3e}, f_r={frs[i]:.3f}")

    bind_box = ((2.0 / L_cap) ** 2) / (2.0 * thresh)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))

    ax = axes[0]
    if g_thresh is not None:
        ax.axvspan(g_thresh, 8.15, color="#cccccc", alpha=0.35, zorder=0,
                   label=rf"Above threshold ($g_c > {g_thresh:.2f}$)")
    pos = gams > 0
    ax.semilogy(gs[pos], gams[pos], "o-", ms=2.3, color="#1f77b4", zorder=3,
                label=r"CAP width $\Gamma_H(g_c)$ ($L=65$)")
    ax.axvline(1.0, color="k", ls="--", lw=0.9, label=r"Physical $g_c=1$")
    colors_bvp = ["#d62728", "#9467bd", "#2ca02c", "#ff7f0e"]
    for idx_b, (gr, cb) in enumerate(zip(bvp_roots, colors_bvp), start=1):
        ax.axvline(gr, color=cb, ls=":", lw=1.1, label=rf"BVP BIC $n={idx_b}$ ($g_c^*={gr:.3f}$)")
    ax.set_xlabel(r"Coupling scale $g_c$")
    ax.set_ylabel(r"Decay width $\Gamma_H(g_c)$")
    ax.set_title(r"(a) Threshold-terminated BIC sequence ($\epsilon=0.35,\,N=2,\,p=2$)")
    ax.set_xlim(0.0, 8.10)
    ax.set_ylim(1.5e-7, 6.0e-2)
    ax.legend(loc="upper right", ncol=1, fontsize=6.0, frameon=True, framealpha=0.94)
    ax.grid(alpha=0.25, which="both")

    ax = axes[1]
    if g_thresh is not None:
        ax.axvspan(g_thresh, 4.80, color="#cccccc", alpha=0.35, zorder=0,
                   label=r"Upper Higgs continuum")
    bp = binds > 0
    ax.semilogy(gs[bp], binds[bp], "s-", ms=2.5, color="#d62728", zorder=3,
                label=r"Binding $\epsilon^{-1} - \mathrm{Re}\,\Omega_H$")
    ax.axhline(bind_box, color="k", ls=":", lw=1.0,
               label=rf"$\kappa_H L_{{\mathrm{{cap}}}} \approx 2$ ($\sim {bind_box:.1e}$)")
    ax.axvline(1.0, color="k", ls="--", lw=0.9)
    for gr, cb in zip(bvp_roots, colors_bvp):
        ax.axvline(gr, color=cb, ls=":", lw=1.0)
    ax.set_xlabel(r"Coupling scale $g_c$")
    ax.set_ylabel(r"Binding $\epsilon^{-1} - \mathrm{Re}\,\Omega_H(g_c)$")
    ax.set_title(r"(b) Approach to Higgs threshold $\epsilon^{-1} = 2.8571$")
    ax.set_xlim(0.0, 4.75)
    ax.set_ylim(2e-5, 0.40)
    ax.legend(loc="lower left", fontsize=6.8, frameon=True, framealpha=0.94)
    ax.grid(alpha=0.25, which="both")

    plt.tight_layout()
    plt.savefig("bic_fig1_sequence_and_threshold.pdf")
    plt.close(fig)
    print("Saved: bic_fig1_sequence_and_threshold.pdf")


if __name__ == "__main__":
    main()