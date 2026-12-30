# Self-Dressed Bound States in the Continuum of Pinched Topological Domain Walls

Reproducible Python scripts for the manuscript:

> **Kenneth A. Menard**, *"Self-Dressed Bound States in the Continuum of Pinched Topological Domain Walls"* (2026)  
> ORCID: [0009-0001-7789-6576](https://orcid.org/0009-0001-7789-6576)

Background derivations of the coherent-state static energy functional, universal pinching scaling, and Bloch-Ising fold continuation are archived on Zenodo: [https://doi.org/10.5281/zenodo.25658300](https://doi.org/10.5281/zenodo.25658300).

## Requirements

- Python 3.10+ (tested on Anaconda Python with NumPy 2.x)
- `numpy >= 2.0` (scripts use `np.trapezoid`)
- `scipy >= 1.13`
- `matplotlib >= 3.8`

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Script-to-Figure / Table Map

All figure scripts output vector PDFs only.

| Script | Reproduces |
|---|---|
| `make_bic_fig1_extended.py` | **Fig. 1** (`bic_fig1_sequence_and_threshold.pdf`): extended $g_c \in [0.05, 8.0]$ CAP sweep ($L=65$), all four CAP-free BVP root markers, and Higgs threshold crossing ($g_c \approx 4.4647$). |
| `bic_fig5_nocap_exact.py` | **Fig. 2** (`bic_fig5_nocap_exact.pdf`): CAP-free real-line-limit eigenstates ($n=1,2,3$), exponential $L^2$ decay, and regional $\mathcal{A}_{\rm rad}$ cancellation. |
| `verify_bic_convergence_suite.py` | **Fig. 3** (`bic_fig6_cap_bvp_convergence.pdf`) & **Table 1** ($n=1,2,3$ roots, slopes, $\mathrm{FD}_4$ residuals): $\mathcal{O}(\Delta u^2)$ CAP $\to$ BVP convergence (orders $1.98, 2.00$). |
| `make_bic_paper_figures.py` | **Fig. 4** (`bic_fig2_locus_and_universality.pdf`), **Fig. 5** (`bic_fig3_mechanism_schur.pdf`), **Fig. 6** (`bic_fig4_wavefunction_interference.pdf`), & **Table 2** ($g_{c,1}^{\rm CAP}(\epsilon)$ locus and universality). |
| `prove_exact_bic_nocap.py` | **Table 1** ($n=1,2,3$ $\lvert\mathcal{A}_{\rm rad}\rvert$ and $f_r$) & **Table 3** ($n=1,2,3$ core/shoulder/outer breakdown). |
| `prove_bic4_strictly_bound.py` | **Table 1 & Table 3** ($n=4$ row): strictly bound ($\kappa_H = e^\eta > 0$) CAP-free verification across $L \in [60, 150]$. |
| `prove_alpha_bic_nocap.py` | **Sec. 5.1**: coupled 8-state CAP-free verification of the curved-metric BIC ($\alpha^{\ast} = 1.3312151050$, $g_c \equiv 1$, interior slopes, $\lvert\mathcal{A}_{\rm rad}^{(\alpha)}\rvert$, $\mathrm{FD}_4$ residual). |
| `verify_physical_metric_bic.py` | Shared curved-metric solver module (`solve_static_alpha`, `cap_higgs_alpha`, `run_pde_alpha`, `extract_envelope_and_gamma`) imported by `verify_alpha_pde_and_cap.py`. |
| `verify_alpha_pde_and_cap.py` | **Sec. 5.1**: $\mathcal{O}(\Delta u^2)$ convergence of $\alpha^{\rm CAP}(M) \to \alpha^{\ast}$ (order $1.97$) and PDE check directly at $\alpha^{\ast}$ ($M_{\rm PDE}=801, 1201$). |
| `make_fig7_honest.py` | **Fig. 7** (`bic_fig7_physical_metric_pde.pdf`): self-contained, zero-override linear-scale curved-metric CAP curve and real-time nonlinear RK4 PDE ring-downs. |

## Quick Usage

Run any script directly from the repository root (so `verify_alpha_pde_and_cap.py` finds `verify_physical_metric_bic.py`):

```bash
python make_bic_fig1_extended.py
python make_bic_paper_figures.py
python prove_exact_bic_nocap.py
python prove_bic4_strictly_bound.py
python bic_fig5_nocap_exact.py
python verify_bic_convergence_suite.py
python prove_alpha_bic_nocap.py
python verify_alpha_pde_and_cap.py
python make_fig7_honest.py
```

## License

MIT License (see `LICENSE`).
