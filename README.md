# Dual-Basis Reduced-Order Modeling with Strain-Energy-Norm Greedy and Boundary-Clustered Snapshot Curation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25780843.svg)](https://doi.org/10.5281/zenodo.25780843)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)

Open-source 3D Finite Element Method (FEM) and **Dual-Basis Reduced-Order Modeling (Dual-ROM)** simulation suite accompanying the manuscript:

> **"Dual-Basis Reduced-Order Modeling with Strain-Energy-Norm Greedy and Boundary-Clustered Snapshot Curation for Load-Agnostic 3D Structural Stress Reconstruction"**

The repository provides two interactive 3D PyQt6/PyVista validation studios plus an automated headless benchmark generator that reproduces all manuscript and supplementary figures and Excel datasets.

---

## Core Applications & Benchmark Suite

1. **Dual-Basis ROM Studio (Methods II, III, and IV)** — `Dual_Bais_ROM.py`
   - Precomputes the continuous nodal stress basis ($\mathbf{\Phi}_\sigma = \mathcal{L}_\sigma(\mathbf{\Phi})$) offline from a single sparse LU factorization, compressing online 3D Cauchy stress reconstruction to a single BLAS matrix–vector product ($\boldsymbol{\sigma} = \mathbf{\Phi}_\sigma \boldsymbol{\alpha}$).
   - Supports three offline snapshot curation strategies:
     - **Method II (USS):** Uniform Snapshot Sampling + SVD.
     - **Method III (BCSS):** Logarithmic Boundary-Clustered Snapshot Sampling + SVD.
     - **Method IV (Greedy — Proposed):** Exact Strain-Energy-Norm Adaptive Greedy Sampling with twice-applied Modified Gram–Schmidt (MGS) orthonormalization ($\|\mathbf{V}_k^\top \mathbf{V}_k - \mathbf{I}\|_F \le 2.53 \times 10^{-15}$) and priority-ordered basis retention.
2. **Traditional Displacement-Only ROM Studio (Method I Baseline)** — `Traditional_Displacement_ROM_Method_I.py`
   - Conventional Galerkin POD-ROM baseline that projects only the displacement field and performs full element-level strain–displacement differentiation and Gauss-point extrapolation online.
3. **Automated Headless Benchmark & Dataset Generator** — `manuscript_data_generation.py`
   - Reproduces all 3-tier Hexa20 benchmarks (**Light:** `30×4×4` / `480` elems; **Medium:** `50×5×5` / `1,250` elems; **Dense:** `150×6×6` / `5,400` elems / `82,299` DOFs), out-of-span 50-case rank-independence audits across all three boundary conditions (**Cantilever**, **Fixed-Fixed**, **Simply Supported**), Supplementary Material diagnostics (**Figs. S1–S4**, **Tables S1–S2**, including 3D deformed Hexa20 stress contours), and multi-sheet `.xlsx` data exports.

---

## Key Highlights (v2.0.0)

- **Exact Strain-Energy-Norm Greedy Sampling (Method IV):** Eliminates displacement-amplitude bias by normalizing compliance error against exact strain energy ($\eta_E = \sqrt{1 - c_{\mathrm{rom}}/c_{\mathrm{exact}}}$), cutting Dense low-rank worst-case stress errors by **2.8–7.7×** across all boundary conditions while automatically discovering boundary layers without manual tuning.
- **Real-Time 3D Stress Reconstruction:** On the Dense **82,299-DOF** Hexa20 mesh (`r = 40`), Dual-ROM achieves a **1,751.6× cumulative online speedup** (`5.01 ms` vs. `8.78 s` FOM; vs. `57.1×` for Traditional Method I) and breaks even on total offline training cost (`10.01 s` USS, `9.71 s` BCSS, `21.62 s` Greedy) after just **2–3 online queries**.
- **Consistent Quadratic Load Quadrature:** Automatic element-order detection applying consistent `1:4:1` Simpson quadrature for `Hexa20` and `1:1` trapezoidal quadrature for `Hexa8` along transverse line-contact loads.
- **Support-Preserving Singular-Zone Exclusion ($R > 2h$):** Evaluates both full-domain and singular-zone-excluded stress NMAE while keeping clamped/pinned support boundaries fully evaluated.
- **Strict Out-of-Span Verification:** Quantifies numerical rank of $\mathbf{F}_{\mathrm{train}}$ and certifies unseen test loads satisfying $\operatorname{rank}([\mathbf{F}_{\mathrm{train}}, \mathbf{f}_{\mathrm{test}}]) = \operatorname{rank}(\mathbf{F}_{\mathrm{train}}) + 1$.

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/soepyaeaung13579-cyber/Dual-ROM.git
cd Dual-ROM

# 2. Install dependencies (virtual environment recommended)
pip install -r requirements.txt

# 3. Launch the interactive 3D Dual-Basis ROM Studio (Methods II–IV)
python Dual_Bais_ROM.py

# 4. Launch the Traditional Displacement ROM Baseline (Method I)
python Traditional_Displacement_ROM_Method_I.py
```

### Reproducing Manuscript & Supplementary Figures and Excel Datasets

```bash
# Fast verification run (~25 s)
python manuscript_data_generation.py --mode quick

# Full publication benchmark (Light 480, Medium 1,250, Dense 5,400 Hexa20 + Supplementary S1–S4)
python manuscript_data_generation.py --mode full

# Supplementary Material only (Figs. S1–S4 & Tables S1–S2, ~40 s)
python manuscript_data_generation.py --mode supp
```

All generated 300-DPI figures and Excel workbooks (`Manuscript_All_Figure_Data.xlsx`, `Supplementary_Material_Data.xlsx`) are saved to `manuscript_figures/`.

---

## Repository Structure

```text
.
├── Dual_Bais_ROM.py                         # Interactive 3D Dual-Basis ROM Studio (Methods II–IV)
├── Traditional_Displacement_ROM_Method_I.py # Interactive 3D Traditional ROM Baseline (Method I)
├── manuscript_data_generation.py            # Automated headless benchmark & Excel/figure generator
├── requirements.txt                         # Python dependencies
├── CITATION.cff                             # GitHub Citation metadata ("Cite this repository")
├── LICENSE                                  # MIT License
├── .gitignore                               # Excludes generated figures, caches, and .docx files
└── README.md                                # Project documentation
```

---

## Citation

If you use this codebase or methodology in your research, please use GitHub's **"Cite this repository"** button (powered by [CITATION.cff](CITATION.cff)) or cite the following BibTeX entries:

### Journal Article (BibTeX)
```bibtex
@article{aung2026dualbasisrom,
  title   = {Dual-Basis Reduced-Order Modeling with Strain-Energy-Norm Greedy and Boundary-Clustered Snapshot Curation for Load-Agnostic 3D Structural Stress Reconstruction},
  author  = {Aung, Soe Pyae and Thongsri, Jatuporn},
  year    = {2026},
  note    = {Manuscript submitted for publication}
}
```

### Software Repository (BibTeX)
```bibtex
@software{aung2026dualrom_software,
  title     = {Dual-ROM: Open-Source 3D Dual-Basis Reduced-Order Modeling and Strain-Energy-Norm Greedy Simulation Suite},
  author    = {Aung, Soe Pyae and Thongsri, Jatuporn},
  year      = {2026},
  publisher = {Zenodo},
  version   = {2.0.0},
  doi       = {10.5281/zenodo.25780843},
  url       = {https://doi.org/10.5281/zenodo.25780843}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
