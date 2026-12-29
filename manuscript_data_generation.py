"""
Manuscript Data & Figure Generation for Dual-Basis ROM
======================================================
Automated headless benchmark suite that generates all publication-ready
figures (300 DPI PNG, bold Times New Roman, compact journal style) and
exports all underlying figure datasets into a multi-sheet Excel workbook
(`Manuscript_All_Figure_Data.xlsx`).

Mesh Tiers (Hexa20, 14-point Irons rule):
  - Light  :  30 x 4 x 4  (  480 elements)
  - Medium :  50 x 5 x 5  (1,250 elements)
  - Dense  : 150 x 6 x 6  (5,400 elements)

Sampling Strategies Compared:
  - USS    : Uniform Snapshot Sampling
  - BCSS   : Boundary-Clustered Snapshot Sampling
  - Greedy : Exact Strain-Energy-Norm Adaptive Greedy Sampling

Usage:
    python manuscript_data_generation.py --mode quick   # Fast verification (~25s)
    python manuscript_data_generation.py --mode full    # Exact Light/Medium/Dense + Supplementary S1-S4
    python manuscript_data_generation.py --mode supp    # Supplementary Material only (Figs S1-S4 & Tables S1-S2)

Author: CSE Lab
License: MIT
"""


import os
import sys
import gc
import time
import argparse

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle, FancyBboxPatch, FancyArrowPatch, Polygon
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from typing import cast
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.axes3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# Import exact FEM/ROM math routines directly from Dual_Bais_ROM.py (no GUI launched)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from Dual_Bais_ROM import OfflinePreparationStudio


# =========================================================================
# GLOBAL PUBLICATION STYLE: BOLD TIMES NEW ROMAN, COMPACT JOURNAL LAYOUT
# =========================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.weight": "bold",
    "mathtext.fontset": "stix",
    "mathtext.default": "bf",
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.titlesize": 11.5,
    "figure.titleweight": "bold",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

LEGEND_KW = dict(frameon=True, framealpha=0.92, prop={"family": "Times New Roman", "weight": "bold", "size": 8.0})


# =========================================================================
# EXCEL (.XLSX) MULTI-SHEET EXPORTER
# =========================================================================
def save_all_figure_data_xlsx(xlsx_path, sheets_dict):
    """Writes all figure datasets into a cleanly styled multi-sheet Excel workbook."""
    wb = openpyxl.Workbook()
    # Remove default sheet
    wb.remove(wb.active)

    header_font = Font(name="Times New Roman", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Times New Roman", size=10, bold=False, color="000000")
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    zebra_fill = PatternFill(start_color="F2F5F9", end_color="F2F5F9", fill_type="solid")
    thin_side = Side(style="thin", color="D0D7DE")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    for sheet_name, (headers, rows) in sheets_dict.items():
        ws = wb.create_sheet(title=sheet_name[:31])
        ws.freeze_panes = "A2"

        # Header row
        ws.append(headers)
        for col_idx in range(1, len(headers) + 1):
            c = ws.cell(row=1, column=col_idx)
            c.font = header_font
            c.fill = header_fill
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.border = cell_border
        ws.row_dimensions[1].height = 22

        # Data rows
        for r_idx, row_vals in enumerate(rows, start=2):
            ws.append(row_vals)
            use_zebra = (r_idx % 2 == 1)
            for col_idx, val in enumerate(row_vals, start=1):
                c = ws.cell(row=r_idx, column=col_idx)
                c.font = body_font
                if use_zebra:
                    c.fill = zebra_fill
                c.border = cell_border
                if isinstance(val, (int, float, np.integer, np.floating)):
                    c.alignment = Alignment(horizontal="right", vertical="center")
                else:
                    c.alignment = Alignment(horizontal="center", vertical="center")

        # Auto-fit column widths
        for col_idx in range(1, len(headers) + 1):
            col_letter = get_column_letter(col_idx)
            max_len = len(str(headers[col_idx - 1]))
            for r_idx in range(2, min(len(rows) + 2, 200)):
                v = ws.cell(row=r_idx, column=col_idx).value
                if v is not None:
                    max_len = max(max_len, len(str(v)))
            ws.column_dimensions[col_letter].width = min(max(max_len + 3, 10), 28)

    try:
        wb.save(xlsx_path)
        return xlsx_path
    except PermissionError:
        base, ext = os.path.splitext(xlsx_path)
        alt_path = f"{base}_{time.strftime('%Y%m%d_%H%M%S')}{ext}"
        wb.save(alt_path)
        print(f"   [WARNING] '{os.path.basename(xlsx_path)}' is open in Excel; saved instead to '{os.path.basename(alt_path)}'.")
        return alt_path


# =========================================================================
# HEADLESS FEM / DUAL-ROM MATH PROXY
# =========================================================================
class _HeadlessMathProxy:
    """Pure-Python proxy binding OfflinePreparationStudio's FEM/ROM math methods without Qt/QMainWindow."""
    def __getattr__(self, name):
        attr = getattr(OfflinePreparationStudio, name)
        if callable(attr):
            return attr.__get__(self, _HeadlessMathProxy)
        return attr


class HeadlessROMBenchmark:
    """Headless wrapper around OfflinePreparationStudio's exact FEM & Dual-ROM math backend."""

    def __init__(self, Lx=0.5, Ly=0.015, Lz=0.005, E=68e9, nu=0.30, rho=7850.0,
                 nx=50, ny=5, nz=5, element_type="Hexa20", integration="14point"):
        self.app = _HeadlessMathProxy()
        self.app.geometry = {"Lx": Lx, "Ly": Ly, "Lz": Lz}
        self.app.material = {"E": E, "nu": nu, "rho": rho}
        self.app.mesh_params = {"nx": nx, "ny": ny, "nz": nz}
        self.app.settings = {"Integration": integration}
        self.app.element_type = element_type

        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz
        self.nx, self.ny, self.nz = nx, ny, nz
        self.element_type = element_type

        t0 = time.perf_counter()
        self.app.generate_mesh_3d()
        self.coords = self.app.node_coords
        self.conn = self.app.element_connectivity
        self.mesh_info = self.app.mesh_info
        self.num_nodes = self.mesh_info["num_nodes"]
        self.num_elements = self.mesh_info["num_elements"]
        self.nodes_per_elem = self.mesh_info["nodes_per_element"]
        self.num_dof = self.num_nodes * 3

        self._assemble_structured_global_matrices()
        self.assembly_time = time.perf_counter() - t0
        self.bc_cache = {}

    def _assemble_structured_global_matrices(self):
        """Vectorized exact assembly exploiting identical structured hexahedral element geometry."""
        elem0_coords = self.coords[self.conn[0], :]
        Ke0, _, self.D_mat, Be0 = self.app.compute_element_matrices_3d(
            self.element_type, elem0_coords, {}, self.app.settings
        )
        num_gp = Be0.shape[0] // 6
        dof_e = self.nodes_per_elem * 3

        loc_all = (np.repeat(self.conn, 3, axis=1) * 3 + np.tile([0, 1, 2], self.nodes_per_elem)).astype(np.int32)

        # Assemble K_global
        r_idx = np.repeat(loc_all, dof_e, axis=1).ravel()
        c_idx = np.tile(loc_all, (1, dof_e)).ravel()
        v_k = np.tile(Ke0.ravel(), self.num_elements)
        self.K_global = sp.coo_matrix((v_k, (r_idx, c_idx)), shape=(self.num_dof, self.num_dof)).tocsc()
        del r_idx, c_idx, v_k

        # Assemble B_global
        b_rows_per_elem = 6 * num_gp
        elem_offsets = (np.arange(self.num_elements, dtype=np.int32) * b_rows_per_elem)[:, None]
        local_rows = np.arange(b_rows_per_elem, dtype=np.int32)[None, :]
        B_row_mat = elem_offsets + local_rows

        Br = np.repeat(B_row_mat, dof_e, axis=1).ravel()
        Bc = np.tile(loc_all, (1, b_rows_per_elem)).ravel()
        Bv = np.tile(Be0.ravel(), self.num_elements)
        self.B_global = sp.coo_matrix(
            (Bv, (Br, Bc)), shape=(self.num_elements * b_rows_per_elem, self.num_dof)
        ).tocsc()
        del Br, Bc, Bv, loc_all, B_row_mat

        # Pre-build global Gauss-to-node stress extrapolation operator
        E_mat = self.app.Get_Emat_3D_Full(elem0_coords, self.element_type, num_gp)
        row_e = np.repeat(self.conn, num_gp, axis=1).ravel()
        gp_ids = np.arange(self.num_elements)[:, None] * num_gp + np.arange(num_gp)[None, :]
        col_e = np.repeat(gp_ids[:, None, :], self.nodes_per_elem, axis=1).ravel()
        val_e = np.repeat(E_mat[None, :, :], self.num_elements, axis=0).ravel()
        self.E_global = sp.csr_matrix((val_e, (row_e, col_e)), shape=(self.num_nodes, self.num_elements * num_gp))
        node_weights = np.asarray(self.E_global.dot(np.ones(self.num_elements * num_gp))).ravel()
        node_weights[node_weights == 0.0] = 1.0
        self.inv_node_weights = 1.0 / node_weights

        self.app.K_global = self.K_global
        self.app.B_global = self.B_global
        self.app.D_mat = self.D_mat

    def setup_bc(self, beam_type):
        """Partitions K_global for the given BC and pre-factorizes K_reduced once."""
        if beam_type in self.bc_cache:
            return self.bc_cache[beam_type]
        K_red, _, fixed_dofs, free_dofs = self.app.boundary_conditions(
            self.K_global, np.zeros(self.num_dof), self.coords, beam_type
        )
        K_red_csc = K_red.tocsc()
        solve_exact = spla.factorized(K_red_csc)
        free_dof_map = -np.ones(self.num_dof, dtype=np.int32)
        free_dof_map[free_dofs] = np.arange(len(free_dofs), dtype=np.int32)
        bc_data = {
            "beam_type": beam_type,
            "K_red_csc": K_red_csc,
            "K_red_csr": K_red.tocsr(),
            "fixed_dofs": fixed_dofs,
            "free_dofs": free_dofs,
            "free_dof_map": free_dof_map,
            "solve_exact": solve_exact,
        }
        self.bc_cache[beam_type] = bc_data
        return bc_data

    def assemble_load_red(self, x_pos, P_val, bc_data):
        """Assembles the consistent 1:4:1 (Hexa20) / 1:1 (Hexa8) reduced load vector."""
        t_loads = self.app.define_loads_at_pos(x_pos, P_val)
        F_full = np.zeros(self.num_dof, dtype=np.float64)
        p_nodes = t_loads["point_nodes"]
        p_vals = t_loads["point_load_values"]
        for j in range(len(p_nodes)):
            nid = int(p_nodes[j])
            F_full[nid * 3 : nid * 3 + 3] += p_vals[:, j]
        return F_full[bc_data["free_dofs"]], t_loads

    def recover_stress_exact(self, u_free, bc_data, use_cached_E=True):
        """Recovers continuous nodal 3D stress tensor via Gauss-point least-squares extrapolation."""
        U_full = np.zeros(self.num_dof, dtype=np.float64)
        U_full[bc_data["free_dofs"]] = u_free
        if use_cached_E:
            eps_all = self.B_global.dot(U_full).reshape(-1, 6).T
            sig_g = self.D_mat @ eps_all
            nodal_sum = self.E_global.dot(sig_g.T)
            return nodal_sum * self.inv_node_weights[:, np.newaxis]
        Sigma, _ = self.app.PostProcess_Stress_3Dsparse(
            self.B_global, self.D_mat, U_full, self.coords, self.conn, self.element_type
        )
        return Sigma

    def compute_singular_exclusion_mask(self, x_pos, temp_loads):
        """Support-preserving 2-element-layer elliptical exclusion mask around the top-surface line load."""
        h_x = self.Lx / float(self.nx)
        h_z = self.Lz / float(self.nz)
        X_nodes = self.coords[:, 0]
        Z_nodes = self.coords[:, 2]
        z_load = np.max(Z_nodes)
        x_min_dom, x_max_dom = np.min(X_nodes), np.max(X_nodes)

        loaded_ids = temp_loads.get("point_nodes", np.array([], dtype=int))
        if len(loaded_ids) > 0:
            loaded_X = np.unique(X_nodes[loaded_ids])
            min_dx = np.min(np.abs(X_nodes[:, None] - loaded_X[None, :]), axis=1)
            dist_to_support = min(np.min(loaded_X - x_min_dom), np.min(x_max_dom - loaded_X))
        else:
            min_dx = np.abs(X_nodes - x_pos)
            dist_to_support = min(abs(x_pos - x_min_dom), abs(x_max_dom - x_pos))

        r_excl_x = min(2.0 * h_x, max(0.45 * dist_to_support, 0.5 * h_x)) if dist_to_support > 1e-9 else 0.5 * h_x
        r_excl_z = min(2.0 * h_z, 0.60 * self.Lz)
        norm_dist_sq = (min_dx / max(r_excl_x, 1e-12)) ** 2 + ((Z_nodes - z_load) / max(r_excl_z, 1e-12)) ** 2
        mask = norm_dist_sq > 1.0
        if not np.any(mask):
            mask = np.ones(len(X_nodes), dtype=bool)
        return mask

    def train_rom(self, bc_data, method="BCSS", num_snapshots=40, rank=None, P_train=-10.0):
        """Trains Dual-Basis ROM with USS, BCSS, or Exact Strain-Energy-Norm Greedy sampling."""
        beam_type = bc_data["beam_type"]
        K_red_csc = bc_data["K_red_csc"]
        solve_exact = bc_data["solve_exact"]
        num_free = len(bc_data["free_dofs"])
        method_u = method.upper()

        greedy_hist = None
        if method_u == "GREEDY":
            x_planes = np.linspace(0.0, self.Lx, self.nx + 1)
            cand_x, F_cols = [], []
            for xc in x_planes:
                f_r, _ = self.assemble_load_red(xc, P_train, bc_data)
                if np.linalg.norm(f_r) > 1e-12:
                    cand_x.append(float(xc))
                    F_cols.append(f_r)
            cand_x = np.array(cand_x)
            M = len(cand_x)
            n_snap = min(num_snapshots, M)
            F_cand = sp.csc_matrix(np.column_stack(F_cols))

            c_exact = np.zeros(M)
            U_cache = {}
            for j in range(M):
                fj = F_cols[j]
                uj = solve_exact(fj)
                U_cache[j] = uj
                c_exact[j] = max(float(np.dot(fj, uj)), 1e-30)

            sel_idx, sel_x, greedy_hist = [], [], []
            V_list, W_list = [], []
            S_mat = np.zeros((num_free, n_snap))
            F_train = np.zeros((num_free, n_snap))

            seed_idx = int(np.argmax(c_exact))
            for k in range(n_snap):
                if k == 0:
                    nxt = seed_idx
                    max_eta = 1.0
                else:
                    V = np.column_stack(V_list)
                    W = np.column_stack(W_list)
                    K_r = V.T @ W
                    F_r = (F_cand.T @ V).T
                    A = np.linalg.solve(K_r, F_r)
                    c_rom = np.sum(F_r * A, axis=0)
                    eta = np.sqrt(np.maximum(1.0 - c_rom / c_exact, 0.0))
                    eta[sel_idx] = -1.0
                    nxt = int(np.argmax(eta))
                    max_eta = float(eta[nxt])
                sel_idx.append(nxt)
                sel_x.append(cand_x[nxt])
                greedy_hist.append(max_eta)
                F_train[:, k] = F_cols[nxt]
                u_sel = U_cache[nxt]
                S_mat[:, k] = u_sel

                u_orth = u_sel.copy()
                if V_list:
                    V_cur = np.column_stack(V_list)
                    for _ in range(2):
                        u_orth -= V_cur @ (V_cur.T @ u_orth)
                nrm = np.linalg.norm(u_orth)
                if nrm > 1e-13 * max(np.linalg.norm(u_sel), 1e-30):
                    v_new = u_orth / nrm
                    V_list.append(v_new)
                    W_list.append(K_red_csc.dot(v_new))

            x_train = np.array(sel_x)
            Phi_full = np.column_stack(V_list)
            e_nrms = np.sqrt(np.maximum(np.abs(np.sum(F_train * S_mat, axis=0)), 1e-30))
            _, S_vals, _ = np.linalg.svd(S_mat / e_nrms[None, :], full_matrices=False)
            S_vals = S_vals[:Phi_full.shape[1]]
            greedy_hist = np.array(greedy_hist)
            del U_cache, F_cols
        else:
            if method_u == "BCSS":
                if "fixed" in beam_type.lower() or "simply" in beam_type.lower():
                    edge_n = max(3, num_snapshots // 4)
                    bulk_n = max(1, num_snapshots - 2 * edge_n)
                    left_e = np.geomspace(0.0005, 0.15, edge_n)
                    right_e = 1.0 - np.geomspace(0.0005, 0.15, edge_n)[::-1]
                    bulk = np.linspace(0.18, 0.82, bulk_n)
                    x_norm = np.sort(np.unique(np.concatenate((left_e, bulk, right_e))))
                else:
                    edge_n = max(6, num_snapshots // 2)
                    bulk_n = max(1, num_snapshots - edge_n)
                    left_e = np.geomspace(0.0005, 0.15, edge_n)
                    bulk = np.linspace(0.18, 0.99, bulk_n)
                    x_norm = np.sort(np.unique(np.concatenate((left_e, bulk))))
            else:
                # Exact match to Dual_Bais_ROM.py (_build_snapshot_positions)
                x_norm = np.linspace(0.0, 1.0, num_snapshots)

            if len(x_norm) > num_snapshots:
                x_norm = x_norm[np.round(np.linspace(0, len(x_norm) - 1, num_snapshots)).astype(int)]
            elif len(x_norm) < num_snapshots:
                x_norm = np.sort(np.unique(np.concatenate((x_norm, np.linspace(0.0, 1.0, num_snapshots)))))[:num_snapshots]
            x_train = x_norm * self.Lx
            n_snap = len(x_train)

            S_mat = np.zeros((num_free, n_snap))
            F_train = np.zeros((num_free, n_snap))
            for i, xp in enumerate(x_train):
                f_r, _ = self.assemble_load_red(xp, P_train, bc_data)
                F_train[:, i] = f_r
                S_mat[:, i] = solve_exact(f_r)

            Phi_full, S_vals, _ = np.linalg.svd(S_mat, full_matrices=False)
            # Exclude zero-energy fixed-support modes so K_rom remains strictly SPD (matches GUI SVD truncation)
            valid_modes = int(np.sum(S_vals > 1e-12 * max(S_vals[0], 1e-30)))
            Phi_full = Phi_full[:, :valid_modes]
            S_vals = S_vals[:valid_modes]

        # Compute orthonormal basis Q_F and numerical rank of F_train
        U_F, S_F, _ = np.linalg.svd(F_train, full_matrices=False)
        tol_F = max(F_train.shape) * np.finfo(float).eps * (S_F[0] if len(S_F) > 0 else 1.0)
        rank_F = int(np.sum(S_F > max(tol_F, 1e-10 * (S_F[0] if len(S_F) > 0 else 1.0))))
        Q_F = U_F[:, :rank_F]

        cum_energy = np.cumsum(S_vals ** 2) / max(np.sum(S_vals ** 2), 1e-30) * 100.0
        res_var = np.maximum(100.0 - cum_energy, 1e-12)

        r_use = Phi_full.shape[1] if rank is None else min(rank, Phi_full.shape[1])
        Phi = Phi_full[:, :r_use]
        K_rom = Phi.T @ (K_red_csc @ Phi)

        Psi = np.zeros((self.num_nodes * 6, r_use), dtype=np.float64)
        for m in range(r_use):
            Sigma_m = self.recover_stress_exact(Phi[:, m], bc_data)
            Psi[:, m] = Sigma_m.ravel()

        return {
            "method": method_u,
            "x_train": x_train,
            "Phi_full": Phi_full,
            "S_vals": S_vals,
            "cum_energy": cum_energy,
            "res_var": res_var,
            "Phi": Phi,
            "K_rom": K_rom,
            "Psi": Psi,
            "rank": r_use,
            "rank_F_train": rank_F,
            "Q_F_train": Q_F,
            "greedy_hist": greedy_hist,
        }

    def rebuild_rom_at_rank(self, rom, bc_data, new_rank):
        """Re-truncates an already trained ROM to rank r and rebuilds K_rom & Psi."""
        r_use = min(new_rank, rom["Phi_full"].shape[1])
        Phi = rom["Phi_full"][:, :r_use]
        K_rom = Phi.T @ (bc_data["K_red_csc"] @ Phi)
        if r_use <= rom["Psi"].shape[1]:
            Psi = rom["Psi"][:, :r_use]
        else:
            Psi = np.zeros((self.num_nodes * 6, r_use), dtype=np.float64)
            for m in range(r_use):
                Psi[:, m] = self.recover_stress_exact(Phi[:, m], bc_data).ravel()
        out = dict(rom)
        out.update({"Phi": Phi, "K_rom": K_rom, "Psi": Psi, "rank": r_use})
        return out

    def evaluate_single_load(self, rom, bc_data, x_pos, P_val=-10.0, comp_idx=0, fem_cache=None):
        """Evaluates FEM vs Dual-ROM across all 3 stress error metrics (Full & Singular-Excluded R>2h)."""
        if fem_cache is not None:
            f_red, t_loads, u_fem, Sigma_fem, mask = fem_cache
        else:
            f_red, t_loads = self.assemble_load_red(x_pos, P_val, bc_data)
            u_fem = bc_data["solve_exact"](f_red)
            Sigma_fem = self.recover_stress_exact(u_fem, bc_data)
            mask = self.compute_singular_exclusion_mask(x_pos, t_loads)
        f_norm = np.linalg.norm(f_red)

        Q_F = rom["Q_F_train"]
        proj = Q_F @ (Q_F.T @ f_red)
        span_res = np.linalg.norm(f_red - proj) / max(f_norm, 1e-30)
        is_out_of_span = span_res > 1e-5

        alpha = np.linalg.solve(rom["K_rom"], rom["Phi"].T @ f_red)
        u_rom = rom["Phi"] @ alpha
        Sigma_rom = (rom["Psi"] @ alpha).reshape((-1, 6))

        disp_err = np.linalg.norm(u_fem - u_rom) / max(np.linalg.norm(u_fem), 1e-12) * 100.0

        # Error Type 1: Stress Frobenius Error (Full vs. Singular-Excluded R>2h)
        fem_frob_norm = max(np.linalg.norm(Sigma_fem), 1e-12)
        frob_err = np.linalg.norm(Sigma_fem - Sigma_rom) / fem_frob_norm * 100.0
        frob_err_excl = np.linalg.norm(Sigma_fem[mask] - Sigma_rom[mask]) / fem_frob_norm * 100.0

        # Error Type 2: Global Tensor Stress NMAE (Full vs. Singular-Excluded R>2h)
        abs_err_all = np.abs(Sigma_fem - Sigma_rom)
        fem_peak_all = max(np.max(np.abs(Sigma_fem)), 1e-12)
        nmae_global = np.max(abs_err_all) / fem_peak_all * 100.0
        nmae_global_excl = np.max(abs_err_all[mask]) / fem_peak_all * 100.0

        # Error Type 3: Bending Stress Sigma_xx NMAE (Full vs. Singular-Excluded R>2h)
        abs_err_c = np.abs(Sigma_fem[:, comp_idx] - Sigma_rom[:, comp_idx])
        fem_peak_c = max(np.max(np.abs(Sigma_fem[:, comp_idx])), 1e-12)
        nmae_full = np.max(abs_err_c) / fem_peak_c * 100.0
        nmae_excl = np.max(abs_err_c[mask]) / fem_peak_c * 100.0

        return {
            "x_mm": x_pos * 1000.0,
            "x_norm": x_pos / self.Lx,
            "is_out_of_span": is_out_of_span,
            "span_res": span_res,
            "rank_F_train": rom["rank_F_train"],
            "disp_err": disp_err,
            "frob_err": frob_err,
            "frob_err_excl": frob_err_excl,
            "nmae_global": nmae_global,
            "nmae_global_excl": nmae_global_excl,
            "nmae_full": nmae_full,
            "nmae_excl": nmae_excl,
        }

    def generate_unseen_fullspan_positions(self, num_test=50):
        """Generates N unseen test load positions spanning the ENTIRE beam [0.01L, 0.99L],
        including both near-support boundary layers and interior span, at sub-element offsets
        so every method (USS, BCSS, Greedy) is evaluated fairly on the exact same load set
        while per-method out-of-span rank ([F_train, f_test] = rank + 1) is verified independently.
        """
        x_grid = np.linspace(0.0, self.Lx, self.nx + 1)
        # Sub-element interior offsets (never coinciding with primary element nodes or fixed boundaries)
        cands = []
        for frac in (0.37, 0.63, 0.23, 0.77, 0.51):
            cands.extend((x_grid[:-1] + frac * (x_grid[1:] - x_grid[:-1])).tolist())
        cands = np.array(sorted(np.unique(np.round(cands, 9))))
        cands = cands[(cands >= 0.008 * self.Lx) & (cands <= 0.992 * self.Lx)]
        if len(cands) >= num_test:
            idx = np.round(np.linspace(0, len(cands) - 1, num_test)).astype(int)
            return np.sort(cands[idx])
        return np.linspace(0.01 * self.Lx, 0.99 * self.Lx, num_test)


# =========================================================================
# 3D BAR PLOT GENERATOR FOR FIG. 7 (X=MESH, Y=METHOD@POS, Z=ERROR: FULL vs EXCL)
# =========================================================================
def plot_fig7_3d_error_bars(ff_results, mesh_labels, methods, out_path, suptitle="3D Mesh & Sampling Error (Fixed-Fixed)"):
    """Generates publication-ready 3-panel 3D bar plot:
      X = Mesh Density (Light, Medium, Dense)
      Y = Method @ Position (Greedy Mid/Clamp, BCSS Mid/Clamp, USS Mid/Clamp)
      Z = Error (%) — paired 3D stand bars: With Singular (Full) vs Without Singular (R>2h)
      Panels = 3 Error Types: (a) Frobenius Error, (b) Global NMAE, (c) Sigma_xx NMAE
    """
    error_specs = [
        ("(a) Frobenius Error", "frob_err", "frob_err_excl"),
        ("(b) Global NMAE", "nmae_global", "nmae_global_excl"),
        (r"(c) $\sigma_{xx}$ NMAE", "nmae_full", "nmae_excl"),
    ]

    # Ordered front (y=0) to back (y=5) so tall USS (Clamp) sits at back with zero occlusion
    y_specs = [
        ("Greedy", "mid",  "Greedy (Mid)"),
        ("Greedy", "near", "Greedy (Clamp)"),
        ("BCSS",   "mid",  "BCSS (Mid)"),
        ("BCSS",   "near", "BCSS (Clamp)"),
        ("USS",    "mid",  "USS (Mid)"),
        ("USS",    "near", "USS (Clamp)"),
    ]

    fig = plt.figure(figsize=(17.2, 5.8))
    col_full = "#c0392b"   # Crimson: With Singular
    col_excl = "#27ae60"   # Emerald: Without Singular (R > 2h)

    n_x = len(mesh_labels)
    n_y = len(y_specs)
    dx, dy = 0.27, 0.42

    for p_idx, (panel_title, k_full, k_excl) in enumerate(error_specs, start=1):
        ax = fig.add_subplot(1, 3, p_idx, projection="3d")

        z_vals_all = []
        for ix, m_lbl in enumerate(mesh_labels):
            for iy, (meth, lkey, _) in enumerate(y_specs):
                rec = ff_results[m_lbl][meth][lkey]
                zf = float(rec[k_full])
                ze = float(rec[k_excl])
                z_vals_all.extend([zf, ze])

                # Left bar: With Singular (Full)
                ax.bar3d(
                    ix - 0.29, iy - dy / 2.0, 0.0, dx, dy, zf,
                    color=col_full, alpha=0.90, edgecolor="#1c1c1c", linewidth=0.40, shade=True
                )
                # Right bar: Without Singular (R > 2h)
                ax.bar3d(
                    ix + 0.02, iy - dy / 2.0, 0.0, dx, dy, ze,
                    color=col_excl, alpha=0.92, edgecolor="#1c1c1c", linewidth=0.40, shade=True
                )

        z_max = max(max(z_vals_all) * 1.15, 0.5)
        ax.set_zlim(0.0, z_max)

        # Compact bold ticks & labels
        ax.set_xticks(np.arange(n_x))
        ax.set_xticklabels(mesh_labels, fontweight="bold", fontsize=8.5)
        ax.set_yticks(np.arange(n_y))
        ax.set_yticklabels([s[2] for s in y_specs], fontweight="bold", fontsize=7.6, va="center", ha="left")
        ax.tick_params(axis="y", pad=1)
        ax.tick_params(axis="z", labelsize=8.0, pad=2)

        ax.set_xlabel("Mesh", labelpad=8, fontweight="bold", fontsize=9.5)
        ax.set_ylabel("Method @ Pos.", labelpad=18, fontweight="bold", fontsize=9.5)
        ax.set_zlabel("Error (%)", labelpad=5, fontweight="bold", fontsize=9.5)
        ax.set_title(panel_title, pad=8, fontweight="bold", fontsize=10.5)

        for axis_obj in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis_obj.pane.set_facecolor((0.97, 0.97, 0.98, 1.0))
            axis_obj.pane.set_edgecolor((0.78, 0.78, 0.82, 1.0))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.view_init(elev=23, azim=-46)
        ax.set_box_aspect((1.0, 1.55, 0.90), zoom=0.82)

    legend_handles = [
        Patch(facecolor=col_full, edgecolor="#1c1c1c", linewidth=0.6, label="With Singular"),
        Patch(facecolor=col_excl, edgecolor="#1c1c1c", linewidth=0.6, label="Without Singular (R>2h)"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=2,
        bbox_to_anchor=(0.5, 0.93), **LEGEND_KW
    )
    fig.suptitle(suptitle, y=0.985, fontweight="bold", fontsize=11.5)
    fig.subplots_adjust(left=0.00, right=0.91, bottom=0.04, top=0.80, wspace=0.10)
    fig.savefig(out_path, dpi=300, bbox_inches=None)
    plt.close(fig)


# =========================================================================
# SUPPLEMENTARY MATERIAL BENCHMARKS: FIGS. S1-S4 & TABLES S1-S2
# (14 pt Bold Times New Roman, Row-by-Row Layouts + 3D Hexa20 Stress Contour)
# =========================================================================
def run_supplementary_benchmarks(
    out_dir="manuscript_figures",
    bm_light=None,
    bm_med=None,
    bm_dense=None,
    t_fom_online=8.7753,
    t_rom_online=0.00501,
    excel_sheets=None,
):
    """Generates all Supplementary Material figures (Figs. S1-S4) in large
    14 pt bold Times New Roman style and populates Tables S1-S2 & figure data
    into excel_sheets (and Supplementary_Material_Data.xlsx when standalone).
    """
    os.makedirs(out_dir, exist_ok=True)
    standalone = (excel_sheets is None)
    if excel_sheets is None:
        excel_sheets = {}

    if bm_light is None:
        bm_light = HeadlessROMBenchmark(nx=30, ny=4, nz=4)
    if bm_med is None:
        bm_med = HeadlessROMBenchmark(nx=50, ny=5, nz=5)
    if bm_dense is None:
        bm_dense = HeadlessROMBenchmark(nx=150, ny=6, nz=6)

    supp_rc = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.weight": "bold",
        "mathtext.fontset": "stix",
        "mathtext.default": "bf",
        "font.size": 14.0,
        "axes.titlesize": 14.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 14.0,
        "axes.labelweight": "bold",
        "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5,
        "legend.fontsize": 12.5,
        "figure.titlesize": 15.0,
        "figure.titleweight": "bold",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
    supp_leg_kw = dict(
        frameon=True,
        framealpha=0.95,
        prop={"family": "Times New Roman", "weight": "bold", "size": 12.5},
    )

    with plt.rc_context(supp_rc):
        # -----------------------------------------------------------------
        # S1: SPARSE LU GREEDY TRACE (Table S1 & Fig. S1)
        # -----------------------------------------------------------------
        print("\n[S1/4] Generating Table S1 & Fig. S1 (Sparse LU Greedy Trace)...")
        bc_l = bm_light.setup_bc("Cantilever")
        K_red = bc_l["K_red_csc"]
        solve_exact = bc_l["solve_exact"]

        x_planes = np.linspace(0.0, bm_light.Lx, bm_light.nx + 1)
        cand_x, F_cols = [], []
        for xc in x_planes:
            f_r, _ = bm_light.assemble_load_red(xc, -10.0, bc_l)
            if np.linalg.norm(f_r) > 1e-12:
                cand_x.append(xc)
                F_cols.append(f_r)
        cand_x = np.array(cand_x)
        F_cand = np.column_stack(F_cols)
        M = len(cand_x)

        U_cand = np.zeros_like(F_cand)
        for j in range(M):
            U_cand[:, j] = solve_exact(F_cand[:, j])
        c_exact = np.einsum("ij,ij->j", F_cand, U_cand)

        n_trace = min(12, M)
        selected, V_cols, KV_cols = [], [], []
        s1_trace_rows = []
        eta_curves = {}

        idx0 = int(np.argmax(c_exact))
        u0 = U_cand[:, idx0]
        v0 = u0 / np.linalg.norm(u0)
        selected.append(idx0)
        V_cols.append(v0)
        KV_cols.append(K_red @ v0)

        for k in range(1, n_trace + 1):
            V_k = np.column_stack(V_cols)
            KV_k = np.column_stack(KV_cols)
            K_rk = V_k.T @ KV_k
            F_rk = V_k.T @ F_cand
            alpha_k = np.linalg.solve(K_rk, F_rk)
            c_rom_k = np.einsum("ij,ij->j", F_rk, alpha_k)
            eta_k = np.sqrt(np.maximum(0.0, 1.0 - c_rom_k / np.maximum(c_exact, 1e-30))) * 100.0
            eta_masked = eta_k.copy()
            eta_masked[selected] = -1.0

            if k in (1, 2, 4, 8, 12):
                eta_curves[k] = eta_k.copy()

            orth_loss = float(np.linalg.norm(V_k.T @ V_k - np.eye(k), ord="fro"))
            max_after = float(np.max(eta_masked)) if len(selected) < M else 0.0
            if k == 1:
                picked_eta = 100.0
                mgs_ratio = 1.0
                picked_idx = idx0
            s1_trace_rows.append([
                k,
                round(cand_x[picked_idx] * 1000.0, 2),
                round(cand_x[picked_idx] / bm_light.Lx, 4),
                float(c_exact[picked_idx]),
                float(c_rom_k[picked_idx]),
                round(picked_eta, 4),
                round(max_after, 4),
                float(mgs_ratio),
                float(orth_loss),
            ])

            if k < n_trace:
                nxt = int(np.argmax(eta_masked))
                picked_eta = float(eta_k[nxt])
                picked_idx = nxt
                u_new = U_cand[:, nxt].copy()
                u_norm = np.linalg.norm(u_new)
                for _ in range(2):
                    for v_prev in V_cols:
                        u_new -= np.dot(v_prev, u_new) * v_prev
                perp_norm = np.linalg.norm(u_new)
                mgs_ratio = float(perp_norm / max(u_norm, 1e-30))
                v_new = u_new / max(perp_norm, 1e-30)
                selected.append(nxt)
                V_cols.append(v_new)
                KV_cols.append(K_red @ v_new)

        excel_sheets["TableS1_Greedy_LU_Trace"] = (
            ["Iter_k", "x_mm", "x_over_L", "c_exact_J", "c_rom_after_J",
             "Picked_eta_E_pct", "Max_eta_E_After_pct", "MGS_Innovation_Ratio", "Orth_Loss_Frob"],
            s1_trace_rows,
        )
        s1_evol_rows = []
        for j in range(M):
            s1_evol_rows.append([
                j + 1, round(cand_x[j] * 1000.0, 2), round(cand_x[j] / bm_light.Lx, 4),
                float(c_exact[j]),
                round(float(eta_curves[1][j]), 4), round(float(eta_curves[2][j]), 4),
                round(float(eta_curves[4][j]), 4), round(float(eta_curves[8][j]), 4),
                round(float(eta_curves[12][j]), 4),
            ])
        excel_sheets["FigS1_Energy_Evolution"] = (
            ["Plane_Idx", "x_mm", "x_over_L", "c_exact_J",
             "eta_k1_pct", "eta_k2_pct", "eta_k4_pct", "eta_k8_pct", "eta_k12_pct"],
            s1_evol_rows,
        )

        # Plot Fig. S1 (2 rows x 1 col, 14 pt bold TNR)
        x_norm = cand_x / bm_light.Lx
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 9.6))
        for kk, col, ls, mk, lbl in [
            (1,  "#C0392B", "-",  "o", "k = 1 (Seed)"),
            (2,  "#D35400", "--", "s", "k = 2"),
            (4,  "#2980B9", "-.", "^", "k = 4"),
            (8,  "#8E44AD", ":",  "d", "k = 8"),
            (12, "#1E8449", "-",  "v", "k = 12"),
        ]:
            ax1.plot(x_norm, eta_curves[kk], linestyle=ls, marker=mk, color=col, lw=2.3, ms=5.5, label=lbl)
        ax1.set_xlabel("Candidate Plane Position, x / L")
        ax1.set_ylabel(r"Relative Energy Error $\eta_E$ (%)")
        ax1.set_title("(a) Span-Wide Strain-Energy Error Decay Across Greedy Iterations", pad=8)
        ax1.set_xlim(0.0, 1.03)
        ax1.set_ylim(-4.0, 108.0)
        ax1.grid(True, ls="--", alpha=0.35)
        ax1.legend(loc="upper right", ncol=2, **supp_leg_kw)

        ks_arr = np.array([r[0] for r in s1_trace_rows])
        max_after_arr = np.maximum(np.array([r[6] for r in s1_trace_rows]), 1e-6)
        orth_loss_arr = np.maximum(np.array([r[8] for r in s1_trace_rows]), 1e-16)
        l_a = ax2.semilogy(ks_arr, max_after_arr, "-o", color="#1E8449", lw=2.5, ms=7.0,
                           label=r"Worst-Case $\max\,\eta_E$ After (%)")
        ax2_r = ax2.twinx()
        l_b = ax2_r.semilogy(ks_arr, orth_loss_arr, "--s", color="#1F4E78", lw=2.3, ms=6.5,
                             label=r"MGS Loss $||\mathbf{V}_k^{\top}\mathbf{V}_k - \mathbf{I}||_F$")
        ax2_r.set_ylim(1e-16, 1e-12)
        ax2.set_xlabel("Greedy Iteration k")
        ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax2.set_ylabel(r"Worst-Case $\max\,\eta_E$ (%)", color="#1E8449")
        ax2_r.set_ylabel(r"Orthogonality Loss $||\mathbf{V}_k^{\top}\mathbf{V}_k - \mathbf{I}||_F$", color="#1F4E78")
        ax2.tick_params(axis="y", colors="#1E8449", labelsize=12.5)
        ax2_r.tick_params(axis="y", colors="#1F4E78", labelsize=12.5)
        ax2.set_title("(b) Worst-Case Error Convergence & Twice-Applied MGS Stability", pad=8)
        ax2.grid(True, which="both", ls="--", alpha=0.35)
        ax2.legend(l_a + l_b, [l_a[0].get_label(), l_b[0].get_label()], loc="center right", **supp_leg_kw)
        fig.tight_layout(h_pad=2.4)
        fig.savefig(os.path.join(out_dir, "FigS1_Greedy_LU_Iteration_Trace.png"))
        plt.close(fig)

        # -----------------------------------------------------------------
        # S2: FIRST 3 PRECOMPUTED STRESS BASIS MODES (Fig. S2, 3x3)
        # -----------------------------------------------------------------
        print("[S2/4] Generating Fig. S2 (Precomputed Stress Basis Modes: USS vs BCSS vs Greedy)...")
        rom_uss_l = bm_light.train_rom(bc_l, method="USS", num_snapshots=20)
        rom_bcss_l = bm_light.train_rom(bc_l, method="BCSS", num_snapshots=20)
        rom_grd_l = bm_light.train_rom(bc_l, method="Greedy", num_snapshots=20)

        coords_l = bm_light.coords
        y_mid = 0.5 * bm_light.Ly
        y_tol = 0.05 * (bm_light.Ly / bm_light.ny)
        mid_mask = np.abs(coords_l[:, 1] - y_mid) <= y_tol
        x_mid_mm = coords_l[mid_mask, 0] * 1000.0
        z_mid_mm = coords_l[mid_mask, 2] * 1000.0
        top_mask = mid_mask & (np.abs(coords_l[:, 2] - bm_light.Lz) <= 1e-6)
        top_ids = np.where(top_mask)[0][np.argsort(coords_l[top_mask, 0])]

        mode_specs = [
            ("Method II (USS)", rom_uss_l),
            ("Method III (BCSS)", rom_bcss_l),
            ("Method IV (Greedy)", rom_grd_l),
        ]
        s2_prof_cols = {}
        fig, axes = plt.subplots(3, 3, figsize=(15.2, 9.6), sharex=True, sharey=True)
        for row_i, (m_label, rom_obj) in enumerate(mode_specs):
            for col_j in range(3):
                ax = axes[row_i, col_j]
                sig_m = rom_obj["Psi"][:, col_j].reshape((-1, 6))[:, 0]
                peak = max(np.max(np.abs(sig_m[mid_mask])), 1e-30)
                sig_norm = sig_m / peak
                if sig_norm[top_ids[np.argmax(np.abs(sig_norm[top_ids]))]] < 0:
                    sig_norm = -sig_norm
                s2_prof_cols[f"{m_label}_M{col_j+1}"] = sig_norm[top_ids]

                tcf = ax.tricontourf(
                    x_mid_mm, z_mid_mm, sig_norm[mid_mask],
                    levels=np.linspace(-1.0, 1.0, 21), cmap="RdBu_r", extend="both"
                )
                ax.plot([0, 500, 500, 0, 0], [0, 0, 5, 5, 0], "-", color="#1C1C1C", lw=1.1)
                ax.plot([0, 0], [0, 5], "-", color="#000000", lw=3.6)
                ax.set_title(f"{m_label} — Mode {col_j + 1}", fontsize=14.0, pad=8)
                if row_i == 2:
                    ax.set_xlabel("Beam Span x (mm)", fontsize=14.0)
                if col_j == 0:
                    ax.set_ylabel("z (mm)", fontsize=14.0)
                ax.set_xlim(0, 500)
                ax.set_ylim(0, 5)
                ax.set_yticks([0, 2.5, 5.0])
                ax.tick_params(labelsize=12.0)

        cbar_ax = fig.add_axes([0.922, 0.12, 0.018, 0.76])
        cb = fig.colorbar(tcf, cax=cbar_ax, ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
        cb.set_label(r"Normalized Modal Bending Stress $\hat{\sigma}_{xx}$", fontsize=14.0, fontweight="bold")
        cb.ax.tick_params(labelsize=12.5)
        fig.suptitle(r"First Three Precomputed Stress Basis Modes ($\mathbf{\Phi}_{\sigma}$): Row-by-Row Comparison",
                     y=0.975, fontsize=15.5)
        fig.subplots_adjust(left=0.058, right=0.900, bottom=0.088, top=0.892, wspace=0.14, hspace=0.44)
        fig.savefig(os.path.join(out_dir, "FigS2_Modal_Basis_USS_BCSS_Greedy.png"), bbox_inches=None)
        plt.close(fig)

        s2_rows = []
        col_keys = list(s2_prof_cols.keys())
        for ii, nid in enumerate(top_ids):
            s2_rows.append([round(coords_l[nid, 0] * 1000.0, 2)] + [round(float(s2_prof_cols[ck][ii]), 5) for ck in col_keys])
        excel_sheets["FigS2_Modal_Profiles"] = (["Top_Fiber_x_mm"] + col_keys, s2_rows)

        # -----------------------------------------------------------------
        # S3: DENSE-MESH OFFLINE TRAINING COST BREAKDOWN (Table S2 & Fig. S3)
        # -----------------------------------------------------------------
        print("[S3/4] Generating Table S2 & Fig. S3 (Dense-Mesh Offline Training Cost Breakdown)...")
        t_assem = bm_dense.assembly_time
        bm_dense.bc_cache.pop("Cantilever", None)
        t0 = time.perf_counter()
        bc_d = bm_dense.setup_bc("Cantilever")
        t_lu = time.perf_counter() - t0
        K_red_d = bc_d["K_red_csc"]
        solve_d = bc_d["solve_exact"]
        n_snap_d = 40

        s2_timing_rows = []
        st = {}
        for m_key, m_disp in [("USS", "Method II (USS)"), ("BCSS", "Method III (BCSS)"), ("Greedy", "Method IV (Greedy)")]:
            if m_key in ("USS", "BCSS"):
                if m_key == "USS":
                    x_s = np.linspace(0.0, 1.0, n_snap_d) * bm_dense.Lx
                else:
                    edge_n = max(6, n_snap_d // 2)
                    bulk_n = max(1, n_snap_d - edge_n)
                    left_e = np.geomspace(0.0005, 0.15, edge_n)
                    bulk = np.linspace(0.18, 0.99, bulk_n)
                    x_s = np.sort(np.unique(np.concatenate((left_e, bulk))))[:n_snap_d] * bm_dense.Lx
                t0 = time.perf_counter()
                U_s = []
                for xs_i in x_s:
                    fr, _ = bm_dense.assemble_load_red(xs_i, -10.0, bc_d)
                    if np.linalg.norm(fr) > 1e-12:
                        U_s.append(solve_d(fr))
                t_snaps = time.perf_counter() - t0
                t0 = time.perf_counter()
                U_mat = np.column_stack(U_s)
                U_svd, s_vals, _ = np.linalg.svd(U_mat, full_matrices=False)
                r_eff = int(np.sum(s_vals > 1e-12 * s_vals[0]))
                Phi_d = U_svd[:, :r_eff]
                t_basis = time.perf_counter() - t0
            else:
                x_pl = np.linspace(0.0, bm_dense.Lx, bm_dense.nx + 1)
                t0 = time.perf_counter()
                F_c = []
                for xc in x_pl:
                    fr, _ = bm_dense.assemble_load_red(xc, -10.0, bc_d)
                    if np.linalg.norm(fr) > 1e-12:
                        F_c.append(fr)
                F_cand_d = sp.csc_matrix(np.column_stack(F_c))
                U_cand_d = np.zeros((len(F_c[0]), len(F_c)), dtype=np.float64)
                c_ex_d = np.zeros(len(F_c), dtype=np.float64)
                for jj, fj in enumerate(F_c):
                    uj = solve_d(fj)
                    U_cand_d[:, jj] = uj
                    c_ex_d[jj] = max(float(np.dot(fj, uj)), 1e-30)
                t_snaps = time.perf_counter() - t0

                t0 = time.perf_counter()
                sel_d = [int(np.argmax(c_ex_d))]
                v0_d = U_cand_d[:, sel_d[0]] / np.linalg.norm(U_cand_d[:, sel_d[0]])
                V_d, KV_d = [v0_d], [K_red_d @ v0_d]
                for _ in range(1, min(n_snap_d, len(F_c))):
                    Vk = np.column_stack(V_d)
                    KVk = np.column_stack(KV_d)
                    Frk = (F_cand_d.T @ Vk).T
                    ak = np.linalg.solve(Vk.T @ KVk, Frk)
                    crk = np.einsum("ij,ij->j", Frk, ak)
                    ek = np.sqrt(np.maximum(0.0, 1.0 - crk / np.maximum(c_ex_d, 1e-30)))
                    ek[sel_d] = -1.0
                    nx_i = int(np.argmax(ek))
                    un = U_cand_d[:, nx_i].copy()
                    for _ in range(2):
                        for vp in V_d:
                            un -= np.dot(vp, un) * vp
                    vn = un / max(np.linalg.norm(un), 1e-30)
                    sel_d.append(nx_i)
                    V_d.append(vn)
                    KV_d.append(K_red_d @ vn)
                Phi_d = np.column_stack(V_d)
                r_eff = Phi_d.shape[1]
                t_basis = time.perf_counter() - t0

            t0 = time.perf_counter()
            Psi_d = np.zeros((bm_dense.num_nodes * 6, r_eff), dtype=np.float64)
            for mi in range(r_eff):
                Psi_d[:, mi] = bm_dense.recover_stress_exact(Phi_d[:, mi], bc_d, use_cached_E=True).ravel()
            t_stress_b = time.perf_counter() - t0

            t_tot_off = t_assem + t_lu + t_snaps + t_basis + t_stress_b
            q_be = int(np.ceil(t_tot_off / max(t_fom_online - t_rom_online, 1e-6)))
            st[m_key] = {
                "assem_lu": t_assem + t_lu, "snaps": t_snaps,
                "basis": t_basis, "stress_basis": t_stress_b, "total": t_tot_off,
            }
            s2_timing_rows.append([
                m_disp, r_eff, round(t_assem, 4), round(t_lu, 4),
                round(t_snaps, 4), round(t_basis, 4), round(t_stress_b, 4),
                round(t_tot_off, 4), q_be,
            ])

        excel_sheets["TableS2_FigS3_Offline_Timing"] = (
            ["Method", "Effective_Rank_r", "Assembly_s", "Sparse_LU_s", "Snapshot_Solves_s",
             "Basis_Extraction_s", "Stress_Basis_Phi_sigma_s", "Total_Offline_s", "BreakEven_Queries"],
            s2_timing_rows,
        )

        # Plot Fig. S3 (2 rows x 1 col, 14 pt bold TNR)
        keys_s3 = ["USS", "BCSS", "Greedy"]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 9.8))
        m_names = ["Method II (USS)", "Method III (BCSS)", "Method IV (Greedy)"]
        x_p = np.arange(3)
        w_bar = 0.48
        v_lu = np.array([st[m]["assem_lu"] for m in keys_s3])
        v_sn = np.array([st[m]["snaps"] for m in keys_s3])
        v_bs = np.array([st[m]["basis"] for m in keys_s3])
        v_st = np.array([st[m]["stress_basis"] for m in keys_s3])
        v_tot = v_lu + v_sn + v_bs + v_st

        ax1.bar(x_p, v_lu, w_bar, color="#34495E", edgecolor="#1A1A1A", lw=0.8, label="Assembly + Sparse LU")
        ax1.bar(x_p, v_sn, w_bar, bottom=v_lu, color="#2980B9", edgecolor="#1A1A1A", lw=0.8, label="Snapshot Solves")
        ax1.bar(x_p, v_bs, w_bar, bottom=v_lu + v_sn, color="#27AE60", edgecolor="#1A1A1A", lw=0.8, label="Basis (SVD / Greedy MGS)")
        ax1.bar(x_p, v_st, w_bar, bottom=v_lu + v_sn + v_bs, color="#E67E22", edgecolor="#1A1A1A", lw=0.8, label=r"Dual Stress Basis ($\mathbf{\Phi}_{\sigma}$)")
        y_top = max(v_tot) * 1.28
        ax1.set_ylim(0, y_top)
        for xi, tot in zip(x_p, v_tot):
            ax1.text(xi, tot + y_top * 0.025, f"{tot:.2f} s", ha="center", va="bottom", fontsize=13.5, fontweight="bold")
        ax1.set_xticks(x_p)
        ax1.set_xticklabels(m_names, fontsize=13.5)
        ax1.set_ylabel("Offline Wall-Clock Time (s)")
        ax1.set_title(rf"(a) Dense-Mesh Offline Pipeline Breakdown ({bm_dense.num_dof:,} DOFs, $N_{{\mathrm{{snap}}}}$ = 40)", pad=8)
        ax1.grid(True, axis="y", ls="--", alpha=0.35)
        ax1.legend(loc="upper left", ncol=2, **supp_leg_kw)

        q_arr = np.arange(0, 21)
        ax2.plot(q_arr, q_arr * t_fom_online, "-k", lw=2.6, marker="x", ms=6.5, label=f"Full-Order FEM ({t_fom_online:.2f} s/query)")
        for mk, col, ls, mkr, lbl in [
            ("USS",    "#C0392B", "--", "o", "Method II (USS)"),
            ("BCSS",   "#2980B9", "-.", "s", "Method III (BCSS)"),
            ("Greedy", "#1E8449", "-",  "^", "Method IV (Greedy)"),
        ]:
            ax2.plot(q_arr, st[mk]["total"] + q_arr * t_rom_online, linestyle=ls, marker=mkr, color=col, lw=2.4, ms=5.8, label=lbl)
            be_q = st[mk]["total"] / max(t_fom_online - t_rom_online, 1e-6)
            ax2.plot(be_q, be_q * t_fom_online, "o", color=col, ms=9.5, markeredgecolor="black", zorder=6)

        be_g = st["Greedy"]["total"] / max(t_fom_online - t_rom_online, 1e-6)
        ax2.annotate(
            f"Greedy break-even:\n{int(np.ceil(be_g))} queries ({st['Greedy']['total']:.2f} s)",
            xy=(be_g, be_g * t_fom_online), xytext=(8.2, 46.0),
            fontsize=12.5, fontweight="bold", color="#1E8449",
            arrowprops=dict(arrowstyle="->", color="#1E8449", lw=2.0, connectionstyle="arc3,rad=0.14")
        )
        ax2.set_xlabel("Number of Online Load Queries")
        ax2.set_ylabel("Cumulative Wall-Clock Time (s)")
        ax2.set_title("(b) Offline Amortization & Break-Even Analysis vs. Full-Order FEM", pad=8)
        ax2.set_xlim(0, 20)
        ax2.set_ylim(0, max(185, 20 * t_fom_online * 1.06))
        ax2.grid(True, ls="--", alpha=0.35)
        ax2.legend(loc="upper left", **supp_leg_kw)
        fig.tight_layout(h_pad=2.4)
        fig.savefig(os.path.join(out_dir, "FigS3_Offline_Training_Cost_Dense.png"))
        plt.close(fig)

        # -----------------------------------------------------------------
        # S4: 3D DEFORMED HEXA20 SOLID STRESS CONTOUR & ERROR MAP (Fig. S4)
        # -----------------------------------------------------------------
        print("[S4/4] Generating Fig. S4 (3D Deformed Hexa20 Stress Contour & Error Map)...")
        bc_m = bm_med.setup_bc("Cantilever")
        rom_grd_m = bm_med.train_rom(bc_m, method="Greedy", num_snapshots=30)
        x_test_m = 0.65 * bm_med.Lx
        P_test = -10.0
        f_red_m, _ = bm_med.assemble_load_red(x_test_m, P_test, bc_m)

        u_fom_red = bc_m["solve_exact"](f_red_m)
        u_fom_full = np.zeros(bm_med.num_dof)
        u_fom_full[bc_m["free_dofs"]] = u_fom_red
        sig_fom = bm_med.recover_stress_exact(u_fom_red, bc_m).reshape((-1, 6))[:, 0] / 1e6

        f_rom_m = rom_grd_m["Phi"].T @ f_red_m
        alpha_m = np.linalg.solve(rom_grd_m["K_rom"], f_rom_m)
        u_rom_full = np.zeros(bm_med.num_dof)
        u_rom_full[bc_m["free_dofs"]] = rom_grd_m["Phi"] @ alpha_m
        sig_rom = (rom_grd_m["Psi"] @ alpha_m).reshape((-1, 6))[:, 0] / 1e6
        sig_err = np.abs(sig_fom - sig_rom)

        h_m = bm_med.Lx / bm_med.nx
        R_excl = 2.0 * h_m
        coords_m = bm_med.coords
        dist_xz = np.sqrt((coords_m[:, 0] - x_test_m)**2 + (coords_m[:, 2] - bm_med.Lz)**2)
        keep_mask = dist_xz > R_excl
        nmae_global = 100.0 * np.mean(sig_err) / np.max(np.abs(sig_fom))
        nmae_excl = 100.0 * np.mean(sig_err[keep_mask]) / np.max(np.abs(sig_fom[keep_mask]))
        max_fom_mpa = float(np.max(np.abs(sig_fom)))
        max_err_excl = float(np.max(sig_err[keep_mask]))

        excel_sheets["FigS4_3D_Stress_Stats"] = (
            ["Mesh_Grid", "Free_DOFs", "x_test_mm", "x_test_over_L", "Rank_r",
             "Peak_Abs_Sigma_xx_MPa", "Global_NMAE_pct", "Excl_NMAE_Rgt2h_pct", "Max_Excl_Err_MPa"],
            [[f"{bm_med.nx}x{bm_med.ny}x{bm_med.nz} ({bm_med.num_elements:,} Hexa20)",
              len(bc_m["free_dofs"]), round(x_test_m * 1000.0, 2), 0.65, 30,
              round(max_fom_mpa, 4), round(float(nmae_global), 4),
              round(float(nmae_excl), 4), round(max_err_excl, 4)]],
        )

        face_local = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (0, 3, 7, 4), (1, 2, 6, 5)]
        face_counts = {}
        for el in bm_med.conn:
            for fl in face_local:
                quad = tuple(int(el[idx]) for idx in fl)
                key = tuple(sorted(quad))
                face_counts[key] = None if key in face_counts else quad
        b_quads = [q for q in face_counts.values() if q is not None]

        u_fom_xyz = u_fom_full.reshape((-1, 3))
        u_rom_xyz = u_rom_full.reshape((-1, 3))
        if np.mean(u_fom_xyz[:, 2]) > 0:
            u_fom_xyz, u_rom_xyz = -u_fom_xyz, -u_rom_xyz
            sig_fom, sig_rom = -sig_fom, -sig_rom
        max_w = np.max(np.abs(u_fom_xyz[:, 2]))
        def_scale = (0.0065 / max_w) if max_w > 0 else 1.0
        xyz_fom_mm = (coords_m + def_scale * u_fom_xyz) * 1000.0
        xyz_rom_mm = (coords_m + def_scale * u_rom_xyz) * 1000.0

        fig = plt.figure(figsize=(12.2, 8.8))
        norm_sig = Normalize(vmin=-max_fom_mpa, vmax=max_fom_mpa)
        cmap_sig = plt.get_cmap("RdBu_r")
        norm_err = Normalize(vmin=0.0, vmax=max(np.percentile(sig_err, 99.5), 0.15))
        cmap_err = plt.get_cmap("inferno")

        panels = [
            (f"(a) 3D Full-Order FEM (Hexa20, {len(bc_m['free_dofs']):,} Free DOFs) — Unseen Load at x = 325 mm (0.65L)",
             xyz_fom_mm, sig_fom, norm_sig, cmap_sig, r"$\sigma_{xx}$ (MPa)", False),
            ("(b) 3D Dual-ROM (Method IV Greedy, r = 30) — Reconstructed 3D Stress Field",
             xyz_rom_mm, sig_rom, norm_sig, cmap_sig, r"$\sigma_{xx}$ (MPa)", False),
            (f"(c) 3D Pointwise Error |FEM − ROM| (Excl. NMAE = {nmae_excl:.2f}%, R > 2h = {R_excl*1000:.0f} mm)",
             xyz_fom_mm, sig_err, norm_err, cmap_err, r"$|\Delta\sigma_{xx}|$ (MPa)", True),
        ]
        row_bottoms = [0.66, 0.34, 0.02]
        row_height = 0.29
        for (ptitle, xyz_mm, field, norm, cmap, clbl, show_excl), r_bot in zip(panels, row_bottoms):
            ax = cast(Axes3D, fig.add_axes((0.02, r_bot, 0.82, row_height), projection="3d"))
            polys = [xyz_mm[list(q)] for q in b_quads]
            fvals = np.array([np.mean(field[list(q)]) for q in b_quads])
            pc = Poly3DCollection(polys, facecolors=cmap(norm(fvals)), edgecolors="#262626", linewidths=0.16, antialiased=True)
            ax.add_collection3d(pc)

            load_z_top = np.max(xyz_mm[np.abs(coords_m[:, 0] - x_test_m) < 0.006, 2])
            for yy in np.linspace(4.0, 21.0, 3):
                ax.quiver(325.0, yy, load_z_top + 6.5, 0, 0, -5.5, color="#B00020", lw=2.2, arrow_length_ratio=0.35)
            if show_excl:
                for xb in [325.0 - R_excl * 1000.0, 325.0 + R_excl * 1000.0]:
                    ax.plot([xb, xb], [0, 25], [load_z_top + 0.4, load_z_top + 0.4], color="#00E5FF", lw=2.4, ls="--", zorder=10)
                ax.text(325.0, 30.0, load_z_top + 5.0, f"R ≤ 2h ({R_excl*1000:.0f} mm)", color="#006064",
                        fontsize=12.5, fontweight="bold", ha="center")

            ax.set_xlim(0, 500)
            ax.set_ylim(0, 25)
            ax.set_zlim(-8, 11)
            ax.set_box_aspect((5.6, 1.25, 0.78), zoom=1.55)
            ax.view_init(elev=24, azim=-68)
            ax.set_axis_off()
            ax.text(-12, 0, -5.5, "Clamped\nx = 0", fontsize=12.5, fontweight="bold", ha="center", color="#1A1A1A")
            ax.text(508, 0, -6.5, "Free Tip\nx = 500 mm", fontsize=12.5, fontweight="bold", ha="center", color="#1A1A1A")
            if not show_excl:
                ax.text(325.0, 28.0, load_z_top + 6.0, "P = 10 N\n(x = 325 mm)", fontsize=12.5,
                        fontweight="bold", ha="center", color="#B00020")
            ax.set_title(ptitle, fontsize=14.0, fontweight="bold", y=0.96)

            cax = fig.add_axes([0.855, r_bot + 0.045, 0.020, row_height - 0.09])
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            cb = fig.colorbar(sm, cax=cax)
            cb.set_label(clbl, fontsize=14.0, fontweight="bold", labelpad=8)
            cb.ax.tick_params(labelsize=12.5)

        fig.savefig(os.path.join(out_dir, "FigS4_3D_Hexa20_Stress_Contour_Error.png"), bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)

    if standalone:
        supp_xlsx = os.path.join(out_dir, "Supplementary_Material_Data.xlsx")
        save_all_figure_data_xlsx(supp_xlsx, excel_sheets)
        print(f"SAVED SUPPLEMENTARY EXCEL OK: {os.path.abspath(supp_xlsx)}")
    return excel_sheets


# =========================================================================
# MAIN BENCHMARK & DATA GENERATION PIPELINE
# =========================================================================
def run_all_benchmarks(mode="quick", out_dir="manuscript_figures"):
    os.makedirs(out_dir, exist_ok=True)
    t_total_start = time.perf_counter()

    if mode == "full":
        # Exact manuscript 3-mesh hierarchy: Light (480), Medium (1,250), Dense (5,400)
        mesh_configs = [
            ("Light",  (30, 4, 4)),
            ("Medium", (50, 5, 5)),
            ("Dense",  (150, 6, 6)),
        ]
        n_snaps_ss = 45
        n_snaps_main = 20
        n_snaps_light_cs3 = 20
        n_snaps_oos = 40
        n_test_cs3_light = 30
        n_test_oos = 50
        r_low_light = 10
        r_low_dense = 12
    else:
        # Fast verification 3-mesh hierarchy
        mesh_configs = [
            ("Light",  (20, 3, 3)),
            ("Medium", (30, 4, 4)),
            ("Dense",  (50, 5, 5)),
        ]
        n_snaps_ss = 25
        n_snaps_main = 12
        n_snaps_light_cs3 = 16
        n_snaps_oos = 20
        n_test_cs3_light = 25
        n_test_oos = 50
        r_low_light = 8
        r_low_dense = 10

    mesh_labels = [m[0] for m in mesh_configs]
    methods = ["USS", "BCSS", "Greedy"]
    bc_names_3 = ["Cantilever", "Fixed-Fixed", "Simply Supported"]
    m_cols = {"USS": "#c0392b", "BCSS": "#2980b9", "Greedy": "#27ae60"}
    m_mkrs = {"USS": "o", "BCSS": "s", "Greedy": "^"}

    print("=" * 75)
    print(f" MANUSCRIPT DATA & FIGURE GENERATOR  [mode={mode.upper()}]")
    for lbl, (nx, ny, nz) in mesh_configs:
        print(f"   {lbl:6s} Mesh : {nx:3d} x {ny} x {nz} = {nx*ny*nz:,} Hexa20 elements")
    print(f"   Output Dir  : {os.path.abspath(out_dir)}")
    print("=" * 75)

    # Build all 3 meshes
    benchmarks = {}
    mesh_spec_rows = []
    for lbl, (nx, ny, nz) in mesh_configs:
        bm = HeadlessROMBenchmark(nx=nx, ny=ny, nz=nz)
        benchmarks[lbl] = bm
        mesh_spec_rows.append([
            f"FOM — {lbl}", f"{bm.num_elements:,} ({nx}x{ny}x{nz})", bm.num_nodes, bm.num_dof,
            "O(N_free · b²)", "O(N_e · N_gp · d_e)", round(bm.assembly_time, 4),
        ])
        print(f"   Ready -> {lbl:6s}: {bm.num_elements:,} elems | {bm.num_nodes:,} nodes | {bm.num_dof:,} DOFs ({bm.assembly_time:.2f}s)")

    mesh_spec_rows.append([
        "Method I (Disp.-Only ROM)", "All tiers (rank r)", "-", "r << N_free",
        "O(r³)", "O(N_free·r + N_e·N_gp·d_e)", "-",
    ])
    mesh_spec_rows.append([
        "Dual-ROM (Methods II–IV)", "All tiers (rank r)", "-", "r << N_free",
        "O(r³)", "O(6 · N_n · r)", "-",
    ])

    bm_light = benchmarks["Light"]
    bm_med = benchmarks["Medium"]
    bm_dense = benchmarks["Dense"]

    # Ordered Excel workbook sheets mirroring Manuscript Tables 1-4 & Figures A-1, B-2, 3..13
    excel_sheets = {
        "Table1_Mesh_Specs": (
            ["Model_Mesh_Tier", "Elements_Grid", "Nodes", "Total_DOFs",
             "Online_Solve_Complexity", "Online_Stress_Complexity", "Assembly_Time_s"],
            mesh_spec_rows,
        )
    }

    # ---------------------------------------------------------------------
    # 1. CASE STUDY 1 (Sec. 3.1): SIMPLY SUPPORTED — SVD & RANK CONVERGENCE
    #    Outputs: FigA1_SVD_Energy_Decay.png, Fig04_SVD_Truncation_Sensitivity.png
    # ---------------------------------------------------------------------
    print("\n[1/5] Case Study 1 (Sec. 3.1): Simply Supported SVD & High-Rank Necessity...")
    bc_ss = bm_med.setup_bc("Simply Supported")
    rom_ss_full = bm_med.train_rom(bc_ss, method="USS", num_snapshots=n_snaps_ss)

    m_nums = np.arange(1, len(rom_ss_full["cum_energy"]) + 1)
    excel_sheets["FigA1_SVD_Energy"] = (
        ["Mode_r", "Singular_Value", "Residual_Var_pct", "Cum_Energy_pct"],
        [
            [int(r), float(rom_ss_full["S_vals"][i]), float(rom_ss_full["res_var"][i]), float(rom_ss_full["cum_energy"][i])]
            for i, r in enumerate(m_nums)
        ],
    )

    ranks_eval = sorted(list(set([2, 4, 6, 8, 12, 16, 20, min(25, rom_ss_full["rank"]), rom_ss_full["rank"]])))
    ranks_eval = [r for r in ranks_eval if r <= rom_ss_full["rank"]]
    ss_disp, ss_frob, ss_nmae, ss_excl = [], [], [], []
    fig03_rows = []
    for r in ranks_eval:
        rom_r = bm_med.rebuild_rom_at_rank(rom_ss_full, bc_ss, r)
        res = bm_med.evaluate_single_load(rom_r, bc_ss, 0.03 * bm_med.Lx)
        ss_disp.append(res["disp_err"])
        ss_frob.append(res["frob_err"])
        ss_nmae.append(res["nmae_full"])
        ss_excl.append(res["nmae_excl"])
        fig03_rows.append([
            int(r), res["disp_err"], res["frob_err"], res["frob_err_excl"],
            res["nmae_global"], res["nmae_global_excl"], res["nmae_full"], res["nmae_excl"],
        ])
    excel_sheets["Fig04_Rank_Sensitivity"] = (
        ["Modes_r", "Disp_Err_pct", "Frob_Full_pct", "Frob_Excl_pct",
         "Global_NMAE_Full_pct", "Global_NMAE_Excl_pct", "Sxx_NMAE_Full_pct", "Sxx_NMAE_Excl_pct"],
        fig03_rows,
    )

    # Fig A-1: Residual Energy Variance (%) [y1, log] + Cumulative Energy (%) Bar [y2, 99.5-100.05]
    fig, ax1 = plt.subplots(figsize=(6.4, 3.9))
    ax2 = ax1.twinx()
    b_cum = ax2.bar(
        m_nums, rom_ss_full["cum_energy"], width=0.62,
        color="#5dade2", alpha=0.55, edgecolor="#1f618d", lw=0.6, label="Cum. Energy"
    )
    l1 = ax1.semilogy(
        m_nums, rom_ss_full["res_var"], "-o", color="#c0392b",
        ms=4.0, lw=1.8, zorder=5, label="Residual Var."
    )
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    ax1.set_xlabel("Mode r")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.set_ylabel("Residual Energy Variance (%)", color="#c0392b")
    ax2.set_ylabel("Cum. Energy (%)", color="#1f618d")
    ax1.tick_params(axis="y", colors="#c0392b")
    ax2.tick_params(axis="y", colors="#1f618d")
    ax2.set_ylim(99.5, 100.05)
    ax2.set_yticks([99.5, 99.6, 99.7, 99.8, 99.9, 100.0])
    ax1.grid(True, which="both", ls="--", alpha=0.35)
    ax1.set_title("SVD Energy Decay (Simply Supported)")
    ax1.legend([l1[0], b_cum], ["Residual Var.", "Cum. Energy"], loc="lower left", **LEGEND_KW)
    fig.savefig(os.path.join(out_dir, "FigA1_SVD_Energy_Decay.png"))
    plt.close(fig)

    # Fig 4: Rank Convergence (Simply Supported, 0.03L)
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.semilogy(ranks_eval, np.maximum(ss_disp, 1e-12), "-^", color="#2980b9", lw=1.7, ms=5.5, label="Disp.")
    ax.semilogy(ranks_eval, np.maximum(ss_frob, 1e-12), "-o", color="#8e44ad", lw=1.7, ms=5.5, label="Frob.")
    ax.semilogy(ranks_eval, np.maximum(ss_nmae, 1e-12), "-s", color="#c0392b", lw=1.7, ms=5.5, label="Full NMAE")
    ax.semilogy(ranks_eval, np.maximum(ss_excl, 1e-12), "--d", color="#27ae60", lw=1.7, ms=5.5, label="Excl. NMAE (R>2h)")
    ax.set_xlabel("Modes r")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Error (%)")
    ax.set_title("Rank Convergence (Simply Supported, 0.03L)")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(loc="best", ncol=2, **LEGEND_KW)
    fig.savefig(os.path.join(out_dir, "Fig04_SVD_Truncation_Sensitivity.png"))
    plt.close(fig)

    # ---------------------------------------------------------------------
    # 2. CASE STUDY 2 (Sec. 3.2): FIXED-FIXED — 3-MESH REFINEMENT (Figs 6 & 7)
    # ---------------------------------------------------------------------
    print("\n[2/5] Case Study 2 (Sec. 3.2): Fixed-Fixed 3-Mesh Refinement (Light, Medium, Dense)...")
    ff_results = {}
    ff_excel_rows = []
    metric_keys = ("disp_err", "frob_err", "frob_err_excl", "nmae_global", "nmae_global_excl", "nmae_full", "nmae_excl")

    for lbl in mesh_labels:
        bm = benchmarks[lbl]
        bc_ff = bm.setup_bc("Fixed-Fixed")
        ff_results[lbl] = {}

        # Train USS, BCSS, Greedy at identical snapshot budget across Light, Medium, Dense
        roms_ff = {}
        for meth in methods:
            n_snap_use = min(n_snaps_main, bm.nx - 1)
            roms_ff[meth] = bm.train_rom(bc_ff, method=meth, num_snapshots=n_snap_use)

        # 1) Solve FEM once for Near-Clamp (0.02L) & Mid-Span (0.50L)
        f_near, tl_near = bm.assemble_load_red(0.02 * bm.Lx, -10.0, bc_ff)
        u_near = bc_ff["solve_exact"](f_near)
        s_near = bm.recover_stress_exact(u_near, bc_ff)
        m_near = bm.compute_singular_exclusion_mask(0.02 * bm.Lx, tl_near)
        fem_near_c = (f_near, tl_near, u_near, s_near, m_near)

        f_mid, tl_mid = bm.assemble_load_red(0.50 * bm.Lx, -10.0, bc_ff)
        u_mid = bc_ff["solve_exact"](f_mid)
        s_mid = bm.recover_stress_exact(u_mid, bc_ff)
        m_mid = bm.compute_singular_exclusion_mask(0.50 * bm.Lx, tl_mid)
        fem_mid_c = (f_mid, tl_mid, u_mid, s_mid, m_mid)

        # 2) Evaluate across 25 unseen full-span loads [0.01L, 0.99L] for Fig 6
        x_test_m = bm.generate_unseen_fullspan_positions(num_test=25)
        fem_cache_list = []
        for xp in x_test_m:
            f_r, tl_r = bm.assemble_load_red(xp, -10.0, bc_ff)
            u_r = bc_ff["solve_exact"](f_r)
            s_r = bm.recover_stress_exact(u_r, bc_ff)
            m_r = bm.compute_singular_exclusion_mask(xp, tl_r)
            fem_cache_list.append((xp, (f_r, tl_r, u_r, s_r, m_r)))

        for meth in methods:
            r_near = bm.evaluate_single_load(roms_ff[meth], bc_ff, 0.02 * bm.Lx, fem_cache=fem_near_c)
            r_mid = bm.evaluate_single_load(roms_ff[meth], bc_ff, 0.50 * bm.Lx, fem_cache=fem_mid_c)
            recs_m = [bm.evaluate_single_load(roms_ff[meth], bc_ff, xp, fem_cache=fc) for xp, fc in fem_cache_list]
            mean_rec = {k: float(np.mean([r[k] for r in recs_m])) for k in metric_keys}
            max_rec = {k: float(np.max([r[k] for r in recs_m])) for k in metric_keys}
            ff_results[lbl][meth] = {
                "near": r_near, "mid": r_mid,
                "oos_mean": mean_rec, "oos_max": max_rec, "rank": roms_ff[meth]["rank"],
            }

            for stat_tag, rec in [
                ("Near Clamp (0.02L)", r_near),
                ("Mid-Span (0.50L)", r_mid),
                ("Full-Span Mean (25 Cases)", mean_rec),
                ("Full-Span Max (25 Cases)", max_rec),
            ]:
                ff_excel_rows.append([
                    lbl, bm.num_elements, bm.num_dof, meth, roms_ff[meth]["rank"], stat_tag,
                    rec["disp_err"],
                    rec["frob_err"], rec["frob_err_excl"],
                    rec["nmae_global"], rec["nmae_global_excl"],
                    rec["nmae_full"], rec["nmae_excl"],
                ])

    excel_sheets["Fig06_07_MeshRefinement"] = (
        ["Mesh", "Elements", "Total_DOFs", "Method", "Rank_r", "Statistic",
         "Disp_Err_pct",
         "Frob_Full_pct", "Frob_Excl_pct",
         "Global_NMAE_Full_pct", "Global_NMAE_Excl_pct",
         "Sxx_NMAE_Full_pct", "Sxx_NMAE_Excl_pct"],
        ff_excel_rows,
    )

    # Fig 6: Compact 2D 3-Mesh Summary (Full-Span Mean & Max Excl. sigma_xx NMAE)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    x_m = np.arange(len(mesh_labels))
    w_b = 0.25
    for ax, lkey, ltitle in [
        (axes[0], "oos_mean", "(a) Mean Error (0.01L–0.99L)"),
        (axes[1], "oos_max",  "(b) Max Error (0.01L–0.99L)"),
    ]:
        all_v = [ff_results[ml][mt][lkey]["nmae_excl"] for ml in mesh_labels for mt in methods]
        y_top = max(max(all_v) * 1.24, 0.2)
        ax.set_ylim(0.0, y_top)
        for im, meth in enumerate(methods):
            vals = [ff_results[ml][meth][lkey]["nmae_excl"] for ml in mesh_labels]
            bars = ax.bar(x_m + (im - 1) * w_b, vals, w_b, color=m_cols[meth], edgecolor="#1a1a1a", lw=0.5, label=meth)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + y_top * 0.02, f"{h:.2f}",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_xticks(x_m)
        ax.set_xticklabels(mesh_labels)
        ax.set_xlabel("Mesh")
        ax.set_ylabel(r"Excl. $\sigma_{xx}$ NMAE (%)")
        ax.set_title(ltitle)
        ax.grid(True, axis="y", ls="--", alpha=0.35)
        ax.legend(loc="best", **LEGEND_KW)
    fig.suptitle("Fixed-Fixed Mesh Refinement (25 Unseen Cases)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(out_dir, "Fig06_FixedFixed_MeshRefinement_2D.png"))
    plt.close(fig)

    # Fig 7: 3D Bar Plot — X=Mesh, Y=Method @ Clamp & Mid, Z=Error (With vs Without Singular) for 3 Error Types
    plot_fig7_3d_error_bars(
        ff_results, mesh_labels, methods,
        out_path=os.path.join(out_dir, "Fig07_MeshRefinement_3D_ErrorComparison.png"),
        suptitle="3D Mesh & Sampling Error: Near-Clamp (0.02L) vs. Mid-Span (0.50L)",
    )

    # ---------------------------------------------------------------------
    # TRAIN DENSE-MESH ROMs & CACHE 50 UNSEEN LOADS ACROSS ALL 3 BCs ONCE
    # (Shared cleanly between Case Study 3 [Table 2, Fig 8, Fig B-1] & Case Study 4 [Figs 10-12, Table 3])
    # ---------------------------------------------------------------------
    print(f"\n[3/5] Training Dense-Mesh ROMs & Caching {n_test_oos} Unseen Loads Across All 3 BCs...")
    n_snap_oos_use = min(n_snaps_oos, bm_dense.nx - 1)
    dense_bc_objs = {}
    dense_roms = {}
    dense_train_times = {}
    dense_oos_caches = {}

    for bc_label in bc_names_3:
        bc_obj = bm_dense.setup_bc(bc_label)
        dense_bc_objs[bc_label] = bc_obj
        dense_roms[bc_label] = {}
        dense_train_times[bc_label] = {}
        for meth in methods:
            t_tr0 = time.perf_counter()
            dense_roms[bc_label][meth] = bm_dense.train_rom(bc_obj, method=meth, num_snapshots=n_snap_oos_use)
            dense_train_times[bc_label][meth] = time.perf_counter() - t_tr0

        x_oos_bc = bm_dense.generate_unseen_fullspan_positions(num_test=n_test_oos)
        fc_list = []
        for xp in x_oos_bc:
            f_r_o, t_l_o = bm_dense.assemble_load_red(xp, -10.0, bc_obj)
            u_f_o = bc_obj["solve_exact"](f_r_o)
            s_f_o = bm_dense.recover_stress_exact(u_f_o, bc_obj)
            m_o = bm_dense.compute_singular_exclusion_mask(xp, t_l_o)
            fc_list.append((xp, (f_r_o, t_l_o, u_f_o, s_f_o, m_o)))
        dense_oos_caches[bc_label] = {"x_oos": x_oos_bc, "fem_caches": fc_list}

    bc_cant = dense_bc_objs["Cantilever"]
    rom_cant_uss = dense_roms["Cantilever"]["USS"]
    rom_cant_bcss = dense_roms["Cantilever"]["BCSS"]
    rom_cant_greedy = dense_roms["Cantilever"]["Greedy"]

    # ---------------------------------------------------------------------
    # 3. CASE STUDY 3 (Sec. 3.3): LOW-RANK vs. HIGH-RANK (Light & Dense, All 3 BCs)
    #    Outputs: Table2_LowVsHigh_Rank, Fig08_LowVsHighRank_LightDense_3BCs.png,
    #             FigB1_SVD_Spectrum_Energy_Methods_II_III_IV.png, Fig09_Greedy_AutoClustering_3BCs.png
    # ---------------------------------------------------------------------
    print("\n[3/5] Case Study 3 (Sec. 3.3): Low-Rank vs. High-Rank (Light & Dense, All 3 BCs) & Greedy Clustering...")
    n_snap_light_use = min(n_snaps_light_cs3, bm_light.nx - 1)
    light_bc_objs = {}
    light_roms = {}
    light_oos_caches = {}

    for bc_label in bc_names_3:
        bc_l = bm_light.setup_bc(bc_label)
        light_bc_objs[bc_label] = bc_l
        light_roms[bc_label] = {
            meth: bm_light.train_rom(bc_l, method=meth, num_snapshots=n_snap_light_use)
            for meth in methods
        }
        x_oos_l = bm_light.generate_unseen_fullspan_positions(num_test=n_test_cs3_light)
        fc_l = []
        for xp in x_oos_l:
            f_r, t_l = bm_light.assemble_load_red(xp, -10.0, bc_l)
            u_f = bc_l["solve_exact"](f_r)
            s_f = bm_light.recover_stress_exact(u_f, bc_l)
            m_l = bm_light.compute_singular_exclusion_mask(xp, t_l)
            fc_l.append((xp, (f_r, t_l, u_f, s_f, m_l)))
        light_oos_caches[bc_label] = {"x_oos": x_oos_l, "fem_caches": fc_l}

    cs3_tiers = [
        ("Light", bm_light, light_bc_objs, light_roms, light_oos_caches, r_low_light, n_snap_light_use),
        ("Dense", bm_dense, dense_bc_objs, dense_roms, dense_oos_caches, r_low_dense, n_snap_oos_use),
    ]

    cs3_curve_data = {}   # cs3_curve_data[tier][bc][meth] = list of (r, mean_excl, max_excl, mean_frob, max_frob)
    fig07_excel_rows = []
    table2_rows = []

    print("   --- Table 2 Summary: Low-Rank vs. High-Rank (Mean / Max Excl. Sigma_xx NMAE, %) ---")
    for tier_lbl, bm_t, bc_map_t, rom_map_t, cache_map_t, r_low_t, n_max_t in cs3_tiers:
        cs3_curve_data[tier_lbl] = {}
        # Build smooth rank grid from low rank (4) through r_low_t up to full rank n_max_t
        if n_max_t <= 20:
            raw_ranks = [4, 6, 8, 10, 12, 14, 16, 18, n_max_t]
        else:
            raw_ranks = [4, 8, 12, 16, 20, 25, 30, 35, n_max_t]
        rank_grid = sorted(list(set([r for r in raw_ranks if r <= n_max_t] + [r_low_t, n_max_t])))

        for bc_label in bc_names_3:
            cs3_curve_data[tier_lbl][bc_label] = {}
            bc_t = bc_map_t[bc_label]
            fc_list = cache_map_t[bc_label]["fem_caches"]

            for meth in methods:
                rom_full = rom_map_t[bc_label][meth]
                max_avail = rom_full["Phi_full"].shape[1]
                curve_pts = []
                for r_req in rank_grid:
                    r_eff = min(r_req, max_avail)
                    rom_r = bm_t.rebuild_rom_at_rank(rom_full, bc_t, r_eff)
                    recs_r = [bm_t.evaluate_single_load(rom_r, bc_t, xp, fem_cache=fc) for xp, fc in fc_list]
                    mean_ex = float(np.mean([x["nmae_excl"] for x in recs_r]))
                    max_ex = float(np.max([x["nmae_excl"] for x in recs_r]))
                    mean_fr = float(np.mean([x["frob_err"] for x in recs_r]))
                    max_fr = float(np.max([x["frob_err"] for x in recs_r]))
                    mean_dp = float(np.mean([x["disp_err"] for x in recs_r]))
                    curve_pts.append((r_req, r_eff, mean_ex, max_ex, mean_fr, max_fr, mean_dp))
                    fig07_excel_rows.append([
                        tier_lbl, bm_t.num_elements, bc_label, meth, int(r_req), int(r_eff),
                        mean_dp, mean_fr, max_fr, mean_ex, max_ex,
                    ])
                cs3_curve_data[tier_lbl][bc_label][meth] = curve_pts

            # Extract exact Low-Rank & High-Rank rows for Manuscript Table 2
            for regime_lbl, target_r in [(f"Low Rank (r = {r_low_t})", r_low_t), (f"High Rank (r_opt = {n_max_t})", n_max_t)]:
                row_vals = {}
                for meth in methods:
                    pt = [p for p in cs3_curve_data[tier_lbl][bc_label][meth] if p[0] == target_r][0]
                    row_vals[meth] = (pt[1], pt[2], pt[3])  # (r_eff, mean_ex, max_ex)
                table2_rows.append([
                    f"{bc_label} — {tier_lbl} ({bm_t.num_elements:,})",
                    regime_lbl,
                    f"{row_vals['USS'][1]:.2f} / {row_vals['USS'][2]:.2f}%",
                    f"{row_vals['BCSS'][1]:.2f} / {row_vals['BCSS'][2]:.2f}%",
                    f"{row_vals['Greedy'][1]:.2f} / {row_vals['Greedy'][2]:.2f}%",
                    row_vals["USS"][1], row_vals["USS"][2],
                    row_vals["BCSS"][1], row_vals["BCSS"][2],
                    row_vals["Greedy"][1], row_vals["Greedy"][2],
                    int(row_vals["USS"][0]), int(row_vals["BCSS"][0]), int(row_vals["Greedy"][0]),
                ])
                print(
                    f"   [{bc_label:16s} | {tier_lbl:5s} | {regime_lbl:22s}] "
                    f"USS={row_vals['USS'][1]:5.2f}/{row_vals['USS'][2]:5.2f}% | "
                    f"BCSS={row_vals['BCSS'][1]:5.2f}/{row_vals['BCSS'][2]:5.2f}% | "
                    f"Greedy={row_vals['Greedy'][1]:5.2f}/{row_vals['Greedy'][2]:5.2f}%"
                )

    excel_sheets["Table2_LowVsHigh_Rank"] = (
        ["BC_Mesh_Tier", "Rank_Regime",
         "USS_Mean_Max", "BCSS_Mean_Max", "Greedy_Mean_Max",
         "USS_Mean_pct", "USS_Max_pct", "BCSS_Mean_pct", "BCSS_Max_pct",
         "Greedy_Mean_pct", "Greedy_Max_pct", "r_USS", "r_BCSS", "r_Greedy"],
        table2_rows,
    )
    excel_sheets["Fig08_Rank_Curve_Data"] = (
        ["Mesh_Tier", "Elements", "BC", "Method", "Target_Rank", "Effective_Rank",
         "Mean_Disp_pct", "Mean_Frob_pct", "Max_Frob_pct", "Mean_Excl_Sxx_NMAE_pct", "Max_Excl_Sxx_NMAE_pct"],
        fig07_excel_rows,
    )

    # Fig 8: 2x3 Publication Grid — Low-Rank vs High-Rank across Light & Dense Meshes & All 3 BCs
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.8), sharey="row")
    panel_tags = [["(a)", "(b)", "(c)"], ["(d)", "(e)", "(f)"]]
    for row_i, (tier_lbl, bm_t, _, _, _, r_low_t, n_max_t) in enumerate(cs3_tiers):
        for col_j, bc_label in enumerate(bc_names_3):
            ax = axes[row_i, col_j]
            for meth in methods:
                pts = cs3_curve_data[tier_lbl][bc_label][meth]
                r_x = [p[0] for p in pts]
                max_y = [max(p[3], 1e-3) for p in pts]
                mean_y = [max(p[2], 1e-3) for p in pts]
                # Solid thick line: Max Excl. NMAE (worst-case across entire span)
                ax.semilogy(r_x, max_y, f"-{m_mkrs[meth]}", color=m_cols[meth], lw=1.7, ms=4.2)
                # Dashed line: Mean Excl. NMAE
                ax.semilogy(r_x, mean_y, f"--{m_mkrs[meth]}", color=m_cols[meth], lw=1.2, ms=3.2, alpha=0.72)

            ax.axvline(r_low_t, color="#555555", ls=":", lw=1.1, alpha=0.85)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_title(f"{panel_tags[row_i][col_j]} {bc_label} ({tier_lbl}: {bm_t.num_elements:,})")
            if row_i == 1:
                ax.set_xlabel("Modes r")
            if col_j == 0:
                ax.set_ylabel(r"Excl. $\sigma_{xx}$ NMAE (%)")
            ax.grid(True, which="both", ls="--", alpha=0.35)

    fig7_handles = [
        Line2D([0], [0], color=m_cols["USS"], marker="o", lw=1.8, ms=4.5, label="USS"),
        Line2D([0], [0], color=m_cols["BCSS"], marker="s", lw=1.8, ms=4.5, label="BCSS"),
        Line2D([0], [0], color=m_cols["Greedy"], marker="^", lw=1.8, ms=4.5, label="Greedy"),
        Line2D([0], [0], color="#222222", ls="-", lw=1.7, label="Max Error (Solid)"),
        Line2D([0], [0], color="#222222", ls="--", lw=1.3, label="Mean Error (Dashed)"),
        Line2D([0], [0], color="#555555", ls=":", lw=1.2, label="Low-Rank Cut"),
    ]
    fig.legend(handles=fig7_handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.945), **LEGEND_KW)
    fig.suptitle("Low-Rank vs. High-Rank Stress Reconstruction (Light & Dense Meshes)", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(os.path.join(out_dir, "Fig08_LowVsHighRank_LightDense_3BCs.png"))
    plt.close(fig)

    # Fig B-1: Residual Energy Variance (%) [y1, log] + Cumulative Energy (%) Bar [y2, 99.5-100.05]
    #          for (a) Method II (USS), (b) Method III (BCSS), (c) Method IV (Greedy)
    b2_specs = [
        ("(a) Method II (USS)",    "Method II (USS)",    rom_cant_uss),
        ("(b) Method III (BCSS)",  "Method III (BCSS)",  rom_cant_bcss),
        ("(c) Method IV (Greedy)", "Method IV (Greedy)", rom_cant_greedy),
    ]
    figb2_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    for ax, (ptitle, mlabel, rom_obj) in zip(axes, b2_specs):
        cum_e = rom_obj["cum_energy"]
        res_pct = rom_obj["res_var"]
        modes_b2 = np.arange(1, len(cum_e) + 1)

        for i_m, r_m in enumerate(modes_b2):
            figb2_rows.append([mlabel, int(r_m), float(res_pct[i_m]), float(cum_e[i_m])])

        ax_r = ax.twinx()
        b_cum = ax_r.bar(
            modes_b2, cum_e, width=0.62,
            color="#5dade2", alpha=0.55, edgecolor="#1f618d", lw=0.6, label="Cum. Energy"
        )
        l1 = ax.semilogy(
            modes_b2, res_pct, "-o", color="#c0392b",
            ms=3.8, lw=1.7, zorder=5, label="Residual Var."
        )
        ax.set_zorder(ax_r.get_zorder() + 1)
        ax.patch.set_visible(False)

        ax.set_xlabel("Mode r")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel("Residual Energy Variance (%)", color="#c0392b")
        ax_r.set_ylabel("Cum. Energy (%)", color="#1f618d")
        ax.tick_params(axis="y", colors="#c0392b")
        ax_r.tick_params(axis="y", colors="#1f618d")
        ax_r.set_ylim(99.5, 100.05)
        ax_r.set_yticks([99.5, 99.6, 99.7, 99.8, 99.9, 100.0])
        ax.set_title(ptitle)
        ax.grid(True, which="both", ls="--", alpha=0.35)
        ax.legend([l1[0], b_cum], ["Residual Var.", "Cum. Energy"], loc="lower left", **LEGEND_KW)

    fig.suptitle("SVD Residual Variance & Cumulative Energy (Cantilever, Dense)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(out_dir, "FigB1_SVD_Spectrum_Energy_Methods_II_III_IV.png"))
    plt.close(fig)

    excel_sheets["FigB1_SVD_Spectrum"] = (
        ["Method", "Mode_r", "Residual_Var_pct", "Cum_Energy_pct"],
        figb2_rows,
    )

    # Fig 9 (Sec. 3.3): Greedy Automatic Boundary Clustering Across All 3 BCs
    greedy_cluster_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8))
    p_tags_8 = ["(a)", "(b)", "(c)"]
    for ax, ptag, bcn in zip(axes, p_tags_8, bc_names_3):
        rom_g = light_roms[bcn]["Greedy"]
        iters = np.arange(1, len(rom_g["greedy_hist"]) + 1)
        x_sel_norm = rom_g["x_train"] / bm_light.Lx
        err_pct = np.maximum(rom_g["greedy_hist"] * 100.0, 1e-12)
        for k_i, xn_i, er_i in zip(iters, x_sel_norm, err_pct):
            greedy_cluster_rows.append([bcn, int(k_i), float(xn_i), float(er_i)])

        l_err = ax.semilogy(iters, err_pct, "-s", color="#1e8449", ms=3.8, lw=1.6, label="Energy Err.")
        ax_r = ax.twinx()
        s_pos = ax_r.scatter(iters, x_sel_norm, color="#1f618d", marker="x", s=38, lw=1.5, label="Selected x/L")
        ax_r.set_ylim(-0.04, 1.04)
        ax.set_xlabel("Iteration k")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel("Energy Err. (%)", color="#1e8449")
        ax_r.set_ylabel("Selected x / L", color="#1f618d")
        ax.tick_params(axis="y", colors="#1e8449")
        ax_r.tick_params(axis="y", colors="#1f618d")
        ax.set_title(f"{ptag} {bcn}")
        ax.grid(True, which="both", ls="--", alpha=0.35)

    fig8_handles = [
        Line2D([0], [0], color="#1e8449", marker="s", lw=1.6, ms=4.2, label=r"Max Energy Err. $\eta_E$ (%)"),
        Line2D([0], [0], color="#1f618d", marker="x", lw=0, ms=6.0, mew=1.6, label="Selected Snapshot x / L"),
    ]
    fig.legend(handles=fig8_handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.935), **LEGEND_KW)
    fig.suptitle("Greedy Energy Convergence & Automatic Boundary Clustering", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(os.path.join(out_dir, "Fig09_Greedy_AutoClustering_3BCs.png"))
    plt.close(fig)

    excel_sheets["Fig09_Greedy_Clustering"] = (
        ["BC", "Iteration_k", "Selected_x_over_L", "Max_Energy_Err_pct"],
        greedy_cluster_rows,
    )

    # ---------------------------------------------------------------------
    # 4. CASE STUDY 4 (Sec. 3.4): CANTILEVER NEAR-SUPPORT & 50-CASE OOS (ALL 3 BCs)
    #    Outputs: Fig10_Cantilever_NearSupport_Comparison.png, Table3_OOS_50Cases_Summary,
    #             Fig11_OutOfSpan_50Cases_Cantilever.png, Fig12_All3BCs_OutOfSpan_Summary.png
    # ---------------------------------------------------------------------
    print(f"\n[4/5] Case Study 4 (Sec. 3.4): Cantilever Near-Support & {n_test_oos}-Case Out-of-Span (All 3 BCs)...")

    # Verify exact operator linearity equivalence between Method I and Dual-ROM
    f_chk, _ = bm_dense.assemble_load_red(0.02 * bm_dense.Lx, -10.0, bc_cant)
    alpha_chk = np.linalg.solve(rom_cant_uss["K_rom"], rom_cant_uss["Phi"].T @ f_chk)
    sig_m1 = bm_dense.recover_stress_exact(rom_cant_uss["Phi"] @ alpha_chk, bc_cant)
    sig_m2 = (rom_cant_uss["Psi"] @ alpha_chk).reshape((-1, 6))
    lin_equiv_diff = float(np.max(np.abs(sig_m1 - sig_m2)) / max(np.max(np.abs(sig_m1)), 1e-12))
    print(f"   Operator Linearity Check (Method I vs Method II max diff): {lin_equiv_diff:.3e}")

    # Fig 10 (Sec. 3.4.1): Cantilever Near-Support (0.02L)
    f_cn, tl_cn = bm_dense.assemble_load_red(0.02 * bm_dense.Lx, -10.0, bc_cant)
    u_cn = bc_cant["solve_exact"](f_cn)
    s_cn = bm_dense.recover_stress_exact(u_cn, bc_cant)
    m_cn = bm_dense.compute_singular_exclusion_mask(0.02 * bm_dense.Lx, tl_cn)
    fem_cn_c = (f_cn, tl_cn, u_cn, s_cn, m_cn)

    cant_near = {
        meth: bm_dense.evaluate_single_load(dense_roms["Cantilever"][meth], bc_cant, 0.02 * bm_dense.Lx, fem_cache=fem_cn_c)
        for meth in methods
    }
    excel_sheets["Fig10_Cantilever_Near"] = (
        ["Method", "Rank_r", "Disp_Err_pct", "Frob_Full_pct", "Frob_Excl_pct",
         "Global_NMAE_Full_pct", "Global_NMAE_Excl_pct", "Sxx_NMAE_Full_pct", "Sxx_NMAE_Excl_pct",
         "MethodI_vs_II_Linearity_Diff"],
        [
            [mt, dense_roms["Cantilever"][mt]["rank"],
             cant_near[mt]["disp_err"], cant_near[mt]["frob_err"], cant_near[mt]["frob_err_excl"],
             cant_near[mt]["nmae_global"], cant_near[mt]["nmae_global_excl"],
             cant_near[mt]["nmae_full"], cant_near[mt]["nmae_excl"],
             lin_equiv_diff if mt == "USS" else "-"]
            for mt in methods
        ],
    )

    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    metrics_lbl = ["Disp.", "Frob.", "Full NMAE", "Excl. NMAE (R>2h)"]
    x_m9 = np.arange(len(metrics_lbl))
    w_m9 = 0.25
    all_cant_vals = [
        max(v, 1e-12) for mt in methods for v in (
            cant_near[mt]["disp_err"], cant_near[mt]["frob_err"],
            cant_near[mt]["nmae_full"], cant_near[mt]["nmae_excl"],
        )
    ]
    y_bot_c = max(min(all_cant_vals) * 0.25, 1e-10)
    y_top_c = max(max(all_cant_vals) * 28.0, 800.0)
    ax.set_yscale("log")
    ax.set_ylim(y_bot_c, y_top_c)
    for idx_m, meth in enumerate(methods):
        vals = [
            max(cant_near[meth]["disp_err"], 1e-12), max(cant_near[meth]["frob_err"], 1e-12),
            max(cant_near[meth]["nmae_full"], 1e-12), max(cant_near[meth]["nmae_excl"], 1e-12),
        ]
        bars = ax.bar(x_m9 + (idx_m - 1) * w_m9, vals, w_m9, color=m_cols[meth], edgecolor="#1a1a1a", lw=0.5, label=meth)
        for bar in bars:
            h = bar.get_height()
            lbl_h = f"{h:.1e}" if h < 0.01 else f"{h:.2f}"
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.28, lbl_h,
                    ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(x_m9)
    ax.set_xticklabels(metrics_lbl)
    ax.set_ylabel("Error (%)")
    ax.set_title("Cantilever Near-Support Proof (0.02L, Dense)")
    ax.grid(True, which="both", axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=3, **LEGEND_KW)
    fig.savefig(os.path.join(out_dir, "Fig10_Cantilever_NearSupport_Comparison.png"))
    plt.close(fig)

    # 50-Case Unseen Full-Span & Strictly Out-of-Span Evaluation Across ALL 3 BCs (Table 3, Figs 11 & 12)
    oos_all_bcs = {}
    table3_rows = []
    detailed_rows = []

    print(f"   --- Table 3 Summary: {n_test_oos}-Case Out-of-Span Generalization Across All 3 BCs (Dense Mesh) ---")
    meth_full_names = {"USS": "Method II (USS)", "BCSS": "Method III (BCSS)", "Greedy": "Method IV (Greedy)"}
    for bc_label in bc_names_3:
        bc_obj = dense_bc_objs[bc_label]
        rom_dict = dense_roms[bc_label]
        x_oos_bc = dense_oos_caches[bc_label]["x_oos"]
        fc_list = dense_oos_caches[bc_label]["fem_caches"]

        bc_recs = {m: [] for m in methods}
        for xp, fem_c in fc_list:
            for name in methods:
                bc_recs[name].append(bm_dense.evaluate_single_load(rom_dict[name], bc_obj, xp, fem_cache=fem_c))

        oos_all_bcs[bc_label] = {"x_oos": x_oos_bc, "records": bc_recs}

        for meth in methods:
            recs = bc_recs[meth]
            rank_f = rom_dict[meth]["rank_F_train"]
            n_oos_ok = sum(1 for r in recs if r["is_out_of_span"])
            d_arr = np.array([r["disp_err"] for r in recs])
            f_arr = np.array([r["frob_err"] for r in recs])
            fe_arr = np.array([r["frob_err_excl"] for r in recs])
            nf_arr = np.array([r["nmae_full"] for r in recs])
            ne_arr = np.array([r["nmae_excl"] for r in recs])
            print(f"   [{bc_label:16s}] {meth:6s} | rank(F)={rank_f:2d} | OOS={n_oos_ok}/{len(recs)} | "
                  f"Mean Frob={np.mean(f_arr):.3f}% | Excl NMAE={np.mean(ne_arr):.3f}% / {np.max(ne_arr):.3f}%")
            table3_rows.append([
                bc_label, meth_full_names[meth], int(rank_f), f"{n_oos_ok}/{len(recs)}",
                float(np.mean(f_arr)), float(np.mean(ne_arr)), float(np.max(ne_arr)),
                float(np.mean(d_arr)), float(np.max(d_arr)),
                float(np.mean(fe_arr)), float(np.max(fe_arr)),
                float(np.mean(nf_arr)), float(np.max(nf_arr)), float(np.median(ne_arr)),
            ])
            for i_c, rec in enumerate(recs, start=1):
                detailed_rows.append([
                    bc_label, meth, i_c, rec["x_mm"], rec["x_norm"],
                    int(rank_f), bool(rec["is_out_of_span"]), rec["span_res"],
                    rec["disp_err"], rec["frob_err"], rec["frob_err_excl"],
                    rec["nmae_global"], rec["nmae_global_excl"],
                    rec["nmae_full"], rec["nmae_excl"],
                ])

    excel_sheets["Table3_OOS_50Cases_Summary"] = (
        ["Boundary_Condition", "Method", "rank_F_train", "OOS_rank_plus_1",
         "Mean_Frob_pct", "Mean_Excl_Sxx_NMAE_pct", "Max_Excl_Sxx_NMAE_pct",
         "Disp_Mean_pct", "Disp_Max_pct", "Frob_Excl_Mean_pct", "Frob_Excl_Max_pct",
         "Sxx_Full_Mean_pct", "Sxx_Full_Max_pct", "Sxx_Excl_Median_pct"],
        table3_rows,
    )
    excel_sheets["Fig11_12_OOS_Detailed"] = (
        ["BC", "Method", "Case", "x_mm", "x_over_L", "Rank_F", "OutOfSpan", "Span_Res",
         "Disp_Err_pct", "Frob_Full_pct", "Frob_Excl_pct",
         "Global_Full_pct", "Global_Excl_pct", "Sxx_Full_pct", "Sxx_Excl_pct"],
        detailed_rows,
    )

    # Fig 11 (Sec. 3.4.2): Cantilever 50-Case Out-of-Span Profile & Boxplot
    x_oos_all = oos_all_bcs["Cantilever"]["x_oos"]
    oos_records = oos_all_bcs["Cantilever"]["records"]
    fig, (ax_t, ax_b) = plt.subplots(2, 1, figsize=(7.6, 5.8))
    x_norm_oos = x_oos_all / bm_dense.Lx
    for meth in methods:
        ne_vals = [max(r["nmae_excl"], 1e-12) for r in oos_records[meth]]
        ax_t.semilogy(x_norm_oos, ne_vals, f"-{m_mkrs[meth]}", color=m_cols[meth], ms=3.5, lw=1.4,
                      label=f"{meth} (Mean {np.mean(ne_vals):.2f}% / Max {np.max(ne_vals):.2f}%)")
    ax_t.set_xlabel("x / L")
    ax_t.set_ylabel(r"Excl. $\sigma_{xx}$ NMAE (%)")
    ax_t.set_title("(a) Spatial Profile (50 Unseen Cantilever Cases)")
    ax_t.grid(True, which="both", ls="--", alpha=0.35)
    ax_t.legend(loc="best", **LEGEND_KW)

    bp_data = [
        [r["nmae_excl"] for r in oos_records["USS"]],
        [r["nmae_excl"] for r in oos_records["BCSS"]],
        [r["nmae_excl"] for r in oos_records["Greedy"]],
        [r["nmae_full"] for r in oos_records["USS"]],
        [r["nmae_full"] for r in oos_records["BCSS"]],
        [r["nmae_full"] for r in oos_records["Greedy"]],
    ]
    bp = ax_b.boxplot(
        bp_data,
        tick_labels=["USS\n(Excl.)", "BCSS\n(Excl.)", "Greedy\n(Excl.)",
                     "USS\n(Full)", "BCSS\n(Full)", "Greedy\n(Full)"],
        patch_artist=True,
    )
    box_cols = ["#f5b7b1", "#aed6f1", "#abebc6", "#c0392b", "#2980b9", "#27ae60"]
    for patch, c in zip(bp["boxes"], box_cols):
        patch.set_facecolor(c)
        patch.set_alpha(0.78)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.5)
    ax_b.set_ylabel(r"$\sigma_{xx}$ NMAE (%)")
    ax_b.set_title("(b) Statistical Distribution: Excl. (R>2h) vs. Full")
    ax_b.grid(True, axis="y", ls="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "Fig11_OutOfSpan_50Cases_Cantilever.png"))
    plt.close(fig)

    # Fig 12 (Sec. 3.4.2): 3-Panel Out-of-Span Generalization Across All 3 BCs
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8))
    for ax, ptag, bcn in zip(axes, ["(a)", "(b)", "(c)"], bc_names_3):
        x_n = oos_all_bcs[bcn]["x_oos"] / bm_dense.Lx
        recs_bc = oos_all_bcs[bcn]["records"]
        for meth in methods:
            ne_v = [max(r["nmae_excl"], 1e-12) for r in recs_bc[meth]]
            ax.semilogy(x_n, ne_v, f"-{m_mkrs[meth]}", color=m_cols[meth], ms=3.0, lw=1.35,
                        label=f"{meth} ({np.mean(ne_v):.2f}% / {np.max(ne_v):.2f}%)")
        ax.set_xlabel("x / L")
        ax.set_ylabel(r"Excl. $\sigma_{xx}$ NMAE (%)")
        ax.set_title(f"{ptag} {bcn}")
        ax.grid(True, which="both", ls="--", alpha=0.35)
        ax.legend(loc="best", **LEGEND_KW)
    fig.suptitle("50-Case Full-Span Generalization Across All Boundary Conditions (Dense)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(out_dir, "Fig12_All3BCs_OutOfSpan_Summary.png"))
    plt.close(fig)

    # ---------------------------------------------------------------------
    # 5. COMPUTATIONAL EXPENSE ANALYSIS (Sec. 3.5): Table 4, Figs 13 & 14
    # ---------------------------------------------------------------------
    print("\n[5/5] Computational Expense Analysis (Sec. 3.5): FOM vs. Method I vs. Dual-ROM (Dense Mesh)...")
    f_bench, _ = bm_dense.assemble_load_red(0.50 * bm_dense.Lx, -10.0, bc_cant)
    K_csr = bc_cant["K_red_csr"]
    N_REP = 5

    t_fom_solve = min([
        (lambda t0: (spla.spsolve(K_csr, f_bench), time.perf_counter() - t0)[1])(time.perf_counter())
        for _ in range(3)
    ])
    u_fom_b = bc_cant["solve_exact"](f_bench)
    t_fom_stress = min([
        (lambda t0: (bm_dense.recover_stress_exact(u_fom_b, bc_cant, use_cached_E=False), time.perf_counter() - t0)[1])(time.perf_counter())
        for _ in range(3)
    ])

    # Identical reduced rank r across Method I and Dual-ROM (Methods II-IV)
    Phi_b, K_rom_b, Psi_b = rom_cant_greedy["Phi"], rom_cant_greedy["K_rom"], rom_cant_greedy["Psi"]
    r_bench = rom_cant_greedy["rank"]
    t_rom_solve = min([
        (lambda t0: (Phi_b @ np.linalg.solve(K_rom_b, Phi_b.T @ f_bench), time.perf_counter() - t0)[1])(time.perf_counter())
        for _ in range(N_REP)
    ])
    alpha_b = np.linalg.solve(K_rom_b, Phi_b.T @ f_bench)
    u_rom_b = Phi_b @ alpha_b

    t_m1_stress = min([
        (lambda t0: (bm_dense.recover_stress_exact(u_rom_b, bc_cant, use_cached_E=False), time.perf_counter() - t0)[1])(time.perf_counter())
        for _ in range(3)
    ])
    t_dual_stress = min([
        (lambda t0: ((Psi_b @ alpha_b).reshape((-1, 6)), time.perf_counter() - t0)[1])(time.perf_counter())
        for _ in range(N_REP)
    ])

    t_fom_tot = t_fom_solve + t_fom_stress
    t_m1_tot = t_rom_solve + t_m1_stress
    t_dual_tot = t_rom_solve + t_dual_stress

    s_solve = t_fom_solve / max(t_rom_solve, 1e-9)
    s_m1_stress = t_fom_stress / max(t_m1_stress, 1e-9)
    s_dual_stress = t_fom_stress / max(t_dual_stress, 1e-9)
    s_m1_tot = t_fom_tot / max(t_m1_tot, 1e-9)
    s_dual_tot = t_fom_tot / max(t_dual_tot, 1e-9)

    print(f"   Full-Order FEM ({bm_dense.num_dof:,} DOFs) : Solve={t_fom_solve:.4f}s | Stress={t_fom_stress:.4f}s | Total={t_fom_tot:.4f}s")
    print(f"   Method I (r={r_bench})          : Solve={t_rom_solve:.5f}s | Stress={t_m1_stress:.4f}s | Total={t_m1_tot:.4f}s | S_tot={s_m1_tot:.1f}x")
    print(f"   Dual-ROM (r={r_bench})          : Solve={t_rom_solve:.5f}s | Stress={t_dual_stress:.5f}s | Total={t_dual_tot:.5f}s | S_tot={s_dual_tot:.1f}x")
    print(f"   Offline Training (Cantilever Dense): USS={dense_train_times['Cantilever']['USS']:.2f}s | "
          f"BCSS={dense_train_times['Cantilever']['BCSS']:.2f}s | Greedy={dense_train_times['Cantilever']['Greedy']:.2f}s")

    excel_sheets["Table4_Timing_Speedup"] = (
        ["Model", "DOFs_or_Rank", "Solve_s", "Stress_s", "Total_s",
         "S_solve_x", "S_stress_x", "S_total_x", "Offline_Train_Cantilever_s"],
        [
            ["Full-Order FEM (FOM)", f"{bm_dense.num_dof:,} DOFs", t_fom_solve, t_fom_stress, t_fom_tot,
             1.0, 1.0, 1.0, round(bm_dense.assembly_time, 4)],
            ["Method I (Disp.-Only ROM)", f"r = {r_bench}", t_rom_solve, t_m1_stress, t_m1_tot,
             s_solve, s_m1_stress, s_m1_tot, round(dense_train_times["Cantilever"]["USS"], 4)],
            ["Dual-ROM (Methods II–IV)", f"r = {r_bench}", t_rom_solve, t_dual_stress, t_dual_tot,
             s_solve, s_dual_stress, s_dual_tot, round(dense_train_times["Cantilever"]["Greedy"], 4)],
        ],
    )

    # Fig 13 (Sec. 3.5): Wall-Clock Execution Time (Log Scale + Value Labels)
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    cats = ["FOM", "Method I", "Dual-ROM"]
    x_c = np.arange(len(cats))
    solve_ts = [t_fom_solve, t_rom_solve, t_rom_solve]
    stress_ts = [t_fom_stress, t_m1_stress, t_dual_stress]
    b_sv = ax.bar(x_c - 0.18, solve_ts, 0.34, color="#2980b9", edgecolor="#1a1a1a", lw=0.5, label="Online Solve")
    b_st = ax.bar(x_c + 0.18, stress_ts, 0.34, color="#e67e22", edgecolor="#1a1a1a", lw=0.5, label="Stress Recovery")
    ax.set_yscale("log")
    t_min_v = min(solve_ts + stress_ts)
    t_max_v = max(solve_ts + stress_ts)
    ax.set_ylim(t_min_v * 0.45, t_max_v * 3.2)
    for bar in list(b_sv) + list(b_st):
        h = bar.get_height()
        lbl_t = f"{h*1e3:.2f} ms" if h < 0.05 else f"{h:.3f} s"
        ax.text(bar.get_x() + bar.get_width() / 2, h * 1.18, lbl_t,
                ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x_c)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Wall-Clock Time (s)")
    ax.set_title(f"Online Execution Time ({bm_dense.num_dof:,} DOFs, r = {r_bench})")
    ax.grid(True, which="both", axis="y", ls="--", alpha=0.35)
    ax.legend(loc="best", **LEGEND_KW)
    fig.savefig(os.path.join(out_dir, "Fig13_WallClock_Timing_Comparison.png"))
    plt.close(fig)

    # Fig 14 (Sec. 3.5): Speedup Breakdown (Log Scale so ~1x, ~100x, and >1,000x are all crystal clear)
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    stages = ["Solve", "Stress Recovery", "Total"]
    x_s = np.arange(len(stages))
    m1_sp = [s_solve, s_m1_stress, s_m1_tot]
    dual_sp = [s_solve, s_dual_stress, s_dual_tot]
    b1 = ax.bar(x_s - 0.18, m1_sp, 0.34, color="#7f8c8d", edgecolor="#1a1a1a", lw=0.5, label="Method I (Disp.-Only)")
    b2 = ax.bar(x_s + 0.18, dual_sp, 0.34, color="#27ae60", edgecolor="#1a1a1a", lw=0.5, label="Dual-ROM (Methods II–IV)")
    ax.set_yscale("log")
    y_top_s = max(max(m1_sp + dual_sp) * 3.0, 20.0)
    ax.set_ylim(0.5, y_top_s)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h * 1.18, f"{h:,.1f}×",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x_s)
    ax.set_xticklabels(stages)
    ax.set_ylabel("Speedup vs. FOM (×)")
    ax.set_title(f"Online Speedup Breakdown ({bm_dense.num_dof:,} DOFs, r = {r_bench})")
    ax.grid(True, which="both", axis="y", ls="--", alpha=0.35)
    ax.legend(loc="best", **LEGEND_KW)
    fig.savefig(os.path.join(out_dir, "Fig14_Speedup_Breakdown.png"))
    plt.close(fig)

    # ---------------------------------------------------------------------
    # 6. SUPPLEMENTARY MATERIAL (Sections S1-S4): Tables S1-S2 & Figs S1-S4
    # ---------------------------------------------------------------------
    run_supplementary_benchmarks(
        out_dir=out_dir,
        bm_light=bm_light,
        bm_med=bm_med,
        bm_dense=bm_dense,
        t_fom_online=t_fom_tot,
        t_rom_online=t_dual_tot,
        excel_sheets=excel_sheets,
    )

    # ---------------------------------------------------------------------
    # EXPORT ALL TABLES & FIGURE DATA TO SINGLE EXCEL WORKBOOK (.xlsx)
    # ---------------------------------------------------------------------
    xlsx_path = os.path.join(out_dir, "Manuscript_All_Figure_Data.xlsx")
    xlsx_path = save_all_figure_data_xlsx(xlsx_path, excel_sheets)

    gc.collect()
    print("\n" + "=" * 75)
    print(f" ALL FIGURES & EXCEL TABLES GENERATED in {time.perf_counter() - t_total_start:.1f}s")
    print(f" Excel Workbook : {os.path.abspath(xlsx_path)}")
    print(f" Sheets Exported ({len(excel_sheets)}): {', '.join(excel_sheets.keys())}")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate all Dual-Basis ROM manuscript figures & Excel (.xlsx) datasets.")
    parser.add_argument(
        "--mode", choices=["quick", "full", "supp"], default="quick",
        help="'quick' runs fast 3-tier verification; 'full' runs exact Light/Medium/Dense + Supplementary S1-S4; 'supp' runs Supplementary S1-S4 only."
    )
    parser.add_argument("--out", default="manuscript_figures", help="Output folder for PNG figures and .xlsx workbook.")
    args = parser.parse_args()
    if args.mode == "supp":
        run_supplementary_benchmarks(out_dir=args.out)
    else:
        run_all_benchmarks(mode=args.mode, out_dir=args.out)

