"""
Dual-Basis ROM Framework for 3D Structural Bending Analysis
===========================================================
This script implements the Dual-Basis Reduced-Order Modeling (Dual-ROM)
framework with Uniform (USS), Boundary-Clustered (BCSS), and Exact
Strain-Energy-Norm Greedy snapshot sampling, featuring offline precomputed
modal nodal stress vectors for real-time online stress recovery.

Author: CSE Lab
Version: 1.2.0
License: MIT
"""

import os
os.environ["QT_API"] = "pyqt6"

import sys
import gc
import time
import traceback

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import scipy.sparse.linalg as spla
import pyvista as pv
from pyvistaqt import QtInteractor

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QFormLayout, QPushButton, QMessageBox,
    QLabel, QLineEdit, QComboBox, QTextEdit, QSlider, QCheckBox, QSplitter,
    QSizePolicy, QStackedWidget, QProgressDialog
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


# =========================================================================
# OFFLINE STUDIO (MODULE 1) - WORKFLOW TREE INTERFACE
# =========================================================================
class OfflinePreparationStudio(QMainWindow):
    """Main Offline FEM / Dual-ROM Validation Studio utilizing a 6-step Workflow Tree."""

    def closeEvent(self, event):
        """Cleanly shut down all PyVista OpenGL windows to prevent handle errors on exit."""
        pyvista_plotters = ['UIAxes', 'UIAxes2', 'UIAxes3', 'UIAxes5', 'UIAxes6', 'UIAxes9', 'UIAxes10', 'UIAxes11']
        for plotter_name in pyvista_plotters:
            if hasattr(self, plotter_name):
                plotter = getattr(self, plotter_name)
                if plotter is not None:
                    try:
                        plotter.close()
                    except Exception:
                        pass
        event.accept()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Dual-Basis ROM Studio (USS / BCSS / Greedy)")
        self.setGeometry(100, 100, 1400, 900)

        self.geometry = {'Lx': 0.5, 'Ly': 0.015, 'Lz': 0.005}
        self.material = {'E': 68e9, 'nu': 0.30, 'rho': 7850}
        self.mesh_params = {'nx': 50, 'ny': 5, 'nz': 5}
        self.settings = {'Integration': '14point'}
        self.element_type = 'Hexa20'
        self.beam_type = 'Cantilever'
        self.node_coords = None; self.element_connectivity = None; self.mesh_info = {}
        self.bc_info = {}; self.loads = {}
        self.K_global = None; self.F_global = None; self.K_reduced = None; self.F_reduced = None
        self.D_mat = None; self.B_global = None; self.U_full = None
        self.Sigma_Final2 = None
        self.sigma_gauss_all = None
        self.Phi = None; self.Phi_nodal_stress = None; self.K_rom = None
        self.BC = {}
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        
        # --- ANSYS WORKBENCH LAYOUT ---
        self.main_layout = QHBoxLayout(self.central_widget)
        
        # 1. Left Sidebar: Workflow Tree
        self.sidebar_widget = QWidget()
        self.sidebar_widget.setFixedWidth(200)
        self.sidebar_layout = QVBoxLayout(self.sidebar_widget)
        self.sidebar_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        lbl_proj = QLabel("<b>Project Schematic</b>")
        lbl_proj.setFont(QFont("Arial", 14))
        self.sidebar_layout.addWidget(lbl_proj)
        
        # List of workflow buttons
        workflow_steps = [
            "1. Geometry & Meshing",
            "2. Loads & BC",
            "3. Solve Model",
            "4. Post-Processing",
            "5. ROM Training",
            "6. ROM Validation"
        ]
        
        self.step_buttons = []
        for i, step in enumerate(workflow_steps):
            btn = QPushButton(step)
            btn.setStyleSheet("""
                QPushButton { 
                    text-align: left; 
                    padding: 12px; 
                    background-color: #f8f9fa; 
                    border: 1px solid #dee2e6; 
                    border-radius: 5px; 
                    font-size: 11pt;
                    font-weight: 500;
                    color: #2c3e50;
                }
                QPushButton:hover { 
                    background-color: #e9ecef; 
                    border: 1px solid #adb5bd;
                }
                QPushButton:checked { 
                    background-color: #0d6efd; 
                    color: white; 
                    font-weight: bold;
                    border: 1px solid #0d6efd;
                }
            """)
            btn.setCheckable(True)
            if i == 0: btn.setChecked(True)
            
            # Connect the button click to change the stacked widget page
            btn.clicked.connect(lambda checked, idx=i: self.switch_workflow_step(idx))
            self.step_buttons.append(btn)
            self.sidebar_layout.addWidget(btn)
            
        # --- Explicit Clear All Data Button ---
        self.sidebar_layout.addStretch()
        self.btn_clear_data = QPushButton("🗑️ Clear Entire Project")
        self.btn_clear_data.setStyleSheet("""
            QPushButton { 
                background-color: #dc3545; 
                color: white; 
                padding: 12px; 
                border-radius: 5px; 
                font-weight: bold; 
                font-size: 10pt;
                border: 1px solid #bb2d3b;
            }
            QPushButton:hover { 
                background-color: #bb2d3b; 
            }
        """)
        self.btn_clear_data.clicked.connect(self.clear_all_project_data)
        self.sidebar_layout.addWidget(self.btn_clear_data)
            
        # 2. Right Area: Stacked Widget (The Content)
        self.stacked_widget = QStackedWidget()
        self.main_layout.addWidget(self.sidebar_widget)
        self.main_layout.addWidget(self.stacked_widget, stretch=1)
        
        self.build_ui()

    def switch_workflow_step(self, index):
        """Changes the active panel and updates button styles."""
        for i, btn in enumerate(self.step_buttons):
            btn.setChecked(i == index)
        self.stacked_widget.setCurrentIndex(index)

    def build_ui(self):
        """Builds all panels and adds them to the Stacked Widget instead of Tabs."""
        self.stacked_widget.addWidget(self.create_panel1_geometry())
        self.stacked_widget.addWidget(self.create_panel2_load_bc())
        self.stacked_widget.addWidget(self.create_panel3_solve())
        self.stacked_widget.addWidget(self.create_panel4_post_processing())
        self.stacked_widget.addWidget(self.create_panel5_rom_training())
        self.stacked_widget.addWidget(self.create_panel6_rom_validation())

    @staticmethod
    def m_to_mm(value_m):
        return value_m * 1000.0

    @staticmethod
    def mm_to_m(value_mm):
        return value_mm / 1000.0

    @staticmethod
    def pa_to_mpa(value_pa):
        return value_pa / 1e6

    @staticmethod
    def mpa_to_pa(value_mpa):
        return value_mpa * 1e6

    def lock_ui(self):
        self.central_widget.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)

    def unlock_ui(self):
        self.central_widget.setEnabled(True)
        QApplication.restoreOverrideCursor()    

    # =========================================================================
    # MEMORY CLEARING LOGIC (CRASH PREVENTION)
    # =========================================================================
    def clear_downstream_data(self, stage):
        """Cascading memory flush. Wipes matrices from RAM based on what you cleared."""
        if stage == 'mesh':
            self.K_global = None; self.F_global = None; self.D_mat = None; self.B_global = None
        if stage in ['mesh', 'bc']:
            self.K_reduced = None; self.F_reduced = None
        if stage in ['mesh', 'bc', 'solve']:
            self.U_full = None; self.Sigma_Final2 = None
        if stage in ['mesh', 'bc', 'solve', 'rom_train']:
            self.Phi = None; self.Phi_nodal_stress = None; self.K_rom = None

    def clear_all_project_data(self):
        """Triggered by the red sidebar button to flush absolutely everything."""
        reply = QMessageBox.question(self, 'Clear Data', 'Clear all project memory and graphics?', QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if reply == QMessageBox.StandardButton.Yes:
            self.clear_downstream_data('mesh')
            self.node_coords = None; self.element_connectivity = None
            
            # Wipe all graphics
            self.action_clear_panel1()
            self.action_clear_panel2()
            self.action_clear_panel4()
            self.action_clear_panel5()
            self.action_clear_panel6()
            
            # Force garbage collection
            gc.collect()
    
    def clear_rom_memory(self):
        """MEMORY FIX: Clears ROM-related data before retraining to prevent crashes on repeated cycles."""
        self.Phi = None
        self.Phi_full = None
        self.S_disp = None
        self.cum_energy_disp = None
        self.energy_variance = None
        self.Phi_nodal_stress = None
        self.K_rom = None
        self.SnapshotMatrix = None
        gc.collect()  # Force immediate garbage collection
        
        msg = "ROM data cleared from memory.\nSafe to retrain with heavy mesh density."
        QMessageBox.information(None, "Memory Cleared", msg)

    # --- DEDICATED PANEL GRAPHICS CLEAR ACTIONS ---
    def action_clear_panel1(self):
        self.UIAxes.clear(); self.UIAxes.add_axes(); self.UIAxes.update()
        self.UIAxes2.clear(); self.UIAxes2.add_axes(); self.UIAxes2.update()
        self.clear_downstream_data('mesh')

    def action_clear_panel2(self):
        self.UIAxes3.clear(); self.UIAxes3.add_axes(); self.UIAxes3.update()
        self.UIAxes4.clear(); self.canvas_forces.draw_idle()
        self.clear_downstream_data('bc')

   
    def action_clear_panel4(self):
        self.UIAxes5.clear(); self.UIAxes5.add_axes(); self.UIAxes5.update()
        self.UIAxes6.clear(); self.UIAxes6.add_axes(); self.UIAxes6.update()

    def action_clear_panel5(self):
        self.fig_svd.clf(); self.UIAxes8.draw_idle()
        self.clear_downstream_data('rom_train')

    def action_clear_panel6(self):
        self.UIAxes9.clear(); self.UIAxes9.add_axes(); self.UIAxes9.update()
        self.UIAxes10.clear(); self.UIAxes10.add_axes(); self.UIAxes10.update()
        self.UIAxes11.clear(); self.UIAxes11.add_axes(); self.UIAxes11.update()

    # =========================================================================
    # UI PANELS 1-6
    # =========================================================================
    def create_panel1_geometry(self):
        panel = QWidget(); layout = QHBoxLayout(panel)
        left = QWidget(); form = QFormLayout(left)
        
        self.LmEditField = QLineEdit(f"{self.m_to_mm(self.geometry['Lx']):g}"); form.addRow("L (mm):", self.LmEditField)
        self.wmEditField = QLineEdit(f"{self.m_to_mm(self.geometry['Ly']):g}"); form.addRow("w (mm):", self.wmEditField)
        self.HmEditField = QLineEdit(f"{self.m_to_mm(self.geometry['Lz']):g}"); form.addRow("H (mm):", self.HmEditField)
        
        btn_vis = QPushButton("Visualize Geometry"); btn_vis.clicked.connect(self.VasulizeGeometryButtonPushed)
        form.addRow(btn_vis)

        self.EPaEditField = QLineEdit(f"{self.pa_to_mpa(self.material['E']):g}"); form.addRow("E (MPa):", self.EPaEditField)
        self.NuEditField = QLineEdit(str(self.material['nu'])); form.addRow("Nu:", self.NuEditField)
        self.rhokgm3EditField = QLineEdit(str(self.material['rho'])); form.addRow("rho (kg/m^3):", self.rhokgm3EditField)

        self.EsizexEditField = QLineEdit(str(self.mesh_params['nx'])); form.addRow("Esize.x:", self.EsizexEditField)
        self.EsizeyEditField = QLineEdit(str(self.mesh_params['ny'])); form.addRow("Esize.y:", self.EsizeyEditField)
        self.EsizezEditField = QLineEdit(str(self.mesh_params['nz'])); form.addRow("Esize.z:", self.EsizezEditField)
        
        self.Element_typeDropDown = QComboBox()
        self.Element_typeDropDown.addItems(["Hexa8", "Hexa20"])
        self.Element_typeDropDown.setCurrentText(self.element_type)
        form.addRow("Element_type:", self.Element_typeDropDown)
        
        self.IntpointDropDown = QComboBox()
        self.IntpointDropDown.addItems(["Full", "Reduce", "14point"])
        self.IntpointDropDown.setCurrentText(self.settings['Integration'])
        form.addRow("Int point:", self.IntpointDropDown)
        
        btn_mesh = QPushButton("Meshing"); btn_mesh.clicked.connect(self.MeshingButtonPushed)
        form.addRow(btn_mesh)
        
        # --- NEW: Improved Clear Graphics Button ---
        btn_clear = QPushButton("🗑️ Clear Geometry & Mesh")
        btn_clear.setStyleSheet("background-color: #7f8c8d; color: white; font-weight: bold;")
        btn_clear.clicked.connect(self.action_clear_panel1)
        form.addRow(btn_clear)
        
        self.MeshinfoTextArea = QTextEdit(); self.MeshinfoTextArea.setReadOnly(True)
        form.addRow("Mesh info:", self.MeshinfoTextArea)
        
        right = QSplitter(Qt.Orientation.Vertical)
        self.UIAxes = QtInteractor(right); right.addWidget(self.UIAxes) 
        self.UIAxes2 = QtInteractor(right); right.addWidget(self.UIAxes2) 
        
        layout.addWidget(left, 1); layout.addWidget(right, 3)
        return panel

    def create_panel2_load_bc(self):
        panel = QWidget(); layout = QVBoxLayout(panel) 
        top_widget = QWidget(); top_layout = QHBoxLayout(top_widget)
        
        vbox_beam = QVBoxLayout()
        vbox_beam.addWidget(QLabel("<b>Beam Type:</b>"))
        self.BeamTypeDropDown = QComboBox(); self.BeamTypeDropDown.addItems(["Cantilever", "Fixed-Fixed", "Simply Supported"])
        vbox_beam.addWidget(self.BeamTypeDropDown); top_layout.addLayout(vbox_beam)
        
        vbox_pos = QVBoxLayout()
        beam_len = self.geometry.get('Lx', 1.0) if hasattr(self, 'geometry') else 1.0
        start_pos = (50 / 100.0) * beam_len
        self.lbl_load_pos = QLabel(f"<b>Load Position:</b><br><span style='color:blue;'>{self.m_to_mm(start_pos):.1f} mm</span>")
        vbox_pos.addWidget(self.lbl_load_pos)
        
        self.LoadPositionSlider = QSlider(Qt.Orientation.Horizontal)
        self.LoadPositionSlider.setMinimum(0); self.LoadPositionSlider.setMaximum(100); self.LoadPositionSlider.setValue(50)
        self.LoadPositionSlider.setMinimumWidth(200); self.LoadPositionSlider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.LoadPositionSlider.valueChanged.connect(
            lambda v: self.lbl_load_pos.setText(f"<b>Load Position:</b><br><span style='color:blue;'>{self.m_to_mm((v/100.0) * (self.geometry.get('Lx', 1.0) if hasattr(self, 'geometry') else 1.0)):.1f} mm</span>")
        )
        vbox_pos.addWidget(self.LoadPositionSlider); top_layout.addLayout(vbox_pos)
        
        vbox_val = QVBoxLayout(); vbox_val.addWidget(QLabel("<b>Load Value (N):</b>"))
        self.LoadValueNEditField = QLineEdit("-10"); self.LoadValueNEditField.setFixedWidth(80)
        vbox_val.addWidget(self.LoadValueNEditField); top_layout.addLayout(vbox_val)
        
        vbox_apply = QVBoxLayout(); self.GravitationalForceSwitch = QCheckBox("Enable Gravity"); vbox_apply.addWidget(self.GravitationalForceSwitch)
        btn_apply = QPushButton("Apply Load & BC"); btn_apply.setStyleSheet("font-weight: bold; padding: 6px; background-color: #2b5797; color: white;")
        btn_apply.clicked.connect(self.ApplyLoadButtonPushed)
        vbox_apply.addWidget(btn_apply)
        
        # --- NEW: Improved Clear Graphics Button ---
        btn_clear = QPushButton("🗑️ Clear Load Visuals")
        btn_clear.setStyleSheet("background-color: #7f8c8d; color: white; font-weight: bold; padding: 6px;")
        btn_clear.clicked.connect(self.action_clear_panel2)
        vbox_apply.addWidget(btn_clear)
        
        top_layout.addLayout(vbox_apply)
        
        vbox_info = QVBoxLayout(); vbox_info.addWidget(QLabel("<b>Matrix Info:</b>"))
        self.MatrixSizeTextArea = QTextEdit(); self.MatrixSizeTextArea.setReadOnly(True); self.MatrixSizeTextArea.setStyleSheet("font-family: Courier; font-size: 12pt; background-color: #f4f4f4;")
        self.MatrixSizeTextArea.setMaximumHeight(45); self.MatrixSizeTextArea.setFixedWidth(150); vbox_info.addWidget(self.MatrixSizeTextArea)
        top_layout.addLayout(vbox_info); layout.addWidget(top_widget, 0)
        
        bottom_splitter = QSplitter(Qt.Orientation.Vertical)
        self.UIAxes3 = QtInteractor(bottom_splitter); bottom_splitter.addWidget(self.UIAxes3)
        self.fig_forces = Figure(); self.UIAxes4 = self.fig_forces.add_subplot(111); self.canvas_forces = FigureCanvas(self.fig_forces)
        bottom_splitter.addWidget(self.canvas_forces); bottom_splitter.setSizes([700, 300]) 
        layout.addWidget(bottom_splitter, 1)
        return panel

    def create_panel3_solve(self):
        panel = QWidget(); layout = QVBoxLayout(panel)
        btn_solve = QPushButton("Solve"); btn_solve.clicked.connect(self.SolveButtonPushed)
        self.ComputationalInfromationTextArea = QTextEdit(); self.ComputationalInfromationTextArea.setReadOnly(True)
        layout.addWidget(btn_solve); layout.addWidget(QLabel("Computational Information:")); layout.addWidget(self.ComputationalInfromationTextArea)
        return panel

    def create_panel4_post_processing(self):
        panel = QWidget(); layout = QVBoxLayout(panel)
        top_widget = QWidget(); top_layout = QHBoxLayout(top_widget)
        
        top_layout.addWidget(QLabel("<b>Stress Type:</b>")); self.TypeofStressesDropDown = QComboBox(); self.TypeofStressesDropDown.addItems(["Sigma_xx", "Sigma_yy", "Sigma_zz", "Tau_xy", "Tau_yz", "Tau_zx"]); top_layout.addWidget(self.TypeofStressesDropDown)
        top_layout.addWidget(QLabel("<b>Failure Method:</b>")); self.MethodDropDown = QComboBox(); self.MethodDropDown.addItems(["Von Mises", "Max Principal", "Max Shear (Tresca)"]); top_layout.addWidget(self.MethodDropDown)
        top_layout.addWidget(QLabel("<b>Display:</b>")); self.DisplayChoiceDropDown = QComboBox(); self.DisplayChoiceDropDown.addItems(["FS", "Stress"]); top_layout.addWidget(self.DisplayChoiceDropDown)
        top_layout.addWidget(QLabel("<b>Yield (MPa):</b>")); self.YieldStrengthMpaEditField = QLineEdit("250"); self.YieldStrengthMpaEditField.setFixedWidth(60); top_layout.addWidget(self.YieldStrengthMpaEditField)
        top_layout.addWidget(QLabel("<b>Scale:</b>")); self.ScaleFactorEditField = QLineEdit("5"); self.ScaleFactorEditField.setFixedWidth(60); top_layout.addWidget(self.ScaleFactorEditField)
        top_layout.addSpacing(20)
        
        btn_plot = QPushButton("Open PostProcessing")
        btn_plot.setStyleSheet("font-weight: bold; padding: 10px 20px; background-color: #2b5797; color: white; border-radius: 4px;")
        btn_plot.clicked.connect(self.OpenPostProcessingButtonPushed)
        top_layout.addWidget(btn_plot)
        
        # --- NEW: Improved Clear Graphics Button ---
        btn_clear = QPushButton("🗑️ Clear Graphics")
        btn_clear.setStyleSheet("background-color: #7f8c8d; color: white; font-weight: bold; padding: 10px 20px; border-radius: 4px;")
        btn_clear.clicked.connect(self.action_clear_panel4)
        top_layout.addWidget(btn_clear)
        
        layout.addWidget(top_widget, 0) 
        
        bottom_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.UIAxes5 = QtInteractor(bottom_splitter); bottom_splitter.addWidget(self.UIAxes5)
        self.UIAxes6 = QtInteractor(bottom_splitter); bottom_splitter.addWidget(self.UIAxes6)
        bottom_splitter.setSizes([500, 500]); layout.addWidget(bottom_splitter, 1) 
        return panel

    def create_panel5_rom_training(self):
        panel = QWidget(); layout = QVBoxLayout(panel)
        input_layout = QHBoxLayout()
        input_layout.addWidget(QLabel("<b>Number of Snapshots:</b>"))
        self.num_snapshotsEditField = QLineEdit("12"); self.num_snapshotsEditField.setFixedWidth(60)
        input_layout.addWidget(self.num_snapshotsEditField)
        
        input_layout.addWidget(QLabel("<b>Disp Modes:</b>"))
        self.disp_modeEditField = QLineEdit("Auto"); self.disp_modeEditField.setFixedWidth(60)
        self.disp_modeEditField.setToolTip("Enter number of displacement modes to retain (e.g. 5, 8) or 'Auto' to use energy threshold recommendation.")
        input_layout.addWidget(self.disp_modeEditField)
        
        self.SnapshotMethodDropDown = QComboBox(); self.SnapshotMethodDropDown.addItems(["USS", "BCSS", "Greedy"])
        input_layout.addWidget(QLabel("<b>Snapshot Method:</b>")); input_layout.addWidget(self.SnapshotMethodDropDown)
        
        self.BCSSBoundaryDropDown = QComboBox(); self.BCSSBoundaryDropDown.addItems(["Cantilever", "Fixed-Fixed"])
        input_layout.addWidget(QLabel("<b>BCSS Boundary:</b>")); input_layout.addWidget(self.BCSSBoundaryDropDown)
        self.SnapshotMethodDropDown.currentIndexChanged.connect(self._update_snapshot_controls)
        self._update_snapshot_controls()
        input_layout.addStretch()
        
        # --- MEMORY FIX: Clear ROM data before retraining ---
        btn_clear_rom = QPushButton("🧹 Clear ROM Memory")
        btn_clear_rom.setStyleSheet("background-color: #e74c3c; color: white; font-weight: bold; padding: 10px 15px; border-radius: 5px;")
        btn_clear_rom.clicked.connect(self.clear_rom_memory)
        input_layout.addWidget(btn_clear_rom)
        
        btn_train = QPushButton("Start ROM Training")
        btn_train.setStyleSheet("font-weight: bold; padding: 10px 20px; background-color: #2b5797; color: white; border-radius: 5px;")
        btn_train.clicked.connect(self.TrainButtonPushed); input_layout.addWidget(btn_train)
        
        btn_reconstruct = QPushButton("⚡ Reconstruct ROM")
        btn_reconstruct.setStyleSheet("font-weight: bold; padding: 10px 15px; background-color: #27ae60; color: white; border-radius: 5px;")
        btn_reconstruct.setToolTip("Fast update ROM basis parameters, stiffness matrix projection, and stress modes for user-defined Disp Modes without re-solving snapshots.")
        btn_reconstruct.clicked.connect(self.ReconstructROMButtonPushed); input_layout.addWidget(btn_reconstruct)
        
        # --- NEW: Improved Clear Graphics Button ---
        btn_clear = QPushButton("🗑️ Clear SVD Plot")
        btn_clear.setStyleSheet("background-color: #7f8c8d; color: white; font-weight: bold; padding: 10px 20px; border-radius: 5px;")
        btn_clear.clicked.connect(self.action_clear_panel5)
        input_layout.addWidget(btn_clear)
        
        layout.addLayout(input_layout)
        
        layout.addWidget(QLabel("<b>Training Log & Time:</b>"))
        self.TrainningTimeTextArea = QTextEdit(); self.TrainningTimeTextArea.setReadOnly(True)
        self.TrainningTimeTextArea.setStyleSheet("font-family: Courier; font-size: 12pt; background-color: #f4f4f4;")
        self.TrainningTimeTextArea.setMaximumHeight(150); layout.addWidget(self.TrainningTimeTextArea)
        
        layout.addWidget(QLabel("<b>ROM Invariance (Singular Value Decomposition)</b>"))
        self.fig_svd = Figure(); self.UIAxes8 = FigureCanvas(self.fig_svd); layout.addWidget(self.UIAxes8)
        return panel

    def create_panel6_rom_validation(self):
        panel = QWidget(); layout = QHBoxLayout(panel)
        left = QWidget(); form = QFormLayout(left)

        self.ValidationLoadPositionSlider = QSlider(Qt.Orientation.Horizontal)
        self.ValidationLoadPositionSlider.setMinimum(0); self.ValidationLoadPositionSlider.setMaximum(100); self.ValidationLoadPositionSlider.setValue(50) 
        start_pos = (50 / 100.0) * self.geometry['Lx']
        self.lbl_load_pos_val = QLabel(f"<b>Load Position:</b><br><span style='color:blue;'>{self.m_to_mm(start_pos):.1f} mm</span>")
        self.ValidationLoadPositionSlider.valueChanged.connect(
            lambda v: self.lbl_load_pos_val.setText(f"<b>Load Position:</b><br><span style='color:blue;'>{self.m_to_mm((v/100.0) * self.geometry['Lx']):.1f} mm</span>")
        )
        form.addRow(self.lbl_load_pos_val, self.ValidationLoadPositionSlider)

        self.ValidationLoadNEditField = QLineEdit("-10"); form.addRow("Validation Load (N):", self.ValidationLoadNEditField)
        
        self.TypeofStressesDropDown_2 = QComboBox(); self.TypeofStressesDropDown_2.addItems(['Sigma_xx', 'Sigma_yy', 'Sigma_zz', 'Tau_xy', 'Tau_yz', 'Tau_zx'])
        form.addRow("Type of Stresses:", self.TypeofStressesDropDown_2)

        self.CheckAccuracyButton = QPushButton("Check Accuracy (FEM vs ROM)")
        self.CheckAccuracyButton.setStyleSheet("font-weight: bold; padding: 10px; background-color: #2b5797; color: white;")
        self.CheckAccuracyButton.clicked.connect(self.CheckAccuracyButtonPushed)
        form.addRow(self.CheckAccuracyButton)

        # --- NEW: Improved Clear Graphics Button ---
        btn_clear_graphics = QPushButton("🗑️ Clear Accuracy Graphics")
        btn_clear_graphics.setStyleSheet("font-weight: bold; padding: 10px; background-color: #7f8c8d; color: white;")
        btn_clear_graphics.clicked.connect(self.action_clear_panel6)
        form.addRow(btn_clear_graphics)

        self.AccuracyResultsTextArea = QTextEdit(); self.AccuracyResultsTextArea.setReadOnly(True)
        self.AccuracyResultsTextArea.setStyleSheet("font-family: Courier; font-size: 12pt; background-color: #f4f4f4;")
        form.addRow(self.AccuracyResultsTextArea)


        right = QSplitter(Qt.Orientation.Horizontal)
        fem_widget = QWidget()
        fem_layout = QVBoxLayout(fem_widget)
        label_fem = QLabel("<b>FEM Stress</b>"); label_fem.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.UIAxes9 = QtInteractor(fem_widget)
        fem_layout.addWidget(label_fem); fem_layout.addWidget(self.UIAxes9)
        right.addWidget(fem_widget)
        
        rom_widget = QWidget()
        rom_layout = QVBoxLayout(rom_widget)
        label_rom = QLabel("<b>ROM Stress</b>"); label_rom.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.UIAxes10 = QtInteractor(rom_widget)
        rom_layout.addWidget(label_rom); rom_layout.addWidget(self.UIAxes10)
        right.addWidget(rom_widget)

        nmae_widget = QWidget()
        nmae_layout = QVBoxLayout(nmae_widget)
        label_nmae = QLabel("<b>Abs Error / NMAE Contour</b>"); label_nmae.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.UIAxes11 = QtInteractor(nmae_widget)
        nmae_layout.addWidget(label_nmae); nmae_layout.addWidget(self.UIAxes11)
        right.addWidget(nmae_widget)

        layout.addWidget(left, 1); layout.addWidget(right, 3)
        return panel


    # =========================================================================
    # CORE MATH & PLOTTING FUNCTIONS
    # =========================================================================
    
    # =========================================================================
    # MATH BACKEND: GEOMETRY, MESHING, ASSEMBLY
    # =========================================================================
    def VasulizeGeometryButtonPushed(self):
        L = self.mm_to_m(float(self.LmEditField.text()))
        W = self.mm_to_m(float(self.wmEditField.text()))
        H = self.mm_to_m(float(self.HmEditField.text()))
        if L <= 0 or W <= 0 or H <= 0: return
        self.geometry = {'Lx': L, 'Ly': W, 'Lz': H}
        if hasattr(self, 'lbl_load_pos'):
            pos_m = (self.LoadPositionSlider.value() / 100.0) * self.geometry['Lx']
            self.lbl_load_pos.setText(f"<b>Load Position:</b><br><span style='color:blue;'>{self.m_to_mm(pos_m):.1f} mm</span>")
        if hasattr(self, 'lbl_load_pos_val'):
            pos_m = (self.ValidationLoadPositionSlider.value() / 100.0) * self.geometry['Lx']
            self.lbl_load_pos_val.setText(f"<b>Load Position:</b><br><span style='color:blue;'>{self.m_to_mm(pos_m):.1f} mm</span>")
        
        self.UIAxes.clear()
        box = pv.Box(bounds=(0, L, 0, W, 0, H))
        self.UIAxes.add_mesh(box, name='geom_box', color="lightblue", show_edges=True, opacity=0.4)
        
        if not hasattr(self.UIAxes, 'axes_widget_added'):
            self.UIAxes.add_axes()
            self.UIAxes.axes_widget_added = True
            
        self.UIAxes.reset_camera()
        self.UIAxes.update()

    def MeshingButtonPushed(self):
        self.material['E'] = self.mpa_to_pa(float(self.EPaEditField.text()))
        self.material['nu'] = float(self.NuEditField.text())
        self.material['rho'] = float(self.rhokgm3EditField.text())
        self.element_type = self.Element_typeDropDown.currentText()
        self.settings['Integration'] = self.IntpointDropDown.currentText()
        self.mesh_params['nx'] = int(self.EsizexEditField.text())
        self.mesh_params['ny'] = int(self.EsizeyEditField.text())
        self.mesh_params['nz'] = int(self.EsizezEditField.text())
        
        self.generate_mesh_3d()
        
        n_vis, vtk_type = 8, pv.CellType.HEXAHEDRON
            
        vis_connectivity = self.element_connectivity[:, :n_vis]
        cells_dict = {vtk_type: vis_connectivity}
        self.grid = pv.UnstructuredGrid(cells_dict, self.node_coords)
        
        self.UIAxes2.clear()
        self.UIAxes2.add_mesh(self.grid, name='mesh_geom', show_edges=True, color="lightblue", opacity=0.8)
        
        if not hasattr(self.UIAxes2, 'axes_widget_added'):
            self.UIAxes2.add_axes()
            self.UIAxes2.axes_widget_added = True
            
        self.UIAxes2.reset_camera()
        self.UIAxes2.update()
        
        self.MeshinfoTextArea.setText(f"Element Type: {self.element_type}\nTotal nodes: {self.mesh_info['num_nodes']}\nTotal elements: {self.mesh_info['num_elements']}")

    def generate_hexa8_mesh(self, Lx, Ly, Lz, nx, ny, nz):
        x = np.linspace(0, Lx, nx + 1)
        y = np.linspace(0, Ly, ny + 1)
        z = np.linspace(0, Lz, nz + 1)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        node_coords = np.column_stack((X.ravel(), Y.ravel(), Z.ravel()))
        
        elems = []
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    n1 = i*(ny+1)*(nz+1) + j*(nz+1) + k
                    n2 = (i+1)*(ny+1)*(nz+1) + j*(nz+1) + k
                    n3 = (i+1)*(ny+1)*(nz+1) + (j+1)*(nz+1) + k
                    n4 = i*(ny+1)*(nz+1) + (j+1)*(nz+1) + k
                    elems.append([n1, n2, n3, n4, n1+1, n2+1, n3+1, n4+1])
                    
        connectivity = np.array(elems, dtype=int)
        return node_coords, connectivity, {'num_nodes': len(node_coords), 'num_elements': len(connectivity), 'nodes_per_element': 8}

    def generate_hexa20_mesh(self, Lx, Ly, Lz, nx, ny, nz):
        hex8_nodes, hex8_conn, _ = self.generate_hexa8_mesh(Lx, Ly, Lz, nx, ny, nz)
        num_hex8 = len(hex8_conn)
        edge_map = {}; mid_node_counter = len(hex8_nodes); mid_nodes_list = []
        connectivity = np.zeros((num_hex8, 20), dtype=int)
        edges = np.array([[0,1], [1,2], [2,3], [3,0], [4,5], [5,6], [6,7], [7,4], [0,4], [1,5], [2,6], [3,7]])
        
        for e in range(num_hex8):
            corners = hex8_conn[e, :]
            mid_nodes = np.zeros(12, dtype=int)
            for edge_idx in range(12):
                n1, n2 = corners[edges[edge_idx, 0]], corners[edges[edge_idx, 1]]
                edge_key = tuple(sorted([n1, n2]))
                if edge_key in edge_map: mid_nodes[edge_idx] = edge_map[edge_key]
                else:
                    mid_nodes_list.append((hex8_nodes[n1] + hex8_nodes[n2]) / 2.0)
                    mid_nodes[edge_idx] = edge_map[edge_key] = mid_node_counter
                    mid_node_counter += 1
            connectivity[e, :8] = corners; connectivity[e, 8:] = mid_nodes
            
        node_coords = np.vstack((hex8_nodes, np.array(mid_nodes_list))) if mid_nodes_list else hex8_nodes
        return node_coords, connectivity, {'num_nodes': len(node_coords), 'num_elements': num_hex8, 'nodes_per_element': 20}

    def generate_mesh_3d(self):
        Lx, Ly, Lz = self.geometry['Lx'], self.geometry['Ly'], self.geometry['Lz']
        nx, ny, nz = self.mesh_params['nx'], self.mesh_params['ny'], self.mesh_params['nz']
        
        if self.element_type == 'Hexa8':
            self.node_coords, self.element_connectivity, self.mesh_info = self.generate_hexa8_mesh(Lx, Ly, Lz, nx, ny, nz)
        elif self.element_type == 'Hexa20':
            self.node_coords, self.element_connectivity, self.mesh_info = self.generate_hexa20_mesh(Lx, Ly, Lz, nx, ny, nz)
        else:
            raise ValueError(f"Unsupported element type: {self.element_type}. Supported: Hexa8, Hexa20.")
            
        self.mesh_info['element_type'] = self.element_type
   
    def ApplyLoadButtonPushed(self):
      # 1. Explicitly clear old large matrices
        self.K_global = None
        self.B_global = None
        gc.collect() # Manually force Python to free the RAM NOW

        self.lock_ui() 
        try:
            # CRITICAL FIX: Clear OLD ROM data before applying new BC to prevent state contamination
            # This prevents crashes when switching between different boundary conditions repeatedly
            self.Phi = None; self.Phi_nodal_stress = None; self.K_rom = None; self.SnapshotMatrix = None
            # Also clear B_global to prevent dense mesh memory bloat during repeated operations
            self.B_global = None
            gc.collect()
            
            if not hasattr(self, 'geometry') or 'Lx' not in self.geometry:
                QMessageBox.warning(None, "Missing Data", "Geometry not found! Please generate the mesh in Tab 1 first.")
                return

            load_pos_meters = (self.LoadPositionSlider.value() / 100.0) * self.geometry['Lx']
            P_val = float(self.LoadValueNEditField.text())
            
            if hasattr(self, 'define_loads_no_bc_3d'): self.loads = self.define_loads_no_bc_3d(self.node_coords)
            else: self.loads = {} 
                 
            if hasattr(self, 'define_loads_at_pos'):
                point_loads = self.define_loads_at_pos(load_pos_meters, P_val)
                self.loads['point_nodes'] = point_loads['point_nodes']
                self.loads['point_load_values'] = point_loads['point_load_values']

            dof_per_node = 3
            num_nodes = self.mesh_info['num_nodes']; num_elements = self.mesh_info['num_elements']
            num_dof = num_nodes * dof_per_node
            
            integration_type = self.settings.get('Integration', 'Full').lower()
            if self.element_type == 'Hexa8': num_gp = 8 if integration_type == 'full' else 1
            elif self.element_type == 'Hexa20': num_gp = 27 if integration_type == 'full' else (8 if integration_type=='reduce' else 14) 
            else: raise ValueError(f"Unknown element type: {self.element_type}")

            nodes_per_elem = self.mesh_info['nodes_per_element']
            entries_per_elem = (nodes_per_elem * dof_per_node)**2
            total_entries = num_elements * entries_per_elem
            entries_per_elemB = 6 * num_gp * (nodes_per_elem * dof_per_node)
            total_entriesB = num_elements * entries_per_elemB
            
            triplet_i = np.zeros(total_entries, dtype=np.int32); triplet_j = np.zeros(total_entries, dtype=np.int32); triplet_val = np.zeros(total_entries)
            self.F_global = np.zeros(num_dof)
            B_triplet_i = np.zeros(total_entriesB, dtype=np.int32); B_triplet_j = np.zeros(total_entriesB, dtype=np.int32); B_triplet_val = np.zeros(total_entriesB)

            curr_idx = 0; curr_idx_B = 0
            self.MatrixSizeTextArea.setText("Assembling...")
            QApplication.processEvents()
            
            for e in range(num_elements):
                element_nodes = self.element_connectivity[e, :]
                elem_coords = self.node_coords[element_nodes, :]
                
                elem_loads = self.prepare_element_loads_3d(self.loads, e, element_nodes, self.element_type) if hasattr(self, 'prepare_element_loads_3d') else {}
                Ke, Fe, self.D_mat, Be_all = self.compute_element_matrices_3d(self.element_type, elem_coords, elem_loads, self.settings)
                
                loc_array = np.repeat(element_nodes, 3) * 3 + np.tile([0, 1, 2], nodes_per_elem)
                rows, cols = np.meshgrid(loc_array, loc_array, indexing='ij')
                
                next_idx = curr_idx + entries_per_elem
                triplet_i[curr_idx:next_idx] = rows.ravel(); triplet_j[curr_idx:next_idx] = cols.ravel(); triplet_val[curr_idx:next_idx] = Ke.ravel()
                curr_idx = next_idx
                
                for g in range(num_gp):
                    row_start = (e * num_gp + g) * 6
                    global_rows = row_start + np.arange(6)
                    Be_gp = Be_all[g*6 : (g+1)*6, :]
                    mesh_R, mesh_C = np.meshgrid(global_rows, loc_array, indexing='ij')
                    num_vals = 6 * len(loc_array)
                    next_idx_B = curr_idx_B + num_vals
                    
                    B_triplet_i[curr_idx_B:next_idx_B] = mesh_R.ravel(); B_triplet_j[curr_idx_B:next_idx_B] = mesh_C.ravel(); B_triplet_val[curr_idx_B:next_idx_B] = Be_gp.ravel()
                    curr_idx_B = next_idx_B
                    
                self.F_global[loc_array] += Fe

            self.K_global = sp.coo_matrix((triplet_val, (triplet_i, triplet_j)), shape=(num_dof, num_dof)).tocsc()
            del triplet_i, triplet_j, triplet_val
            
            total_B_rows = num_elements * num_gp * 6
            self.B_global = sp.coo_matrix((B_triplet_val, (B_triplet_i, B_triplet_j)), shape=(total_B_rows, num_dof)).tocsc()
            del B_triplet_i, B_triplet_j, B_triplet_val
            self.Sigma_Final2 = None

            if 'point_nodes' in self.loads and len(self.loads['point_nodes']) > 0:
                for i, node_id in enumerate(self.loads['point_nodes']):
                    force_vec = self.loads['point_load_values'][:, i]
                    dof_indices = int(node_id) * 3 + np.array([0, 1, 2])
                    self.F_global[dof_indices] += force_vec

            self.MatrixSizeTextArea.setText(f"Total dof: {num_dof} x {num_dof}")

            self.beam_type = self.BeamTypeDropDown.currentText()
            if hasattr(self, 'boundary_conditions'):
                self.K_reduced, self.F_reduced, fixed_dofs, free_dofs = self.boundary_conditions(self.K_global, self.F_global, self.node_coords, self.beam_type)
            else:
                fixed_dofs = np.array([]); free_dofs = np.arange(num_dof)
                self.K_reduced = self.K_global; self.F_reduced = self.F_global

            self.bc_info = {'total_dofs': num_dof, 'fixed_dofs': len(fixed_dofs), 'free_dofs': len(free_dofs),
                            'fixed_dofs_indices': fixed_dofs, 'free_dofs_indices': free_dofs, 'fixed_dofs_values': np.zeros(len(fixed_dofs))}

            if hasattr(self, 'visualize_BC_3d'):
                self.visualize_BC_3d(self.node_coords, self.element_connectivity, self.element_type, self.mesh_info, self.bc_info, self.F_global, self.UIAxes3)
                
            if hasattr(self, 'update_load_bar_chart'):
                self.update_load_bar_chart(self.F_global, self.UIAxes4)
                
        except Exception as e:
            error_msg = f"Crash Prevented!\n\nError: {str(e)}\n\nTraceback:\n{traceback.format_exc()}"
            print(error_msg)
            QMessageBox.critical(None, "Application Error", error_msg)
        finally:
            self.unlock_ui() 
                
    def define_loads_no_bc_3d(self, node_coords):
        loads = {}
        if hasattr(self, 'GravitationalForceSwitch') and self.GravitationalForceSwitch.isChecked(): loads['BodyForceDir'] = np.array([0, 0, -9.81])
        else: loads['BodyForceDir'] = np.array([0, 0, 0])
        loads['traction_nodes'] = []
        loads['surface_traction_value'] = np.array([0, 0, 0])
        return loads

    def prepare_element_loads_3d(self, loads, e, element_nodes, element_type):
        elem_loads = {'BodyForceDir': [], 'SurfaceFaceID': [], 'SurfaceTraction': []}
        if 'BodyForceDir' in loads: elem_loads['BodyForceDir'] = loads['BodyForceDir']
        
        elem_type_lower = element_type.lower()
        if elem_type_lower == 'hexa8': face_defs = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
        elif elem_type_lower == 'hexa20': face_defs = [[0, 3, 2, 1, 11, 10, 9, 8], [4, 5, 6, 7, 12, 13, 14, 15], [0, 1, 5, 4, 8, 17, 12, 16], [1, 2, 6, 5, 9, 18, 13, 17], [2, 3, 7, 6, 10, 19, 14, 18], [3, 0, 4, 7, 11, 16, 15, 19]]
        else: raise ValueError(f'Element type {element_type} not supported')
            
        if 'traction_nodes' in loads and len(loads['traction_nodes']) > 0:
            for i, local_indices in enumerate(face_defs):
                global_nodes_on_face = element_nodes[local_indices]
                if np.all(np.isin(global_nodes_on_face, loads['traction_nodes'])):
                    elem_loads['SurfaceFaceID'].append(local_indices)
                    elem_loads['SurfaceTraction'].append(loads['surface_traction_value'])
                    
        return elem_loads
    
    def compute_element_matrices_3d(self, element_type, elem_coords, elem_loads, settings):
        type_lower = element_type.lower()
        if type_lower == 'hexa8': Ke, Fb, Fs, Fl, F_total, D, Be_all = self.Hexa8_Element_Routine(self.material, elem_coords, elem_loads, settings)
        elif type_lower == 'hexa20': Ke, Fb, Fs, Fl, F_total, D, Be_all = self.Hexa20_Element_Routine(self.material, elem_coords, elem_loads, settings)
        else: raise ValueError(f'Element type "{element_type}" not recognized.')
        return Ke, F_total, D, Be_all

    def Hexa8_Element_Routine(self, Material, Coord, Loads, Settings):
        Ke = np.zeros((24, 24)); Fb = np.zeros(24); Fs = np.zeros(24); Fl = np.zeros(24)
        Em = Material['E']; nu = Material['nu']
        D_const = Em / ((1 + nu) * (1 - 2 * nu))
        D = D_const * np.array([
            [1-nu, nu,   nu,   0, 0, 0],
            [nu,   1-nu, nu,   0, 0, 0],
            [nu,   nu,   1-nu, 0, 0, 0],
            [0,    0,    0,    (1-2*nu)/2, 0, 0],
            [0,    0,    0,    0, (1-2*nu)/2, 0],
            [0,    0,    0,    0, 0, (1-2*nu)/2]
        ])
        
        n_order = 2 if Settings.get('Integration', '').lower() == 'full' else (1 if Settings.get('Integration', '').lower() == 'reduced' else 0)
        if n_order == 0:
            raise ValueError("Integration order must be 1 or 2 for Hexa8 elements.")
        else:
            gpts, gwts = self.GetGaussTable(n_order)
            num_gp = n_order**3
            Be_all = np.zeros((6 * num_gp, 24))
        gp_count = 0
        
        for i in range(n_order):
            for j in range(n_order):
                for k in range(n_order):
                    xi, eta, zeta = gpts[i], gpts[j], gpts[k]; w = gwts[i] * gwts[j] * gwts[k]
                    N, dN_dxi, dN_deta, dN_dzeta = self.Hexa8_ShapeFunctions(xi, eta, zeta)
                    nat_derivs = np.vstack([dN_dxi, dN_deta, dN_dzeta])
                    J = nat_derivs @ Coord
                    detJ = max(np.linalg.det(J), 1e-12) 
                    dN_xyz = np.linalg.solve(J, nat_derivs)
                    
                    B = np.zeros((6, 24))
                    for n in range(8):
                        idx = n * 3; dx, dy, dz = dN_xyz[0, n], dN_xyz[1, n], dN_xyz[2, n]
                        B[0, idx]   = dx; B[1, idx+1] = dy; B[2, idx+2] = dz
                        B[3, idx:idx+2] = [dy, dx]; B[4, idx+1:idx+3] = [dz, dy]; B[5, [idx, idx+2]] = [dz, dx]
                        
                    row_idx = gp_count * 6; Be_all[row_idx:row_idx+6, :] = B
                    Ke += (B.T @ D @ B) * detJ * w
                    
                    if 'BodyForceDir' in Loads and len(Loads['BodyForceDir']) > 0:
                        b_vec = np.array(Loads['BodyForceDir']) * Material['rho']
                        N_mat = np.zeros((3, 24))
                        for n in range(8):
                            col = n * 3
                            N_mat[0, col] = N[n]; N_mat[1, col+1] = N[n]; N_mat[2, col+2] = N[n]
                        Fb += (N_mat.T @ b_vec) * detJ * w
                        
                    gp_count += 1

        F_total = Fb + Fs + Fl
        return Ke, Fb, Fs, Fl, F_total, D, Be_all
    
    def Hexa8_ShapeFunctions(self, xi, eta, zeta):
        xi_m = np.array([-1, 1, 1, -1, -1, 1, 1, -1]); eta_m = np.array([-1, -1, 1, 1, -1, -1, 1, 1]); zeta_m = np.array([-1, -1, -1, -1, 1, 1, 1, 1])
        N = 0.125 * (1 + xi*xi_m) * (1 + eta*eta_m) * (1 + zeta*zeta_m)
        dN_dxi = 0.125 * xi_m * (1 + eta*eta_m) * (1 + zeta*zeta_m)
        dN_deta = 0.125 * eta_m * (1 + xi*xi_m) * (1 + zeta*zeta_m)
        dN_dzeta = 0.125 * zeta_m * (1 + xi*xi_m) * (1 + eta*eta_m)
        return N, dN_dxi, dN_deta, dN_dzeta

    def Hexa20_Element_Routine(self, Material, Coord, Loads, Settings):
        E = Material['E']; nu = Material['nu']
        D_const = E / ((1 + nu) * (1 - 2 * nu))
        D = D_const * np.array([
            [1-nu, nu,   nu,   0, 0, 0],
            [nu,   1-nu, nu,   0, 0, 0],
            [nu,   nu,   1-nu, 0, 0, 0],
            [0,    0,    0,    (1-2*nu)/2, 0, 0],
            [0,    0,    0,    0, (1-2*nu)/2, 0],
            [0,    0,    0,    0, 0, (1-2*nu)/2]
        ])
        
        Ke = np.zeros((60, 60)); Fb = np.zeros(60)
        integration_mode = Settings.get('Integration', '').lower()
        
        # --- 14-POINT INTEGRATION LOGIC ---
        if integration_mode == '14point':
            num_gp = 14
            
            # 14-point rule constants (Irons' rule coordinates and weights)
            a = 0.795822425754221
            b = 0.758786910639328
            w_a = 0.886421592695420
            w_b = 0.335180055401662
            
            # 8 Corner-aligned points
            gp_corners = np.array([
                [-a, -a, -a], [ a, -a, -a], [ a,  a, -a], [-a,  a, -a],
                [-a, -a,  a], [ a, -a,  a], [ a,  a,  a], [-a,  a,  a]
            ])
            w_corners = np.ones(8) * w_a
            
            # 6 Axis/Face-aligned points
            gp_axes = np.array([
                [-b,  0,  0], [ b,  0,  0],
                [ 0, -b,  0], [ 0,  b,  0],
                [ 0,  0, -b], [ 0,  0,  b]
            ])
            w_axes = np.ones(6) * w_b
            
            # Combine into master tables
            g_pts = np.vstack((gp_corners, gp_axes))
            g_w = np.concatenate((w_corners, w_axes))
            
        else:
            # Fallback to your existing 27-point (full) or 8-point (reduced) product grids
            n_order = 3 if integration_mode == 'full' else 2
            g_pts, g_w = self.BuildHexaGauss(n_order)
            num_gp = n_order**3
            
        Be_all = np.zeros((6 * num_gp, 60)); gp_count = 0
        
        for ig in range(g_pts.shape[0]):
            xi, eta, zeta = g_pts[ig, 0], g_pts[ig, 1], g_pts[ig, 2]; w = g_w[ig]
            N, dN_dxi, dN_deta, dN_dzeta = self.Hexa20_ShapeFunctions(xi, eta, zeta)
            nat_derivs = np.column_stack((dN_dxi, dN_deta, dN_dzeta)) 
            J = nat_derivs.T @ Coord
            
            detJ = np.linalg.det(J)
            if abs(detJ) < 1e-12: detJ = 1e-12 if detJ >= 0 else -1e-12
            dN_dx = nat_derivs @ np.linalg.inv(J)
            
            B = np.zeros((6, 60))
            for n in range(20):
                c = n * 3; dx, dy, dz = dN_dx[n, 0], dN_dx[n, 1], dN_dx[n, 2]
                B[0, c]   = dx; B[1, c+1] = dy; B[2, c+2] = dz
                B[3, c:c+2] = [dy, dx]; B[4, c+1:c+3] = [dz, dy]; B[5, [c, c+2]] = [dz, dx]
                
            row_idx = gp_count * 6; Be_all[row_idx:row_idx+6, :] = B
            Ke += (B.T @ D @ B) * detJ * w
            
            if 'BodyForceDir' in Loads and len(Loads['BodyForceDir']) > 0:
                b_vec = np.array(Loads['BodyForceDir']) * Material['rho']
                for n in range(20):
                    idx = n * 3; Fb[idx:idx+3] += N[n] * b_vec * detJ * w
                    
            gp_count += 1
            
        Fs = np.zeros(60); Fl = np.zeros(60); F_total = Fb + Fs + Fl
        return Ke, Fb, Fs, Fl, F_total, D, Be_all

    def Hexa20_ShapeFunctions(self, xi, eta, zeta):
        N = np.zeros(20); dN_dxi = np.zeros(20); dN_deta = np.zeros(20); dN_dzeta = np.zeros(20)
        pts = np.array([[-1, -1, -1], [ 1, -1, -1], [ 1,  1, -1], [-1,  1, -1], [-1, -1,  1], [ 1, -1,  1], [ 1,  1,  1], [-1,  1,  1]])
        ri = pts[:, 0]; si = pts[:, 1]; ti = pts[:, 2]
        
        val = (1 + xi*ri) * (1 + eta*si) * (1 + zeta*ti)
        N[:8] = 0.125 * val * (xi*ri + eta*si + zeta*ti - 2)
        dN_dxi[:8]   = 0.125 * ri * (1+eta*si)*(1+zeta*ti) * (2*xi*ri + eta*si + zeta*ti - 1)
        dN_deta[:8]  = 0.125 * si * (1+xi*ri)*(1+zeta*ti)  * (xi*ri + 2*eta*si + zeta*ti - 1)
        dN_dzeta[:8] = 0.125 * ti * (1+xi*ri)*(1+eta*si)   * (xi*ri + eta*si + 2*zeta*ti - 1)
        
        mid_coords = np.array([
            [ 0, -1, -1], [ 1,  0, -1], [ 0,  1, -1], [-1,  0, -1],
            [ 0, -1,  1], [ 1,  0,  1], [ 0,  1,  1], [-1,  0,  1],
            [-1, -1,  0], [ 1, -1,  0], [ 1,  1,  0], [-1,  1,  0] 
        ])
        
        for k in range(12):
            id_val = k + 8; ri_m, si_m, ti_m = mid_coords[k]
            if ri_m == 0: 
                N[id_val]        = 0.25 * (1 - xi**2) * (1 + eta*si_m) * (1 + zeta*ti_m)
                dN_dxi[id_val]   = 0.25 * (-2*xi)     * (1 + eta*si_m) * (1 + zeta*ti_m)
                dN_deta[id_val]  = 0.25 * (1 - xi**2) * (si_m)         * (1 + zeta*ti_m)
                dN_dzeta[id_val] = 0.25 * (1 - xi**2) * (1 + eta*si_m) * (ti_m)
            elif si_m == 0: 
                N[id_val]        = 0.25 * (1 + xi*ri_m) * (1 - eta**2) * (1 + zeta*ti_m)
                dN_dxi[id_val]   = 0.25 * (ri_m)        * (1 - eta**2) * (1 + zeta*ti_m)
                dN_deta[id_val]  = 0.25 * (1 + xi*ri_m) * (-2*eta)     * (1 + zeta*ti_m)
                dN_dzeta[id_val] = 0.25 * (1 + xi*ri_m) * (1 - eta**2) * (ti_m)
            elif ti_m == 0: 
                N[id_val]        = 0.25 * (1 + xi*ri_m) * (1 + eta*si_m) * (1 - zeta**2)
                dN_dxi[id_val]   = 0.25 * (ri_m)        * (1 + eta*si_m) * (1 - zeta**2)
                dN_deta[id_val]  = 0.25 * (1 + xi*ri_m) * (si_m)         * (1 - zeta**2)
                dN_dzeta[id_val] = 0.25 * (1 + xi*ri_m) * (1 + eta*si_m) * (-2*zeta)
        return N, dN_dxi, dN_deta, dN_dzeta
    
    def _compute_transverse_line_weights(self, node_ids):
        """Computes consistent nodal force weights along the transverse line (y-direction)
        based on element type:
        - Hexa20 (quadratic): 1:4:1 Simpson quadrature rule (1, 4, 2, 4, ..., 4, 1)
        - Hexa8 (linear): 1:1 trapezoidal rule (1, 2, 2, ..., 2, 1) on corner lines
        """
        num_n = len(node_ids)
        if num_n == 0:
            return np.array([])
        if num_n == 1:
            return np.ones(1)

        Y = self.node_coords[node_ids, 1]
        sort_idx = np.argsort(Y)
        elem_type = getattr(self, 'element_type', 'Hexa8').lower()

        w_sorted = np.ones(num_n, dtype=float)
        if elem_type == 'hexa20':
            # Quadratic element column: corner line has 2*ny + 1 nodes (odd >= 3)
            if num_n >= 3 and (num_n % 2 == 1):
                w_sorted[0] = 1.0
                w_sorted[-1] = 1.0
                w_sorted[1:-1:2] = 4.0  # Mid-side nodes
                w_sorted[2:-1:2] = 2.0  # Shared interior corner nodes (1 + 1 = 2)
            else:
                # Mid-side x-column in Hexa20 has ny + 1 nodes across y: trapezoidal 1:2:...:2:1
                w_sorted[0] = 1.0
                w_sorted[-1] = 1.0
                if num_n > 2:
                    w_sorted[1:-1] = 2.0
        elif elem_type == 'hexa8':
            # Linear element edge quadrature: 1:1 per element -> (1, 2, 2, ..., 2, 1)
            w_sorted[0] = 1.0
            w_sorted[-1] = 1.0
            if num_n > 2:
                w_sorted[1:-1] = 2.0

        weights = np.zeros(num_n, dtype=float)
        weights[sort_idx] = w_sorted
        return weights / np.sum(weights)

    def define_loads_at_pos(self, target_x, P_val):
        X = self.node_coords[:, 0]; Z = self.node_coords[:, 2] 
        tol = 1e-8; max_z = np.max(Z); max_x = np.max(X)
        elem_type = getattr(self, 'element_type', 'Hexa8').lower()

        # For Hexa20, use primary element corner x-planes (nx+1 planes) so every
        # loaded line has full 2*ny+1 quadratic nodes with consistent 1:4:1 weighting
        if elem_type == 'hexa20' and hasattr(self, 'mesh_params') and 'nx' in self.mesh_params:
            nx = max(int(self.mesh_params['nx']), 1)
            unique_x = np.linspace(np.min(X), max_x, nx + 1)
        else:
            unique_x = np.unique(X)

        diffs = target_x - unique_x
        
        left_mask = np.where(diffs >= -tol)[0]
        left_idx = left_mask[-1] if len(left_mask) > 0 else 0
        right_mask = np.where(diffs <= tol)[0]
        right_idx = right_mask[0] if len(right_mask) > 0 else len(unique_x) - 1
        
        loads = {}
        if left_idx == right_idx:
            x_val = unique_x[left_idx]
            point_nodes = np.where((np.abs(X - x_val) < tol) & (np.abs(Z - max_z) < tol))[0]
            num_n = len(point_nodes)
            point_load_values = np.zeros((3, num_n))
            if num_n > 0:
                w_nodes = self._compute_transverse_line_weights(point_nodes)
                point_load_values[2, :] = P_val * w_nodes
            loads['point_nodes'] = point_nodes; loads['point_load_values'] = point_load_values
        else:
            x_L = unique_x[left_idx]; x_R = unique_x[right_idx]
            ratio_R = (target_x - x_L) / (x_R - x_L); ratio_L = 1.0 - ratio_R
            nodes_L = np.where((np.abs(X - x_L) < tol) & (np.abs(Z - max_z) < tol))[0]
            nodes_R = np.where((np.abs(X - x_R) < tol) & (np.abs(Z - max_z) < tol))[0]
            loads['point_nodes'] = np.concatenate((nodes_L, nodes_R))
            
            num_L = len(nodes_L); num_R = len(nodes_R)
            load_vecs_L = np.zeros((3, num_L))
            if num_L > 0:
                w_L = self._compute_transverse_line_weights(nodes_L)
                load_vecs_L[2, :] = (P_val * ratio_L) * w_L
            load_vecs_R = np.zeros((3, num_R))
            if num_R > 0:
                w_R = self._compute_transverse_line_weights(nodes_R)
                load_vecs_R[2, :] = (P_val * ratio_R) * w_R
            loads['point_load_values'] = np.hstack((load_vecs_L, load_vecs_R))
        return loads
    
    def boundary_conditions(self, K_global, F_global, node_coords, beam_type):
        tol = 1e-5; X = node_coords[:, 0]; Y = node_coords[:, 1]; Z = node_coords[:, 2]
        x_min = np.min(X); x_max = np.max(X); z_min = np.min(Z)
        num_total = K_global.shape[0]
        
        if 'cantilever' in beam_type.lower():
            fixed_nodes = np.where(np.abs(X - x_min) < tol)[0]
            fixed_dofs = np.repeat(fixed_nodes, 3) * 3 + np.tile([0, 1, 2], len(fixed_nodes))
        elif 'fixed' in beam_type.lower():
            fixed_nodes = np.where((np.abs(X - x_min) < tol) | (np.abs(X - x_max) < tol))[0]
            fixed_dofs = np.repeat(fixed_nodes, 3) * 3 + np.tile([0, 1, 2], len(fixed_nodes))
        else:
            left_edge_nodes = np.where((np.abs(X - x_min) < tol) & (np.abs(Z - z_min) < tol))[0]
            right_edge_nodes = np.where((np.abs(X - x_max) < tol) & (np.abs(Z - z_min) < tol))[0]
            pin_dofs = np.repeat(left_edge_nodes, 3) * 3 + np.tile([0, 1, 2], len(left_edge_nodes))
            roller_dofs = np.repeat(right_edge_nodes, 2) * 3 + np.tile([1, 2], len(right_edge_nodes))
            fixed_dofs = np.concatenate((pin_dofs, roller_dofs))
            
        fixed_dofs = np.unique(fixed_dofs).astype(int)
        free_dofs = np.setdiff1d(np.arange(num_total), fixed_dofs)
        
        # CRITICAL FIX: Handle sparse matrix extraction correctly
        if sp.issparse(K_global):
            K_global_csr = K_global.tocsr()
            K_reduced = K_global_csr[free_dofs, :][:, free_dofs].tocsr()
        else:
            K_reduced = K_global[np.ix_(free_dofs, free_dofs)]
        
        F_reduced = F_global[free_dofs]
        
        print(f"   BC Applied ({beam_type}): {len(fixed_dofs)} DOFs fixed. Reduced system: {K_reduced.shape[0]} x {K_reduced.shape[1]}")
        return K_reduced, F_reduced, fixed_dofs, free_dofs
        
    def visualize_BC_3d(self, node_coords, element_connectivity, element_type, mesh_info, bc_info, F_global, targetAxes):
        F_nodes = F_global.reshape(-1, 3); load_mag = np.linalg.norm(F_nodes, axis=1)
        max_load = np.max(load_mag)
        applied_idx = np.where(load_mag > max_load * 0.01)[0] if max_load > 0 else np.array([])
            
        bbox_min = np.min(node_coords, axis=0); bbox_max = np.max(node_coords, axis=0)
        diagonal = np.linalg.norm(bbox_max - bbox_min)
        sphere_radius = max(diagonal * 0.003, 1e-4)
        arrow_scale = max(diagonal * 0.03, 1e-4)
            
        n_vis, vtk_type = 8, pv.CellType.HEXAHEDRON
            
        vis_connectivity = element_connectivity[:, :n_vis]; grid = pv.UnstructuredGrid({vtk_type: vis_connectivity}, node_coords)
        targetAxes.add_mesh(grid, name='bc_base_mesh', show_edges=True, color="silver", edge_color="gray", opacity=0.4, line_width=1)
        
        fixed_dofs = np.array(bc_info.get('fixed_dofs_indices', []))
        if len(fixed_dofs) > 0:
            fixed_nodes = np.unique(fixed_dofs // 3)
            fixed_coords = np.atleast_2d(node_coords[fixed_nodes])
            
            spheres = pv.PolyData(fixed_coords).glyph(
                geom=pv.Sphere(radius=sphere_radius),
                scale=False,
                orient=False
            )
            
            targetAxes.add_mesh(spheres, name='bc_fixed_dofs', color="red", show_edges=True, edge_color="black") 
        else:
            try: targetAxes.remove_actor('bc_fixed_dofs')
            except: pass
            
        if len(applied_idx) > 0:
            load_coords = np.atleast_2d(node_coords[applied_idx]); load_vectors = np.atleast_2d(F_nodes[applied_idx])
            mags = load_mag[applied_idx]; load_dirs = load_vectors / mags[:, np.newaxis]
            cloud = pv.PolyData(load_coords); cloud["vectors"] = load_dirs * arrow_scale
            arrows = cloud.glyph(orient="vectors", scale="vectors", factor=1.0, geom=pv.Arrow())
            targetAxes.add_mesh(arrows, name='bc_force_arrows', color="blue")
        else:
            try: targetAxes.remove_actor('bc_force_arrows')
            except: pass

        if not hasattr(targetAxes, 'axes_widget_added'):
            targetAxes.add_axes(); targetAxes.axes_widget_added = True
            
        targetAxes.view_isometric(); targetAxes.reset_camera(); targetAxes.update()

    def update_load_bar_chart(self, F_global, targetAxes):
        targetAxes.clear() 
        Fz = F_global[2::3]; load_mag = np.abs(Fz) 
        
        max_load = np.max(load_mag) if len(load_mag) > 0 else 0
        applied_idx = np.where(load_mag > (max_load * 0.01))[0]
        
        if len(applied_idx) > 0:
            forces_kN = load_mag[applied_idx] / 1000.0
            targetAxes.bar(applied_idx, forces_kN, color=[0.2, 0.6, 0.8])
            
            total_kN = np.sum(forces_kN)
            targetAxes.axhline(total_kN, color='red', linestyle='--', linewidth=2)
            
            x_min = np.min(applied_idx)
            targetAxes.text(x_min, total_kN * 1.02, f'Total: {total_kN:.2f} kN', color='red', verticalalignment='bottom')
            
            targetAxes.grid(True, linestyle='--', alpha=0.6)
            targetAxes.set_xlabel('Global Node ID'); targetAxes.set_ylabel('Vertical Force (kN)')
            targetAxes.set_title(r'$\bf{Nodal\ Load\ Distribution\ (Lever\ Rule\ Check)}$')
            targetAxes.set_ylim([0, total_kN * 1.2])
            
            from matplotlib.ticker import MaxNLocator
            targetAxes.xaxis.set_major_locator(MaxNLocator(integer=True))
        else:
            targetAxes.set_title('No Significant Point Loads Applied')
            
        fig = targetAxes.figure; fig.tight_layout()
        if hasattr(fig, 'canvas'): fig.canvas.draw_idle()

    def GetGaussTable(self, N):
        if N == 2: loc = np.array([-0.57735026919, 0.57735026919]); w = np.array([1.0, 1.0])
        elif N == 3: loc = np.array([-0.774596669, 0.0, 0.774596669]); w = np.array([0.555555556, 0.888888889, 0.555555556])
        else: loc = np.array([0.0]); w = np.array([2.0])
        return loc, w

    def BuildHexaGauss(self, N):
        loc1, w1 = self.GetGaussTable(N)
        X, Y, Z = np.meshgrid(loc1, loc1, loc1, indexing='ij'); WX, WY, WZ = np.meshgrid(w1, w1, w1, indexing='ij')
        loc3 = np.column_stack((X.ravel(order='F'), Y.ravel(order='F'), Z.ravel(order='F')))
        w3 = (WX * WY * WZ).ravel(order='F')
        return loc3, w3

    def SolveButtonPushed(self):

        self.lock_ui()
        try:
            if not hasattr(self, 'K_reduced') or not hasattr(self, 'F_reduced'):
                self.ComputationalInfromationTextArea.setText("Error: Please apply Boundary Conditions first.")
                return

            # Show progress dialog for FEM solving
            progress = QProgressDialog("Solving FEM System...", "Cancel", 0, 0, self)
            progress.setWindowTitle("FEM Solver")
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.setStyleSheet("QProgressDialog { background-color: white; }")
            progress.show()
            QApplication.processEvents()
            
            solve_start = time.perf_counter()
            U_free = spsolve(self.K_reduced.tocsr(), self.F_reduced) 
            solve_cpu_time = time.perf_counter() - solve_start
            progress.close()
            
            num_dof = self.K_global.shape[0]
            self.U_full = np.zeros(num_dof)
            free_idx = self.bc_info['free_dofs_indices']
            self.U_full[free_idx] = U_free

            if hasattr(self, 'B_global') and self.B_global is not None and hasattr(self, 'D_mat') and self.D_mat is not None:
                try:
                    self.Sigma_Final2, self.sigma_gauss_all = self.PostProcess_Stress_3Dsparse(self.B_global, self.D_mat, self.U_full, self.node_coords, self.element_connectivity, self.element_type)
                except Exception as stress_err:
                    self.Sigma_Final2 = None
                    print(f"Stress recovery warning: {stress_err}")

            reactions_full = self.K_global.dot(self.U_full) - self.F_global
            fixed_idx = self.bc_info['fixed_dofs_indices']
            reaction_forces = reactions_full[fixed_idx]
            
            total_applied = np.sum(self.F_global); total_reaction = np.sum(reaction_forces)
            equilibrium_error = abs(total_applied + total_reaction)
            
            norm_F = np.linalg.norm(self.F_global)
            if norm_F != 0 and (equilibrium_error / norm_F < 1e-5): eq_status = '✓ Equilibrium Satisfied'
            elif norm_F == 0 and equilibrium_error < 1e-6: eq_status = '✓ Equilibrium Satisfied (Zero Load)'
            else: eq_status = '⚠ Equilibrium Error Detected'

            summary_text = (
                "--- SOLVER SUMMARY ---\n"
                f"CPU Solve Time: {solve_cpu_time:.4f} seconds\n"
                f"Max Displacement: {np.max(np.abs(self.U_full)) * 1000.0:.4f} mm\n\n"
                "--- REACTION CHECK ---\n"
                f"Total Applied Force: {total_applied:.3e} N\n"
                f"Total Reaction Force: {total_reaction:.3e} N\n"
                f"Equilibrium Error: {equilibrium_error:.3e} N\n"
                f"{eq_status}"
            )
            self.ComputationalInfromationTextArea.setText(summary_text)
        except Exception as e:
            QMessageBox.critical(None, "Solver Error", f"Error during solve:\n{str(e)}\n\n{traceback.format_exc()}")
        finally:
            self.unlock_ui()

    def PostProcess_Stress_3Dsparse(self, B_global, D, U_global, Coords, Connectivity, ElementType):
        Num_Nodes = Coords.shape[0]; Num_Elem = Connectivity.shape[0]
        total_B_rows = B_global.shape[0]; num_gp = total_B_rows // (6 * Num_Elem)
        if total_B_rows % (6 * Num_Elem) != 0: 
            raise ValueError(f"B_global rows ({total_B_rows}) is not a multiple of 6 * Num_Elements ({6*Num_Elem}).")
            
        # 1. Compute Gauss Point Stresses
        epsilon_all = B_global.dot(U_global); strain_matrix = epsilon_all.reshape(-1, 6).T
        sigma_gauss_all = D @ strain_matrix 
        
        # 2. Retrieve the Extrapolation Matrix for this scheme
        if hasattr(self, 'Get_Emat_3D_Full'): 
            E_mat = self.Get_Emat_3D_Full(Coords[Connectivity[0, :]], ElementType, num_gp)
        else: 
            E_mat = np.ones((Connectivity.shape[1], num_gp)) / num_gp
            
        nodes_per_elem = Connectivity.shape[1]
        
        # 3. FIX: Build val_idx to align with row_idx and col_idx flattening order
        # Repeat the element connectivity sequence for every Gauss point
        row_idx = np.repeat(Connectivity, num_gp, axis=1).ravel()
        
        # Track the global Gauss point indices cleanly
        gp_ids_per_elem = np.arange(Num_Elem)[:, None] * num_gp + np.arange(num_gp)[None, :]
        col_idx = np.repeat(gp_ids_per_elem[:, None, :], nodes_per_elem, axis=1).ravel()
        
        # Flatten the extrapolation matrix correctly, matching the element mapping sequence
        # This ensures (20, 14) scales accurately across the mesh without unrolling errors
        val_idx = np.repeat(E_mat[None, :, :], Num_Elem, axis=0).ravel()
        
        # 4. Construct the Global Mapping Operator
        E_global = sp.csr_matrix((val_idx, (row_idx, col_idx)), shape=(Num_Nodes, Num_Elem * num_gp))
        
        # 5. Compute the Extrapolated Stress Totals at Nodes
        Nodal_Stress_Sum = E_global.dot(sigma_gauss_all.T) 
        
        # 6. FIX: True Weighted Nodal Normalization
        # Sum the actual weights meeting at each node rather than counting the elements.
        # This accounts for the variable weight profiles of the 14-point scheme.
        Weight_Sum_Operator = sp.csr_matrix((val_idx, (row_idx, col_idx)), shape=(Num_Nodes, Num_Elem * num_gp))
        ones_gauss = np.ones(Num_Elem * num_gp)
        Node_Weights = np.array(Weight_Sum_Operator.dot(ones_gauss)).flatten()
        Node_Weights[Node_Weights == 0] = 1.0  # Prevent division by zero
        
        # 7. Apply the clean normalization scale factor
        Sigma_Final2 = Nodal_Stress_Sum / Node_Weights[:, np.newaxis]
        return Sigma_Final2, sigma_gauss_all

    def Get_Emat_3D_Full(self, Coords, ElementType, num_gp):
        nodes_per_elem = Coords.shape[0]
        if num_gp == 1: return np.ones((nodes_per_elem, 1))
            
        if ElementType == 'Hexa8':
            gpts = [-1/np.sqrt(3), 1/np.sqrt(3)]; GP = np.zeros((8, 3)); cnt = 0
            for i in range(2):
                for j in range(2):
                    for k in range(2):
                        GP[cnt, :] = [gpts[i], gpts[j], gpts[k]]; cnt += 1
                        
            Node_Loc = np.array([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1], [-1,-1, 1], [1,-1, 1], [1,1, 1], [-1,1, 1]])
            r = np.sqrt(3); E_mat = np.zeros((8, 8))
            for n in range(8):
                for k in range(8):
                    E_mat[n, k] = 0.125 * (1 + Node_Loc[n,0]*GP[k,0]*r) * (1 + Node_Loc[n,1]*GP[k,1]*r) * (1 + Node_Loc[n,2]*GP[k,2]*r)
            return E_mat
            
        elif ElementType == 'Hexa20':
            if num_gp == 8:
                g_pts, _ = self.BuildHexaGauss(2)
                Node_Loc = np.array([
                    [-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1], [-1,-1, 1], [1,-1, 1], [1,1, 1], [-1,1, 1],
                    [0,-1,-1], [1,0,-1], [0,1,-1], [-1,0,-1], [0,-1,1], [1,0,1], [0,1,1], [-1,0,1],
                    [-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0]
                ])
                r = np.sqrt(3); E_mat = np.zeros((20, 8))
                for n in range(20):
                    for k in range(8):
                        E_mat[n, k] = 0.125 * (1 + Node_Loc[n,0]*g_pts[k,0]*r) * (1 + Node_Loc[n,1]*g_pts[k,1]*r) * (1 + Node_Loc[n,2]*g_pts[k,2]*r)
                return E_mat
                
            elif num_gp == 14:
                # Irons' 14-point rule coordinate parameters
                a = 0.795822425754221
                b = 0.758786910639328
                
                # 8 Corner-aligned locations
                gp_corners = np.array([
                    [-a, -a, -a], [ a, -a, -a], [ a,  a, -a], [-a,  a, -a],
                    [-a, -a,  a], [ a, -a,  a], [ a,  a,  a], [-a,  a,  a]
                ])
                
                # 6 Axis/Face-aligned locations
                gp_axes = np.array([
                    [-b,  0,  0], [ b,  0,  0],
                    [ 0, -b,  0], [ 0,  b,  0],
                    [ 0,  0, -b], [ 0,  0,  b]
                ])
                
                # Combine all 14 locations
                g_pts = np.vstack((gp_corners, gp_axes))
                
                # Construct the Shape Function evaluation matrix N_G (14 x 20)
                N_G = np.zeros((14, 20))
                for k in range(14):
                    xi, eta, zeta = g_pts[k, 0], g_pts[k, 1], g_pts[k, 2]
                    N_shape, _, _, _ = self.Hexa20_ShapeFunctions(xi, eta, zeta)
                    N_G[k, :] = N_shape
                    
                # Compute Least-Squares projection matrix back to the 20 nodes
                return np.linalg.pinv(N_G)
                
            elif num_gp == 27:
                g_pts, _ = self.BuildHexaGauss(3); N_G = np.zeros((27, 20))
                for k in range(27):
                    xi, eta, zeta = g_pts[k,0], g_pts[k,1], g_pts[k,2]
                    N_shape, _, _, _ = self.Hexa20_ShapeFunctions(xi, eta, zeta)
                    N_G[k, :] = N_shape
                return np.linalg.pinv(N_G)
                
        else: return np.ones((nodes_per_elem, num_gp)) / num_gp


    def OpenPostProcessingButtonPushed(self):
        self.lock_ui() 
        
        try:
            # 1. DATA VALIDATION
            # Ensure the solver has actually produced results
            if not hasattr(self, 'Sigma_Final2') or self.Sigma_Final2 is None:
                if hasattr(self, 'B_global') and self.B_global is not None and hasattr(self, 'U_full') and self.U_full is not None:
                    try:
                        self.Sigma_Final2, self.sigma_gauss_all = self.PostProcess_Stress_3Dsparse(self.B_global, self.D_mat, self.U_full, self.node_coords, self.element_connectivity, self.element_type)
                    except Exception as retry_error:
                        QMessageBox.warning(self, "Post-Processing", f"Stress recovery failed: {retry_error}")
                        return
                else:
                    QMessageBox.warning(self, "Post-Processing", "Results not found! Please run the 3D solver in Tab 3 first.")
                    return
            
            if not hasattr(self, 'U_full') or self.U_full is None:
                QMessageBox.warning(self, "Post-Processing", "Displacement data missing.")
                return

            # 2. INPUT PARSING (With Error Handling)
            try:
                yield_strength = float(self.YieldStrengthMpaEditField.text()) if self.YieldStrengthMpaEditField.text() else 250.0
                self.scalefactor = float(self.ScaleFactorEditField.text()) if self.ScaleFactorEditField.text() else 1.0
            except ValueError:
                QMessageBox.critical(self, "Input Error", "Yield strength and Scale must be numeric values.")
                return

            stress_type = self.TypeofStressesDropDown.currentText()
            fail_mode = self.MethodDropDown.currentText()
            display_choice = self.DisplayChoiceDropDown.currentText()

            # 3. MEMORY CLEANUP
            # Flush existing graphics buffers before drawing new ones
            gc.collect()

            # 4. PROTECTED RENDERING
            # Render Stress Plot (Left)
            if hasattr(self, 'plot_stresses') and hasattr(self, 'UIAxes5'):
                # Ensure the plotter is active before adding mesh
                self.plot_stresses(self.sigma_gauss_all, stress_type, self.UIAxes5, self.U_full, self.scalefactor)

            # Render Safety/Intensity Plot (Right)
            if hasattr(self, 'plot_FS') and hasattr(self, 'UIAxes6'):
                self.plot_FS(fail_mode, yield_strength, self.UIAxes6, self.Sigma_Final2, self.U_full, self.scalefactor, display_type=display_choice)
                
        except Exception as e:
            # Catch unexpected crashes and report them without closing the app
            err_msg = f"Post-Processing Error:\n{str(e)}\n\n{traceback.format_exc()}"
            print(err_msg)
            QMessageBox.critical(None, "Application Error", "Graphics engine encountered an error. Try resetting the camera.")
        
        finally:
            # Always unlock the UI and do a final memory sweep
            self.unlock_ui()
            gc.collect()
        

    def plot_stresses(self, stress_data_in, stress_type, targetAxes, U_full, scale_factor, custom_clim=None, title_prefix="Stress", data_label="Stress (MPa)"):
        if stress_data_in is None:
            print("Plot Stress Error: Input stress data is None.")
            targetAxes.clear()
            targetAxes.add_text("Stress data not available.")
            targetAxes.render()
            return
            
        is_nodal = len(self.node_coords) == len(stress_data_in)

        stress_map = {'Sigma_xx': (0, 'Sigma_xx'), 'Sigma_yy': (1, 'Sigma_yy'), 'Sigma_zz': (2, 'Sigma_zz'),
                      'Tau_xy':   (3, 'Tau_xy'),   'Tau_yz':   (4, 'Tau_yz'),   'Tau_zx':   (5, 'Tau_zx'), 'Tau_xz':   (5, 'Tau_zx')}
        col, lbl = stress_map.get(stress_type, (0, 'Sigma_xx'))

        plot_on = 'points'
        if is_nodal:
            stress_data = stress_data_in[:, col] / 1e6 # Nodal stresses in MPa
        else: # Assuming Gauss point stresses
            try:
                num_elements = self.mesh_info['num_elements']
                if stress_data_in.shape[0] != 6:
                     raise ValueError("Gauss stress data has incorrect shape.")
                stress_at_gauss_points = stress_data_in.T # (num_elem * num_gp, 6)
                gauss_stress_component = stress_at_gauss_points[:, col]
                
                num_gp = len(gauss_stress_component) // num_elements
                cell_stress = np.mean(gauss_stress_component.reshape((num_elements, num_gp)), axis=1)
                stress_data = cell_stress / 1e6 # To MPa
                plot_on = 'cells'
            except Exception as e:
                print(f"Could not process Gauss point stresses: {e}")
                targetAxes.clear()
                targetAxes.add_text("Could not process stress data.")
                targetAxes.render()
                return

        is_error_plot = "error" in title_prefix.lower() or "error" in data_label.lower()

        if custom_clim is not None:
            c_limits = custom_clim
        else:
            s_min = float(np.min(stress_data))
            s_max = float(np.max(stress_data))
            
            if is_error_plot:
                # 1. Error plots: strictly non-negative [0, max_error]
                c_limits = [0.0, max(s_max, 1e-6)]
            elif s_min < 0 and s_max > 0:
                # 2. Signed physical stresses (Tension + / Compression -): Symmetric bounds centered at 0 MPa
                max_abs = max(abs(s_min), abs(s_max))
                c_limits = [-max_abs, max_abs]
            elif np.isclose(s_min, s_max):
                c_limits = [s_min - 0.1, s_max + 0.1] if s_max != 0 else [-0.1, 0.1]
            else:
                c_limits = [s_min, s_max]
        
        if U_full.size == 0:
            print("Plot Stress Warning: Empty displacement vector, skipping stress plot.")
            return

        try:
            Max_Disp_mm = np.max(np.abs(U_full)) * 1000.0
            U_nodes = U_full.reshape(-1, 3)
            def_coords = self.node_coords + (U_nodes * scale_factor)
            title_str = f"{title_prefix}: {lbl} ({plot_on})\nMax Deflection: {Max_Disp_mm:.3f} mm (Scale: {scale_factor}x)"

            n_vis, vtk_type = 8, pv.CellType.HEXAHEDRON

            cells_dict = {vtk_type: self.element_connectivity[:, :n_vis]}
            grid_undeformed = pv.UnstructuredGrid(cells_dict, self.node_coords)
            grid_deformed = pv.UnstructuredGrid(cells_dict, def_coords)

            if is_nodal:
                grid_deformed.point_data[data_label] = stress_data
            else:
                grid_deformed.cell_data[data_label] = stress_data

            fmt_str = "%.2e" if (is_error_plot and abs(c_limits[1]) < 0.1) else "%.1f"
            sargs = dict(title_font_size=12, label_font_size=10, shadow=False, n_labels=5, fmt=fmt_str, vertical=True, position_x=0.82, position_y=0.1, height=0.75, width=0.1)

            targetAxes.clear()
            saved_cam = targetAxes.camera_position if hasattr(targetAxes, 'camera_initialized') and targetAxes.camera_position is not None else None

            targetAxes.add_mesh(grid_undeformed, style='wireframe', color='gray', opacity=0.4, line_width=1.0)
            targetAxes.add_mesh(grid_deformed, scalars=data_label, cmap="jet", clim=c_limits, show_edges=True, edge_color='black', line_width=0.1, scalar_bar_args=sargs)
            targetAxes.add_text(title_str, font_size=10, color='black')

            if not hasattr(targetAxes, 'axes_widget_added'):
                targetAxes.add_axes(); targetAxes.axes_widget_added = True

            if saved_cam:
                targetAxes.camera_position = saved_cam
            else:
                targetAxes.view_isometric()
                targetAxes.reset_camera()
                targetAxes.camera_initialized = True

            targetAxes.render()
        except Exception as e:
            print(f"Plot Stress Error: {e}")
            traceback.print_exc()
            targetAxes.clear()
            targetAxes.add_text("Error during plotting.")
            targetAxes.render()

    def plot_FS(self, failure_mode, yield_strength, targetAxes, Sigma_Final, U_full, scale_factor, display_type="FS", custom_clim=None):
        if len(self.node_coords) != len(Sigma_Final): return
            
        sx, sy, sz = Sigma_Final[:, 0], Sigma_Final[:, 1], Sigma_Final[:, 2]; txy, tyz, tzx = Sigma_Final[:, 3], Sigma_Final[:, 4], Sigma_Final[:, 5]; num_nodes = len(sx)
        
        if "von mises" in failure_mode.lower():
            C_data = np.sqrt(0.5*((sx-sy)**2 + (sy-sz)**2 + (sz-sx)**2 + 6*(txy**2 + tyz**2 + tzx**2))) / 1e6
        elif "principal" in failure_mode.lower() or "tresca" in failure_mode.lower() or "shear" in failure_mode.lower():
            stress_tensors = np.zeros((num_nodes, 3, 3))
            stress_tensors[:, 0, 0] = sx; stress_tensors[:, 0, 1] = txy; stress_tensors[:, 0, 2] = tzx
            stress_tensors[:, 1, 0] = txy; stress_tensors[:, 1, 1] = sy;  stress_tensors[:, 1, 2] = tyz
            stress_tensors[:, 2, 0] = tzx; stress_tensors[:, 2, 1] = tyz; stress_tensors[:, 2, 2] = sz
            eigenvalues = np.linalg.eigvalsh(stress_tensors)
            if "principal" in failure_mode.lower(): C_data = eigenvalues[:, 2] / 1e6
            else: C_data = (eigenvalues[:, 2] - eigenvalues[:, 0]) / 2.0 / 1e6
        else:
            C_data = np.sqrt(0.5*((sx-sy)**2 + (sy-sz)**2 + (sz-sx)**2 + 6*(txy**2 + tyz**2 + tzx**2))) / 1e6

        FS_data = yield_strength / np.maximum(C_data, 1e-6)
        
        # --- Custom Limit Override ---
        if "stress" in display_type.lower():
            plot_scalars = C_data; plot_name = "Stress Data (MPa)"; cmap_choice = "jet"
            if custom_clim is not None:
                c_limits = custom_clim
            else:
                s_min=min(C_data); 
                s_max = max(C_data)
                c_limits = [s_min, s_max]
    
            title_str = f"{failure_mode} (MPa)\nMax Deflection: {(np.max(np.abs(U_full)) * 1000.0):.3f} mm"
        else:
            plot_scalars = FS_data; plot_name = "Factor of Safety"; cmap_choice = "jet_r"
            c_limits = custom_clim if custom_clim is not None else [0, 5] 
            title_str = f"Factor of Safety (FS < 1 is Failure)\nMax Deflection: {(np.max(np.abs(U_full)) * 1000.0):.3f} mm"
        # -----------------------------

        Max_Disp_mm = np.max(np.abs(U_full)) * 1000.0; U_nodes = U_full.reshape(-1, 3); def_coords = self.node_coords + (U_nodes * scale_factor)
        
        n_vis, vtk_type = 8, pv.CellType.HEXAHEDRON
            
        cells_dict = {vtk_type: self.element_connectivity[:, :n_vis]}
        grid_undeformed = pv.UnstructuredGrid(cells_dict, self.node_coords)
        grid_deformed = pv.UnstructuredGrid(cells_dict, def_coords)
        grid_deformed.point_data[plot_name] = plot_scalars
        
        sargs = dict(title_font_size=12, label_font_size=10, shadow=False, n_labels=5, fmt="%.1f", vertical=True, position_x=0.82, position_y=0.1, height=0.75, width=0.1)
        
        # --- THE ZOOM FIX: Save the camera exactly where your mouse left it ---
        saved_cam = None
        try:
            if hasattr(targetAxes, 'camera_initialized'):
                saved_cam = targetAxes.camera_position
        except Exception:
            saved_cam = None

        try:
            targetAxes.clear()
        except Exception:
            pass

        try:
            targetAxes.clear_scalar_bars()
        except Exception:
            try:
                for key in list(targetAxes.scalar_bars.keys()):
                    targetAxes.remove_scalar_bar(key)
            except Exception:
                pass

        try:
            targetAxes.add_mesh(grid_undeformed, name='base_wireframe', style='wireframe', color='gray', opacity=0.4, line_width=1.0, reset_camera=False)
            targetAxes.add_mesh(grid_deformed, name='active_solid', scalars=plot_name, cmap=cmap_choice, clim=c_limits, show_edges=True, edge_color='black', line_width=0.1, scalar_bar_args=sargs, reset_camera=False)
            targetAxes.add_text(title_str, name='active_text', font_size=10, color='black')

            if not hasattr(targetAxes, 'axes_widget_added'):
                targetAxes.add_axes(); targetAxes.axes_widget_added = True

            if not hasattr(targetAxes, 'camera_initialized'):
                min_c = np.min(self.node_coords, axis=0); max_c = np.max(self.node_coords, axis=0); span_x = max_c[0] - min_c[0]; buf = span_x * 0.2
                fixed_bounds = [min_c[0]-buf, max_c[0]+buf, min_c[1]-buf, max_c[1]+buf, min_c[2]-(buf*2), max_c[2]+(buf*2)]
                targetAxes.view_isometric()
                targetAxes.reset_camera(bounds=fixed_bounds)
                targetAxes.camera_initialized = True
            elif saved_cam is not None:
                try:
                    targetAxes.camera_position = saved_cam
                except Exception:
                    pass

            targetAxes.render()
        except Exception as e:
            print(f"Plot FS Error: {e}")
            traceback.print_exc()
            try:
                targetAxes.clear()
            except Exception:
                pass
            return

    def _update_snapshot_controls(self):
        is_bcss = self.SnapshotMethodDropDown.currentText().upper() == 'BCSS'
        self.BCSSBoundaryDropDown.setEnabled(is_bcss)

    def _build_snapshot_positions(self, num_snapshots):
        method = self.SnapshotMethodDropDown.currentText().upper() if hasattr(self, 'SnapshotMethodDropDown') else 'USS'
        boundary_class = self.BCSSBoundaryDropDown.currentText().lower() if hasattr(self, 'BCSSBoundaryDropDown') else 'cantilever'
        
        self.BC = boundary_class
        Lx = self.geometry['Lx']
        
        if method == 'BCSS':
            if 'fixed' in boundary_class:
                # Fixed-fixed beams have stress concentrations at BOTH supports (x=0 and x=Lx).
                # Sample both boundaries densely (logarithmically up to 15% of span) plus the interior span.
                edge_count = max(3, num_snapshots // 4)
                bulk_count = max(1, num_snapshots - 2 * edge_count)
                
                left_edge = np.geomspace(0.0005, 0.15, edge_count)
                right_edge = 1.0 - np.geomspace(0.0005, 0.15, edge_count)[::-1]
                bulk = np.linspace(0.18, 0.82, bulk_count)
                
                x_norm = np.sort(np.unique(np.concatenate((left_edge, bulk, right_edge))))
            else:
                # Cantilever/Single boundary: logarithmic clustering over 15% of span near fixed support.
                edge_count = max(6, num_snapshots // 2)
                bulk_count = max(1, num_snapshots - edge_count)
                left_edge = np.geomspace(0.0005, 0.15, edge_count)
                bulk = np.linspace(0.18, 0.99, bulk_count)
                x_norm = np.sort(np.unique(np.concatenate((left_edge, bulk))))
        else:
            x_norm = np.linspace(0.0, 1.0, num_snapshots)

        if len(x_norm) > num_snapshots:
            idx = np.round(np.linspace(0, len(x_norm) - 1, num_snapshots)).astype(int)
            x_norm = x_norm[idx]
        elif len(x_norm) < num_snapshots:
            x_norm = np.sort(np.unique(np.concatenate((x_norm, np.linspace(0.0, 1.0, num_snapshots)))))[:num_snapshots]

        return np.asarray(x_norm) * Lx

    def _run_greedy_snapshot_collection(self, num_snapshots, K_reduced_csc, free_dofs, num_total_dof, base_load, progress):
        """Exact Strain-Energy-Norm Greedy Adaptive Snapshot Sampling (Strong Greedy Reduced Basis).
        Evaluates the exact relative strain-energy / stress error:
            eta_E(x) = ||u(x) - u_ROM(x)||_K / ||u(x)||_K
                     = sqrt(1 - (f_rom(x)^T K_rom^{-1} f_rom(x)) / (f(x)^T u(x)))
        over all distinct primary element planes x_1, ..., x_nx (no duplicate sub-element candidates)
        using a single pre-factorized sparse LU (spla.factorized) — 100% SPD-exact with zero ILU blow-up.
        Automatically discovers optimal near-support clustering + interior spacing for any boundary condition.
        """
        Lx = self.geometry['Lx']
        nx = max(int(self.mesh_params.get('nx', 50)), 1)

        # Use distinct primary element boundary x-planes so every candidate excites a linearly independent column
        x_planes = np.linspace(0.0, Lx, nx + 1)

        # Assemble sparse candidate load matrix F_cand (N_free x M) — excludes fully constrained support planes
        cand_x_list = []
        cand_rows, cand_cols, cand_vals = [], [], []
        free_dof_map = -np.ones(num_total_dof, dtype=np.int32)
        free_dof_map[free_dofs] = np.arange(len(free_dofs), dtype=np.int32)

        for x_c in x_planes:
            t_loads = self.define_loads_at_pos(x_c, base_load)
            p_nodes = t_loads.get('point_nodes', np.array([], dtype=int))
            p_vals = t_loads.get('point_load_values', np.zeros((3, 0)))
            if len(p_nodes) == 0:
                continue
            local_r, local_v = [], []
            for j in range(len(p_nodes)):
                dofs = int(p_nodes[j]) * 3 + np.array([0, 1, 2])
                mapped = free_dof_map[dofs]
                for d_k in range(3):
                    if mapped[d_k] >= 0 and abs(p_vals[d_k, j]) > 0.0:
                        local_r.append(mapped[d_k])
                        local_v.append(p_vals[d_k, j])
            if len(local_r) > 0:
                col_idx = len(cand_x_list)
                cand_x_list.append(float(x_c))
                cand_rows.extend(local_r)
                cand_cols.extend([col_idx] * len(local_r))
                cand_vals.extend(local_v)

        cand_x = np.array(cand_x_list, dtype=float)
        M = len(cand_x)
        num_free_dof = len(free_dofs)
        if M == 0:
            raise RuntimeError("No valid free-DOF candidate load planes found for Greedy sampling.")
        num_snapshots = min(num_snapshots, M)

        F_cand_csc = sp.csc_matrix((cand_vals, (cand_rows, cand_cols)), shape=(num_free_dof, M))

        # Factorize K_reduced ONCE (exact sparse LU) and compute exact compliance c_exact(x_j) = f_j^T K^{-1} f_j
        self.TrainningTimeTextArea.setText(
            f"Factorizing K_reduced & Evaluating Exact Strain-Energy Compliance Across {M} Element Planes...\n"
        )
        QApplication.processEvents()
        t_fac = time.perf_counter()
        solve_K_exact = spla.factorized(K_reduced_csc)
        fac_time = time.perf_counter() - t_fac

        c_exact = np.zeros(M, dtype=np.float64)
        for j in range(M):
            f_j = F_cand_csc[:, j].toarray().ravel()
            u_j = solve_K_exact(f_j)
            c_exact[j] = float(np.dot(f_j, u_j))
        # Filter numerical noise
        c_exact = np.maximum(c_exact, 1e-30)

        SnapshotMatrix = np.zeros((num_free_dof, num_snapshots), dtype=np.float64)
        F_train_matrix = np.zeros((num_free_dof, num_snapshots), dtype=np.float64)
        selected_indices = []
        selected_x = []
        greedy_max_residuals = []

        # Seed Snapshot 1: maximum strain-energy compliance plane (tip for Cantilever, mid-span for Fixed-Fixed/SS)
        seed_idx = int(np.argmax(c_exact))
        V_list = []
        W_list = []

        for step in range(num_snapshots):
            if progress.wasCanceled():
                break

            if step == 0:
                nxt_idx = seed_idx
                max_eta = 1.0
            else:
                V = np.column_stack(V_list)
                W = np.column_stack(W_list)
                K_r = V.T @ W
                # Project all M sparse candidate load planes simultaneously: (k x M)
                F_r = (F_cand_csc.T @ V).T
                try:
                    A = np.linalg.solve(K_r, F_r)
                except np.linalg.LinAlgError:
                    A = np.linalg.lstsq(K_r, F_r, rcond=None)[0]

                # Exact relative strain-energy / stress tensor error across all M planes
                c_rom = np.sum(F_r * A, axis=0)
                eta_all = np.sqrt(np.maximum(1.0 - c_rom / c_exact, 0.0))
                eta_all[selected_indices] = -1.0
                nxt_idx = int(np.argmax(eta_all))
                max_eta = float(eta_all[nxt_idx])

            greedy_max_residuals.append(max_eta)
            selected_indices.append(nxt_idx)
            x_sel = cand_x[nxt_idx]
            selected_x.append(x_sel)

            f_sel = F_cand_csc[:, nxt_idx].toarray().ravel()
            F_train_matrix[:, step] = f_sel

            t0 = time.perf_counter()
            u_sel = solve_K_exact(f_sel)
            elapsed_t = time.perf_counter() - t0
            SnapshotMatrix[:, step] = u_sel

            # Incremental Modified Gram-Schmidt orthonormalization (twice for full numerical orthogonality)
            u_orth = u_sel.copy()
            if len(V_list) > 0:
                V_cur = np.column_stack(V_list)
                for _ in range(2):
                    u_orth -= V_cur @ (V_cur.T @ u_orth)
            orth_norm = np.linalg.norm(u_orth)
            if orth_norm > 1e-13 * max(np.linalg.norm(u_sel), 1e-30):
                v_new = u_orth / orth_norm
                w_new = K_reduced_csc.dot(v_new)
                V_list.append(v_new)
                W_list.append(w_new)

            new_entry = (
                f"Greedy {step+1}/{num_snapshots}: x={x_sel*1000.0:.2f} mm ({x_sel/Lx:.4f}L) "
                f"| Max Energy/Stress Err={max_eta*100.0:.3f}% | Solve={elapsed_t:.4f}s\n"
            )
            current_text = self.TrainningTimeTextArea.toPlainText()
            self.TrainningTimeTextArea.setText(new_entry + current_text)
            progress.setValue(step + 1)
            QApplication.processEvents()

        # Trim if canceled early and preserve Greedy stress/energy-priority orthonormal basis V_greedy
        n_done = len(selected_x)
        V_greedy = np.column_stack(V_list) if len(V_list) > 0 else np.zeros((num_free_dof, 0))
        del F_cand_csc, V_list, W_list
        gc.collect()
        return (
            np.array(selected_x, dtype=float),
            SnapshotMatrix[:, :n_done],
            F_train_matrix[:, :n_done],
            np.array(greedy_max_residuals, dtype=float),
            V_greedy
        )

    def TrainButtonPushed(self):
        self.lock_ui() 
        try:
            # CRITICAL FIX: Purge old ROM data before retraining to prevent mode conflicts
            self.Phi = None; self.Phi_nodal_stress = None; self.K_rom = None
            if hasattr(self, 'SnapshotMatrix'): self.SnapshotMatrix = None
            self.greedy_residual_history = None
            gc.collect()
            
            if not hasattr(self, 'K_reduced') or self.K_reduced is None:
                raise RuntimeError("ROM training requires a solved FEM model with applied boundary conditions.")
            if not hasattr(self, 'bc_info') or 'free_dofs_indices' not in self.bc_info:
                raise RuntimeError("Boundary condition information is missing. Please apply BC before ROM training.")

            num_snapshots = int(self.num_snapshotsEditField.text())
            self.snapshot_method_used = self.SnapshotMethodDropDown.currentText() if hasattr(self, 'SnapshotMethodDropDown') else 'USS'
            method_upper = self.snapshot_method_used.upper()

            free_dofs = self.bc_info['free_dofs_indices']; num_free_dof = len(free_dofs)
            
            self.TrainningTimeTextArea.setText(f"*** Starting ROM Training ({self.snapshot_method_used}) ***\n")
            print(f"Starting ROM Training ({self.snapshot_method_used})...")
            K_reduced_csc = self.K_reduced.tocsc() if sp.issparse(self.K_reduced) else sp.csc_matrix(self.K_reduced)
            num_total_dof = self.K_global.shape[0]
            num_nodes = self.node_coords.shape[0]
            base_load = float(self.LoadValueNEditField.text())
            
            # Show progress dialog for snapshot collection
            progress = QProgressDialog(f"Collecting Snapshots ({self.snapshot_method_used})...", "Cancel", 0, num_snapshots, self)
            progress.setWindowTitle(f"ROM Training - {self.snapshot_method_used} Snapshot Stage")
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.setStyleSheet("QProgressDialog { background-color: white; }")
            progress.show()

            V_greedy = None
            if method_upper == 'GREEDY':
                x_positions, self.SnapshotMatrix, F_train_matrix, self.greedy_residual_history, V_greedy = self._run_greedy_snapshot_collection(
                    num_snapshots, K_reduced_csc, free_dofs, num_total_dof, base_load, progress
                )
                num_snapshots = len(x_positions)
                self.x_train_positions = np.array(x_positions, dtype=float)
            else:
                x_positions = self._build_snapshot_positions(num_snapshots)
                self.x_train_positions = np.array(x_positions, dtype=float)
                self.SnapshotMatrix = np.zeros((num_free_dof, num_snapshots))
                F_train_matrix = None
                solve_K_fast = spla.factorized(K_reduced_csc)

                for i in range(num_snapshots):
                    if progress.wasCanceled():
                        break
                    temp_loads = self.define_loads_at_pos(x_positions[i], base_load); F_temp = np.zeros(num_total_dof)
                    for j in range(len(temp_loads['point_nodes'])):
                        node_id = temp_loads['point_nodes'][j]; force_vec = temp_loads['point_load_values'][:, j]
                        dof_indices = node_id * 3 + np.array([0, 1, 2]); F_temp[dof_indices] += force_vec
                        
                    F_red_i = F_temp[free_dofs]
                    start_time = time.perf_counter()
                    U_free_i = solve_K_fast(F_red_i)
                    elapsedTime = time.perf_counter() - start_time
                    
                    new_entry = f"Snap {i+1}: {elapsedTime:.4f}s at {x_positions[i] * 1000.0:.1f} mm\n"
                    current_text = self.TrainningTimeTextArea.toPlainText()
                    self.TrainningTimeTextArea.setText(new_entry + current_text)
                    progress.setValue(i + 1)
                    QApplication.processEvents() 
                    self.SnapshotMatrix[:, i] = U_free_i
            progress.close()

            if method_upper == 'GREEDY' and V_greedy is not None and V_greedy.shape[1] > 0:
                print("Preserving Greedy Stress/Energy-Priority Orthonormal Basis (No Displacement-Amplitude Re-Sorting)...")
                # Energy-normalize snapshots ONLY for spectrum diagnostics so small-displacement near-support
                # modes are evaluated on equal strain-energy footing alongside tip modes
                snap_energy_norms = np.sqrt(np.maximum(np.abs(np.sum(F_train_matrix * self.SnapshotMatrix, axis=0)), 1e-30))
                S_normed = self.SnapshotMatrix / snap_energy_norms[None, :]
                _, S_disp, _ = np.linalg.svd(S_normed, full_matrices=False)
                del S_normed, F_train_matrix
                self.Phi_full = V_greedy
                num_basis_avail = V_greedy.shape[1]
                S_disp = S_disp[:num_basis_avail]
            else:
                print("Performing Singular Value Decomposition (SVD)...")
                U_svd, S_disp, Vt = np.linalg.svd(self.SnapshotMatrix, full_matrices=False)
                del Vt
                self.Phi_full = U_svd
                num_basis_avail = U_svd.shape[1]

            self.S_disp = S_disp
            energy_disp = S_disp**2 
            cum_energy_disp = np.cumsum(energy_disp) / max(np.sum(energy_disp), 1e-30) * 100.0
            self.cum_energy_disp = cum_energy_disp
            energy_variance = np.maximum(100.0 - cum_energy_disp, 1e-12)
            self.energy_variance = energy_variance
                                    
            # MEMORY CLEANUP: Delete temporary snapshot matrix, keep self.Phi_full for fast reconstruction
            del self.SnapshotMatrix
            gc.collect()  # Force garbage collection for heavy memory usage
                                    
            fig = self.UIAxes8.figure if hasattr(self.UIAxes8, 'figure') else self.UIAxes8; fig.clf()
            mode_numbers = np.arange(1, num_basis_avail + 1)

            if method_upper == 'GREEDY' and self.greedy_residual_history is not None and len(self.greedy_residual_history) > 0:
                ax1 = fig.add_subplot(121); ax2 = ax1.twinx()
                b_cum = ax2.bar(mode_numbers, cum_energy_disp, width=0.62, color='#5dade2', alpha=0.55, edgecolor='#1f618d', linewidth=0.6, label='Cum. Energy (%)')
                l1 = ax1.semilogy(mode_numbers, energy_variance, '-ro', linewidth=2, markerfacecolor='r', zorder=5, label='Residual Energy Variance (%)')
                ax1.set_zorder(ax2.get_zorder() + 1)
                ax1.patch.set_visible(False)
                ax1.set_xlabel('Mode Number')
                ax1.set_ylabel('Residual Energy Variance (%)', color='r')
                ax1.tick_params(axis='y', colors='r')
                ax1.grid(True, which='both', linestyle='--', alpha=0.5)

                ax2.set_ylabel('Cum. Energy (%)', color='#1f618d')
                ax2.tick_params(axis='y', colors='#1f618d')
                ax2.set_ylim(99.5, 100.05)
                ax1.legend([l1[0], b_cum], ['Residual Var. (%)', 'Cum. Energy (%)'], loc='lower left', fontsize=8)
                ax1.set_title('Energy-Normalized SVD Decay (Greedy)')

                # Right panel: Greedy Dual-Norm Residual Convergence & Selected Spatial Distribution
                greedy_iters = np.arange(1, len(self.greedy_residual_history) + 1)
                ax3 = fig.add_subplot(122)
                ax3.semilogy(greedy_iters, np.maximum(self.greedy_residual_history, 1e-15), '-gs', linewidth=2, markersize=4, label='Max Dual-Norm Residual')
                ax3.set_xlabel('Greedy Iteration (k)')
                ax3.set_ylabel('Max Relative Dual-Norm Residual', color='g')
                ax3.tick_params(axis='y', colors='g')
                ax3.grid(True, which='both', linestyle='--', alpha=0.5)

                ax4 = ax3.twinx()
                ax4.scatter(greedy_iters, self.x_train_positions / self.geometry['Lx'], color='#2980b9', marker='x', s=35, label='Selected x/L')
                ax4.set_ylabel('Selected Load Position (x / L)', color='#2980b9')
                ax4.tick_params(axis='y', colors='#2980b9')
                ax4.set_ylim(-0.02, 1.02)
                ax3.set_title('Greedy Stress/Energy Convergence & Auto-Clustered x/L')
                fig.tight_layout()
            else:
                ax1 = fig.add_subplot(111); ax2 = ax1.twinx()
                b_cum = ax2.bar(mode_numbers, cum_energy_disp, width=0.62, color='#5dade2', alpha=0.55, edgecolor='#1f618d', linewidth=0.6, label='Cum. Energy (%)')
                l1 = ax1.semilogy(mode_numbers, energy_variance, '-ro', linewidth=2, markerfacecolor='r', zorder=5, label='Residual Energy Variance (%)')
                ax1.set_zorder(ax2.get_zorder() + 1)
                ax1.patch.set_visible(False)
                ax1.set_xlabel('Mode Number')
                ax1.set_ylabel('Residual Energy Variance (%)', color='r')
                ax1.tick_params(axis='y', colors='r')
                ax1.grid(True, which='both', linestyle='--', alpha=0.5)

                ax2.set_ylabel('Cum. Energy (%)', color='#1f618d')
                ax2.tick_params(axis='y', colors='#1f618d')
                ax2.set_ylim(99.5, 100.05)
                ax1.legend([l1[0], b_cum], ['Residual Var. (%)', 'Cum. Energy (%)'], loc='lower left', fontsize=8)
                ax1.set_title('ROM Analysis: Residual Energy Variance & Cumulative Energy')
            if hasattr(fig, 'canvas'): fig.canvas.draw_idle()
                                        
            if method_upper == 'GREEDY':
                recommended_modes = num_basis_avail
                threshold_str = f"Greedy Stress/Energy-Priority Basis: {num_basis_avail} orthonormal modes retained in residual order"
            else:
                modes_over_threshold = np.where(cum_energy_disp >= 100.00)[0]
                if len(modes_over_threshold) > 0:
                    recommended_modes = modes_over_threshold[0] + 3
                    threshold_str = f"Threshold (>=100%) reached at mode {modes_over_threshold[0] + 1}"
                else:
                    recommended_modes = min(15, num_basis_avail)
                    threshold_str = "Threshold (>=100%) not reached within snapshots"
                
            # Allow user input GUI control over n_modes_disp
            user_disp_mode = self.disp_modeEditField.text().strip() if hasattr(self, 'disp_modeEditField') else "Auto"
            if user_disp_mode.isdigit() and int(user_disp_mode) > 0:
                n_modes_disp = min(int(user_disp_mode), num_basis_avail)
                mode_selection_msg = f"Using User Input Disp Modes: {n_modes_disp} (Auto threshold recommendation: {recommended_modes})"
            else:
                n_modes_disp = min(recommended_modes, num_basis_avail)
                mode_selection_msg = f"Using Auto Recommended Disp Modes: {n_modes_disp}"
                if hasattr(self, 'disp_modeEditField'):
                    self.disp_modeEditField.setText(str(n_modes_disp))
                    
            mode_log = (
                f"\n--- Energy Variance & Mode Analysis ---\n"
                f"{threshold_str}\n"
                f"Auto Recommended Modes: {recommended_modes}\n"
                f"{mode_selection_msg}\n"
                f"Retained Displacement Energy: {cum_energy_disp[n_modes_disp-1]:.6f}%\n"
                f"Residual Energy Variance: {energy_variance[n_modes_disp-1]:.6e}%\n"
                f"---------------------------------------\n"
            )
            print(mode_log)
            current_log = self.TrainningTimeTextArea.toPlainText()
            self.TrainningTimeTextArea.setText(mode_log + current_log)
            QApplication.processEvents()
                                        
            self.Phi = self.Phi_full[:, :n_modes_disp]
            print("Projecting Stiffness Matrix...")
            self.K_rom = self.Phi.T @ (self.K_reduced @ self.Phi)
                                    
            num_modes = self.Phi.shape[1]
            # Initialize nodal stress ROM matrix
            self.Phi_nodal_stress = np.zeros((num_nodes * 6, num_modes))
                        
            msg = "Generating Exact Stress Modes...\n"; current_text = self.TrainningTimeTextArea.toPlainText()
            self.TrainningTimeTextArea.setText(msg + current_text); QApplication.processEvents()
                                    
            # Show progress dialog for stress mode generation
            stress_progress = QProgressDialog("Computing Stress Modes...", "Cancel", 0, num_modes, self)
            stress_progress.setWindowTitle("ROM Training - Stress Stage")
            stress_progress.setWindowModality(Qt.WindowModality.WindowModal)
            stress_progress.setStyleSheet("QProgressDialog { background-color: white; }")
            stress_progress.show()
                                    
            for m in range(num_modes):
                U_mode_full = np.zeros(num_total_dof); U_mode_full[free_dofs] = self.Phi[:, m]
                Sigma_mode_nodal, _ = self.PostProcess_Stress_3Dsparse(self.B_global, self.D_mat, U_mode_full, self.node_coords, self.element_connectivity, self.element_type)
                self.Phi_nodal_stress[:, m] = Sigma_mode_nodal.flatten()
                stress_progress.setValue(m + 1)
                QApplication.processEvents()
                                    
            stress_progress.close()
                                        
            success_msg = f"Training Complete!\nModes retained: {n_modes_disp}\nEnergy: {cum_energy_disp[n_modes_disp-1]:.4f}%"
            QMessageBox.information(None, "ROM Success", success_msg)
                                    
            # MEMORY CLEANUP: Force garbage collection after heavy computations
            gc.collect()
        except Exception as e:
            QMessageBox.critical(None, "Training Error", f"Error:\n{str(e)}\n\n{traceback.format_exc()}")
            gc.collect()  # Clean up even on error
        finally:
                self.unlock_ui()

    def ReconstructROMButtonPushed(self):
        """Fast reconstructs ROM basis parameters, stiffness matrix projection, and stress modes
        using user-specified Disp Modes from self.disp_modeEditField without re-running FEM snapshot collection."""
        if not hasattr(self, 'Phi_full') or self.Phi_full is None or not hasattr(self, 'K_reduced') or self.K_reduced is None:
            QMessageBox.warning(None, "Reconstruction Warning", "No pre-computed ROM basis found.\nPlease click 'Start ROM Training' first to collect snapshots and compute SVD.")
            return

        self.lock_ui()
        try:
            num_snapshots = self.Phi_full.shape[1]
            cum_energy_disp = self.cum_energy_disp
            energy_variance = self.energy_variance
            free_dofs = self.bc_info['free_dofs_indices']
            num_total_dof = self.K_global.shape[0]
            num_nodes = self.node_coords.shape[0]

            modes_over_threshold = np.where(cum_energy_disp >= 100.00)[0]
            recommended_modes = modes_over_threshold[0] + 3 if len(modes_over_threshold) > 0 else min(15, num_snapshots)

            user_disp_mode = self.disp_modeEditField.text().strip() if hasattr(self, 'disp_modeEditField') else "Auto"
            if user_disp_mode.isdigit() and int(user_disp_mode) > 0:
                n_modes_disp = min(int(user_disp_mode), num_snapshots)
                mode_selection_msg = f"Reconstructing with User Input Disp Modes: {n_modes_disp} (Auto recommendation: {recommended_modes})"
            else:
                n_modes_disp = min(recommended_modes, num_snapshots)
                mode_selection_msg = f"Reconstructing with Auto Recommended Disp Modes: {n_modes_disp}"
                if hasattr(self, 'disp_modeEditField'):
                    self.disp_modeEditField.setText(str(n_modes_disp))

            mode_log = (
                f"\n*** Fast ROM Reconstruction ***\n"
                f"{mode_selection_msg}\n"
                f"Retained Displacement Energy: {cum_energy_disp[n_modes_disp-1]:.6f}%\n"
                f"Residual Energy Variance: {energy_variance[n_modes_disp-1]:.6e}%\n"
                f"-------------------------------\n"
            )
            print(mode_log)
            current_log = self.TrainningTimeTextArea.toPlainText()
            self.TrainningTimeTextArea.setText(mode_log + current_log)
            QApplication.processEvents()

            # 1. Update basis
            self.Phi = self.Phi_full[:, :n_modes_disp]

            # 2. Re-project Stiffness Matrix
            print("Re-projecting Stiffness Matrix...")
            self.K_rom = self.Phi.T @ (self.K_reduced @ self.Phi)

            # 3. Re-generate Exact Stress Modes
            num_modes = self.Phi.shape[1]
            self.Phi_nodal_stress = np.zeros((num_nodes * 6, num_modes))

            msg = "Re-generating Stress Modes for updated mode count...\n"
            current_text = self.TrainningTimeTextArea.toPlainText()
            self.TrainningTimeTextArea.setText(msg + current_text); QApplication.processEvents()

            stress_progress = QProgressDialog(f"Reconstructing {num_modes} Stress Modes...", "Cancel", 0, num_modes, self)
            stress_progress.setWindowTitle("ROM Reconstruction - Stress Stage")
            stress_progress.setWindowModality(Qt.WindowModality.WindowModal)
            stress_progress.setStyleSheet("QProgressDialog { background-color: white; }")
            stress_progress.show()

            for m in range(num_modes):
                if stress_progress.wasCanceled():
                    break
                U_mode_full = np.zeros(num_total_dof); U_mode_full[free_dofs] = self.Phi[:, m]
                Sigma_mode_nodal, _ = self.PostProcess_Stress_3Dsparse(
                    self.B_global, self.D_mat, U_mode_full, self.node_coords, self.element_connectivity, self.element_type
                )
                self.Phi_nodal_stress[:, m] = Sigma_mode_nodal.flatten()
                stress_progress.setValue(m + 1)
                QApplication.processEvents()

            stress_progress.close()

            success_msg = f"ROM Reconstruction Complete!\nRetained Modes: {n_modes_disp}\nEnergy: {cum_energy_disp[n_modes_disp-1]:.4f}%\nReduced Matrix Size: {self.K_rom.shape[0]}x{self.K_rom.shape[1]}"
            QMessageBox.information(None, "Reconstruction Success", success_msg)

            gc.collect()
        except Exception as e:
            QMessageBox.critical(None, "Reconstruction Error", f"Error during reconstruction:\n{str(e)}\n\n{traceback.format_exc()}")
            gc.collect()
        finally:
            self.unlock_ui() 
                       
    def CheckAccuracyButtonPushed(self):
        self.lock_ui() 
        progress = None
        Sigma_fem_nodal = None
        Sigma_rom_nodal = None

        try:
            # 1. DATA INTEGRITY CHECKS
            if not all(hasattr(self, attr) and getattr(self, attr) is not None for attr in ['Phi', 'K_rom', 'Phi_nodal_stress']):
                raise ValueError("ROM data is missing. Train the ROM first.")
            if not hasattr(self, 'K_reduced') or self.K_reduced is None:
                raise ValueError("FEM System not solved. Apply BCs and Solve first.")
            if not hasattr(self, 'B_global') or self.B_global is None:
                raise ValueError("Stress recovery matrices missing. Re-assemble model.")

            # 2. INPUT PARSING
            try:
                x_pos = (self.ValidationLoadPositionSlider.value() / 100.0) * self.geometry['Lx'] 
                P_val = float(self.ValidationLoadNEditField.text())
                scale_factor = float(self.ScaleFactorEditField.text()) if self.ScaleFactorEditField.text() else 1.0
            except ValueError:
                QMessageBox.warning(self, "Input Error", "Load value and scale factor must be numeric.")
                return
                
            stress_type_plot = self.TypeofStressesDropDown_2.currentText()
           
            # 3. INITIALIZE PROGRESS
            progress = QProgressDialog("Validating FEM vs ROM...", "Cancel", 0, 4, self)
            progress.setWindowTitle("ROM Validation Engine")
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.show()
            
            self.AccuracyResultsTextArea.setText("*** Initializing Accuracy Check ***\n")
            QApplication.processEvents()

            # 4. LOAD VECTOR ASSEMBLY
            temp_loads = self.define_loads_at_pos(x_pos, P_val)
            F_temp = np.zeros(self.bc_info['total_dofs'])
            for j in range(len(temp_loads['point_nodes'])):
                node_id = temp_loads['point_nodes'][j]
                force_vec = temp_loads['point_load_values'][:, j]
                F_temp[node_id * 3 : node_id * 3 + 3] += force_vec
            
            free_dofs = self.bc_info['free_dofs_indices']
            F_red = F_temp[free_dofs]

            # ----------------------------------------------------------------
            # PRE-CONVERT: Do this BEFORE any timing window opens.
            # Ensures neither USS nor BCSS pays a hidden conversion cost.
            # ----------------------------------------------------------------
            K_reduced_csr = self.K_reduced.tocsr() if sp.issparse(self.K_reduced) else sp.csr_matrix(self.K_reduced)

            # ----------------------------------------------------------------
            # 5. FEM REFERENCE SOLVE  (averaged over N_REPEATS for stability)
            # Single-shot perf_counter at <50ms has high OS jitter. Averaging
            # gives comparable results regardless of snapshot method.
            # ----------------------------------------------------------------
            N_REPEATS = 5
            _fem_times = []
            for _r in range(N_REPEATS):
                _t = time.perf_counter()
                U_free_fem = spla.spsolve(K_reduced_csr, F_red)
                _fem_times.append(time.perf_counter() - _t)
            time_fem_solve = min(_fem_times)  # use min to exclude OS interrupts

            num_dof = self.bc_info['total_dofs']
            U_full_fem = np.zeros(num_dof)
            U_full_fem[free_dofs] = U_free_fem

            progress.setValue(1)

            # 6. FEM STRESS & PLOT  (single-shot: dominates computation, jitter is small)
            t0 = time.perf_counter()
            Sigma_fem_nodal, _ = self.PostProcess_Stress_3Dsparse(self.B_global, self.D_mat, U_full_fem, self.node_coords, self.element_connectivity, self.element_type)
            time_fem_stress = time.perf_counter() - t0

            if hasattr(self, 'UIAxes9'):
                self.plot_stresses(Sigma_fem_nodal, stress_type_plot, self.UIAxes9, U_full_fem, scale_factor, title_prefix="FEM Stress", data_label="FEM Stress (MPa)")

            progress.setValue(2)
            # NOTE: gc.collect() removed here — it invalidates CPU cache and
            # artificially slows the subsequent ROM timing relative to FEM timing.

            # ----------------------------------------------------------------
            # 7. ROM PROJECTED SOLVE  (averaged over same N_REPEATS)
            # With identical rank, USS and BCSS must produce the same time.
            # ----------------------------------------------------------------
            _rom_times = []
            for _r in range(N_REPEATS):
                _t = time.perf_counter()
                F_rom = self.Phi.T @ F_red
                alpha = np.linalg.solve(self.K_rom, F_rom)
                U_free_rom_proj = self.Phi @ alpha
                _rom_times.append(time.perf_counter() - _t)
            time_rom_solve = min(_rom_times)
            # Final alpha from last repeat — correct value for downstream use
            F_rom = self.Phi.T @ F_red
            alpha = np.linalg.solve(self.K_rom, F_rom)
            U_free_rom_proj = self.Phi @ alpha

            U_full_rom = np.zeros(num_dof)
            U_full_rom[free_dofs] = U_free_rom_proj

            progress.setValue(3)

            # 8. ROM STRESS RECONSTRUCTION (single-shot: dominated by matrix multiply)
            t0 = time.perf_counter()
            Sigma_rom_nodal = (self.Phi_nodal_stress @ alpha).reshape((-1, 6))
            time_rom_stress = time.perf_counter() - t0
            
            rel_error_Sigma = np.linalg.norm(Sigma_fem_nodal - Sigma_rom_nodal) / max(np.linalg.norm(Sigma_fem_nodal), 1e-12) * 100.0
            fem_max_stress = np.max(np.abs(Sigma_fem_nodal[:, 0])) / 1e6
            rom_max_stress = np.max(np.abs(Sigma_rom_nodal[:, 0])) / 1e6
            
            # Nodal Stress Field Absolute Error Matrix & NMAE Calculation
            abs_err_stress = np.abs(Sigma_fem_nodal - Sigma_rom_nodal)
            max_abs_err_stress = np.max(abs_err_stress)
            fem_peak_val = np.max(np.abs(Sigma_fem_nodal))
            NMAE_stress = (max_abs_err_stress / max(fem_peak_val, 1e-12)) * 100.0

            stress_col_map = {'Sigma_xx': 0, 'Sigma_yy': 1, 'Sigma_zz': 2, 'Tau_xy': 3, 'Tau_yz': 4, 'Tau_zx': 5}
            col_i = stress_col_map.get(stress_type_plot, 0)
            abs_err_comp = np.abs(Sigma_fem_nodal[:, col_i] - Sigma_rom_nodal[:, col_i])
            max_abs_err_comp = np.max(abs_err_comp)
            fem_peak_comp = np.max(np.abs(Sigma_fem_nodal[:, col_i]))
            NMAE_stress_comp = (max_abs_err_comp / max(fem_peak_comp, 1e-12)) * 100.0

            # Singular Zone Excluded NMAE (2 element layers around top-surface line load,
            # while preserving support boundaries and normalizing by global FEM peak stress)
            nx = max(int(self.mesh_params.get('nx', 50)), 1)
            nz = max(int(self.mesh_params.get('nz', 5)), 1)
            h_x = self.geometry['Lx'] / float(nx)
            h_z = self.geometry['Lz'] / float(nz)
            X_nodes = self.node_coords[:, 0]
            Z_nodes = self.node_coords[:, 2]
            z_load = np.max(Z_nodes)
            x_min_dom, x_max_dom = np.min(X_nodes), np.max(X_nodes)

            loaded_node_ids = temp_loads.get('point_nodes', np.array([], dtype=int))
            if len(loaded_node_ids) > 0:
                loaded_X = np.unique(X_nodes[loaded_node_ids])
                min_dx = np.min(np.abs(X_nodes[:, None] - loaded_X[None, :]), axis=1)
                dist_to_support = min(np.min(loaded_X - x_min_dom), np.min(x_max_dom - loaded_X))
            else:
                min_dx = np.abs(X_nodes - x_pos)
                dist_to_support = min(abs(x_pos - x_min_dom), abs(x_max_dom - x_pos))

            # Cap longitudinal exclusion radius so it never swallows the fixed support when load is near boundary
            r_excl_x = min(2.0 * h_x, max(0.45 * dist_to_support, 0.5 * h_x)) if dist_to_support > 1e-9 else 0.5 * h_x
            r_excl_z = min(2.0 * h_z, 0.6 * self.geometry['Lz'])
            r_excl = r_excl_x

            # Elliptical 2-element-layer mask around the top-surface line load (protects bottom fibers & supports)
            norm_dist_sq = (min_dx / max(r_excl_x, 1e-12))**2 + ((Z_nodes - z_load) / max(r_excl_z, 1e-12))**2
            non_singular_mask = norm_dist_sq > 1.0
            if not np.any(non_singular_mask):
                non_singular_mask = np.ones(len(X_nodes), dtype=bool)

            max_abs_err_excl = np.max(abs_err_stress[non_singular_mask])
            NMAE_stress_excl = (max_abs_err_excl / max(fem_peak_val, 1e-12)) * 100.0

            max_abs_err_comp_excl = np.max(abs_err_comp[non_singular_mask])
            NMAE_stress_comp_excl = (max_abs_err_comp_excl / max(fem_peak_comp, 1e-12)) * 100.0
            rel_error_Sigma_excl = (
                np.linalg.norm(Sigma_fem_nodal[non_singular_mask] - Sigma_rom_nodal[non_singular_mask])
                / max(np.linalg.norm(Sigma_fem_nodal), 1e-12) * 100.0
            )
            num_excl_nodes = int(np.sum(~non_singular_mask))

            error_plot_data = abs_err_stress

            if hasattr(self, 'UIAxes10'):
                self.plot_stresses(Sigma_rom_nodal, stress_type_plot, self.UIAxes10, U_full_rom, scale_factor, title_prefix="ROM Stress", data_label="ROM Stress (MPa)")

            if hasattr(self, 'UIAxes11'):
                self.plot_stresses(error_plot_data, stress_type_plot, self.UIAxes11, U_full_rom, scale_factor, title_prefix="Abs Error (NMAE)", data_label="Error (MPa)")
            
            progress.setValue(4)

            # 9. ERROR ANALYSIS
            norm_U_fem = np.linalg.norm(U_free_fem)
            rel_error_U = (np.linalg.norm(U_free_fem - U_free_rom_proj) / max(norm_U_fem, 1e-12)) * 100.0
            
            speed_up_solve = time_fem_solve / max(time_rom_solve, 1e-9)
            speed_up_stress = time_fem_stress / max(time_rom_stress, 1e-9)

            # 10. GENERATE REPORT
            results_text = (
                "--- ROM Type: Nodal Stress ROM ---\n\n"
                "--- DISPLACEMENT COMPARISON ---\n"
                f"FEM Max U: {np.max(np.abs(U_full_fem)):.4e} m\n"
                f"ROM Max U: {np.max(np.abs(U_full_rom)):.4e} m\n"
                f"Relative Error: {rel_error_U:.4f} %\n\n"

                f"--- STRESS CHECK ({stress_type_plot}) ---\n"
                f"FEM Max Stress: {fem_max_stress:.2f} MPa\n"
                f"ROM Max Stress: {rom_max_stress:.2f} MPa\n"
                f"Relative Frobenius Error: {rel_error_Sigma:.4f} %\n"
                f"NMAE Stress (Global Field): {NMAE_stress:.4f} %\n"
                f"NMAE Stress ({stress_type_plot}): {NMAE_stress_comp:.4f} %\n\n"
                f"--- SINGULAR ZONE EXCLUDED (R > 2h = {r_excl*1000.0:.2f} mm, {num_excl_nodes} nodes excl.) ---\n"
                f"Singular Zone Excluded NMAE (Global): {NMAE_stress_excl:.4f} %\n"
                f"Singular Zone Excluded NMAE ({stress_type_plot}): {NMAE_stress_comp_excl:.4f} %\n"
                f"Singular Zone Excluded Frobenius Error: {rel_error_Sigma_excl:.4f} %\n\n"

                f"--- PERFORMANCE  (min of {N_REPEATS} runs — same rank = same time) ---\n"
                f"FEM Solve: {time_fem_solve:.6f} s\n"
                f"ROM Solve: {time_rom_solve:.6f} s\n"
                f"ROM is {speed_up_solve:.1f}x Faster\n\n"
                f"FEM Stress Reconstruction: {time_fem_stress:.6f} s\n"
                f"ROM Stress Reconstruction: {time_rom_stress:.6f} s\n"
                f"ROM Stress is {speed_up_stress:.1f}x Faster\n\n"
                f"FEM Total Time: {(time_fem_solve + time_fem_stress):.6f} s\n"
                f"ROM Total Time: {(time_rom_solve + time_rom_stress):.6f} s\n"
                f"Total System Speedup: {(time_fem_solve + time_fem_stress)/(time_rom_solve + time_rom_stress):.1f}x\n\n"
            )
            self.AccuracyResultsTextArea.setText(results_text)

        except Exception as e:
            QMessageBox.critical(None, "Accuracy Check Error", f"Calculations failed:\n{str(e)}")
            print(traceback.format_exc())
        finally:
            if progress: progress.close()
            self.unlock_ui()
            # Final RAM Cleanup
            Sigma_fem_nodal = None
            Sigma_rom_nodal = None
            gc.collect()


# =========================================================================
# APPLICATION ENTRY POINT
# =========================================================================
def main():
    """Application entry point."""
    app = QApplication(sys.argv)
    window = OfflinePreparationStudio()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
