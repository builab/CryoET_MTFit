import json
import os
import shutil
import queue
import subprocess
import sys
import sysconfig
import tempfile
import threading
import weakref

import numpy as np

from chimerax.core.tools import ToolInstance
from chimerax.core.commands import run
from chimerax.core.models import ADD_MODELS, REMOVE_MODELS
from chimerax.core.selection import SELECTION_CHANGED


_BUNDLE_DIR = os.path.dirname(os.path.abspath(__file__))

_OUTPUT_SUFFIX = {
    "fit":         "_fitted",
    "clean":       "_cleaned",
    "connect":     "_connected",
    "predict":     "_predicted",
    "pipeline":    "_processed",
    "pipeline_mt": "_processed",
    "twist":       "_twisted",
}

_JOINED_SUFFIX = "_joined"
_PLOTTED_STEPS = ("predict", "pipeline")  # batch steps that get a plot of the angles
_NUMBER_FIELD_WIDTH = 110  # pixels; fits "10000.00"


def _original_stem(name):
    """File name of the original picks behind a result: 'x_fitted_cleaned.star' -> 'x'."""
    stem = os.path.basename(name)
    if stem.lower().endswith(".star"):
        stem = stem[:-5]
    suffixes = (*_OUTPUT_SUFFIX.values(), _JOINED_SUFFIX)
    while True:
        suffix = next((x for x in suffixes if stem.endswith(x) and stem != x), None)
        if suffix is None:
            return stem
        stem = stem[:-len(suffix)]


def _find_picks_file(result_path, folder):
    """The original picks in `folder` that a result file was made from, or None."""
    path = os.path.join(folder, _original_stem(result_path) + ".star")
    if os.path.isfile(path) and os.path.abspath(path) != os.path.abspath(result_path):
        return path
    return None


_STEPS = ("pipeline", "fit", "clean", "connect", "predict")


def _chimerax_python():
    bin_dir = sysconfig.get_config_var("BINDIR")
    if not os.path.isdir(bin_dir):
        bin_dir = os.path.dirname(os.path.abspath(sys.executable))
    versioned = os.path.join(bin_dir, f"python{sys.version_info.major}.{sys.version_info.minor}")
    if os.path.exists(versioned):
        return versioned
    plain = os.path.join(bin_dir, "python3")
    if os.path.exists(plain):
        return plain
    return sys.executable


def _run_one(filepath, params, output_path, plot_path=None):
    """
    Run mt_fit.py on a single file. Returns (returncode, stderr).

    plot_path: where to write the plot of the predicted angles (steps with Predict only).
    """
    step = params["step"]
    mt_fit = os.path.join(_BUNDLE_DIR, "mt_fit.py")
    cmd = [_chimerax_python(), mt_fit, step, filepath,
           "--angpix", str(params["voxel_size"]),
           "-o", output_path]
    if step in ("fit", "pipeline", "pipeline_mt"):
        cmd += ["--sample_step", str(params["sample_step"]),
                "--min_seed",    str(params["min_seed"]),
                "--poly_order",  str(params["poly"])]
    if step in ("clean", "pipeline", "pipeline_mt"):
        cmd += ["--dist_thres",    str(params["clean_dist_thres"]),
                "--max_curvature", str(params["max_curvature"])]
    if step == "connect":
        # Same Basic-tab settings the full pipelines pass on to their Connect stage
        cmd += ["--sample_step", str(params["sample_step"]),
                "--min_seed",    str(params["min_seed"]),
                "--poly_order",  str(params["poly"])]
    if step in ("connect", "pipeline", "pipeline_mt"):
        cmd += ["--dist_extrapolate",  str(params["dist_extrapolate"]),
                "--overlap_thres",     str(params["overlap_thres"]),
                "--min_part_per_tube", str(params["min_part_per_tube"])]
    if step in ("predict", "pipeline"):
        # The pipeline's input is the original picks; a lone Predict gets them separately
        cmd += ["--template",     filepath if step == "pipeline" else params["template"],
                "--neighbor_rad", str(params["neighbor_rad"]),
                "--rot_smooth_window", str(params["rot_window"])]
        if plot_path:
            cmd += ["--plot", plot_path]
    if step == "twist":
        cmd += ["--twist_angle", str(params["twist_angle"])]
        if params.get("template"):
            cmd += ["--template", params["template"],
                    "--neighbor_rad", str(params["neighbor_rad"])]
    if step == "pipeline_mt":
        # Starts from the raw picks, so the input file itself says which way
        # the tubes point -- no separate template field needed here.
        cmd += ["--twist_angle", str(params["twist_angle"]),
                "--template", filepath,
                "--neighbor_rad", str(params["neighbor_rad"])]
    env = os.environ.copy()
    env["PYTHONPATH"] = _BUNDLE_DIR + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    return proc.returncode, proc.stderr


def _extract_stats(star_path):
    """Read a star file and return a dict of summary statistics."""
    stats = {"particles": 0, "tubes": 0, "parts_per_tube": "", "mean_psi": "", "mean_tilt": ""}
    try:
        import starfile
        df = starfile.read(star_path)
        if isinstance(df, dict):
            df = df.get("particles", next(iter(df.values())))
        stats["particles"] = len(df)
        names = df[TOMO_KEY].unique() if TOMO_KEY in df.columns else []
        stats["tomo_name"] = str(names[0]) if len(names) == 1 else None
        if "rlnHelicalTubeID" in df.columns:
            stats["tubes"] = int(df["rlnHelicalTubeID"].nunique())
            if stats["tubes"] > 0:
                ppt = len(df) / stats["tubes"]
                stats["parts_per_tube"] = f"{ppt:.1f}"
        if "rlnAnglePsi" in df.columns:
            stats["mean_psi"] = f"{df['rlnAnglePsi'].mean():.1f}"
        if "rlnAngleTilt" in df.columns:
            stats["mean_tilt"] = f"{df['rlnAngleTilt'].mean():.1f}"
    except Exception:
        pass
    return stats
    
# Debug for rlnTomoName problem with ArtiaX, strip rlnTomoName when save, let MT handle
from chimerax.artiax.particle.ParticleList import ParticleList

TOMO_KEY = "rlnTomoName"
def _save_particle_list_without_tomoname(model, save_path, key=TOMO_KEY, clean_markers=True):
    """Strip `key` (default rlnTomoName) from a ParticleList's data model and save it.

    Note: this modifies the live model. The column stays removed until the
    STAR file is reloaded.
    """
    if not isinstance(model, ParticleList):
        raise TypeError(f"Expected a ParticleList, got {type(model)}")

    # starfile/pathlib needs a plain str or path, not a set, list, etc.
    save_path = os.fspath(save_path)

    d = model.data

    # 1. Remove the column from the data model
    d._data_keys.pop(key, None)
    for _id, p in list(d) + list(d._orig_particles.items()):
        p._data_keys.pop(key, None)
        p._data.pop(key, None)
        p._alias.pop(key, None)

    # 2. Make the RELION writer skip the tomo-name handling
    #    (RELIONParticleData has these attributes; other formats may not)
    if hasattr(d, "name_prefix"):
        d.name_prefix = None
    if hasattr(d, "name_leading_zeros"):
        d.name_leading_zeros = None

    # 3. Optional: drop the attribute from the marker atoms
    if clean_markers:
        for m in model.markers.atoms:
            try:
                delattr(m, key)
            except Exception:
                pass

    # 4. Save
    d.write_file(save_path)
    return save_path 


def _set_tomo_name(star_path, tomo_name):
    """Set rlnTomoName for all particles of a STAR file, which ArtiaX drops or alters on saving."""
    import starfile
    blocks = starfile.read(star_path, always_dict=True)
    for df in blocks.values():
        if "rlnCoordinateX" in getattr(df, "columns", ()):
            df[TOMO_KEY] = tomo_name
    starfile.write(blocks, star_path, overwrite=True)


def _placements(model):
    """Position and orientation of every particle of a list, to tell whether it was edited."""
    return np.array([p.full_transform().matrix for _id, p in model.data], dtype=float)


def _same_placements(a, b):
    # Tolerant, as a list reopened from a file differs by rounding
    return a is not None and b is not None and a.shape == b.shape and np.allclose(a, b, atol=0.01)


def _default_params_json():
    """Default location of the saved parameters: the Desktop, or home if there is none."""
    from Qt.QtCore import QStandardPaths
    # Ask Qt rather than assume ~/Desktop, which can be renamed or moved (e.g. OneDrive)
    folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DesktopLocation)
    if not folder or not os.path.isdir(folder):
        folder = os.path.expanduser("~")
    return os.path.join(folder, "mtfit_params.json")


class MTFitTool(ToolInstance):

    SESSION_ENDURING = False
    SESSION_SAVE = False
    help = "help:user/tools/MTFit.html"

    def __init__(self, session, tool_name):
        super().__init__(session, tool_name)

        from chimerax.ui import MainToolWindow
        self.tool_window = MainToolWindow(self)
        # particle list -> weakref to the list, or path of the file, with its original picks
        self._picks_for = weakref.WeakKeyDictionary()
        self._browsed_picks = []
        self._undo = weakref.WeakKeyDictionary()     # joined list -> states before its joins
        self._watched = weakref.WeakKeyDictionary()  # list in the results table -> its trigger handlers
        self._edited = weakref.WeakSet()             # watched lists that ArtiaX reported as changed
        self._work_dir = tempfile.mkdtemp(prefix="mtfit_")
        self._build_ui()
        self.tool_window.manage(placement=None)

        self._add_handler    = session.triggers.add_handler(ADD_MODELS,    self._on_models_changed)
        self._remove_handler = session.triggers.add_handler(REMOVE_MODELS, self._on_models_changed)

        self._result_queue = queue.Queue()
        self._running = False
        self._results = []   # list of result dicts for CSV export

    def delete(self):
        self.session.triggers.remove_handler(self._add_handler)
        self.session.triggers.remove_handler(self._remove_handler)
        self.session.triggers.remove_handler(self._selection_handler)
        self._edit_timer.stop()
        for model, handlers in list(self._watched.items()):
            if not model.deleted:
                for triggers, handler in handlers:
                    triggers.remove_handler(handler)
        shutil.rmtree(self._work_dir, ignore_errors=True)
        super().delete()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        from Qt.QtWidgets import (
            QWidget, QVBoxLayout, QHBoxLayout, QTabWidget,
            QPushButton, QLabel, QDoubleSpinBox, QSpinBox,
            QComboBox, QFormLayout, QSizePolicy, QGroupBox,
            QLineEdit, QTableWidget, QTableWidgetItem,
            QAbstractItemView, QHeaderView, QFileDialog, QCheckBox,
            QToolButton,
        )
        from Qt.QtCore import Qt, QTimer

        parent = self.tool_window.ui_area
        main_layout = QVBoxLayout(parent)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        # ---- Model selector ----
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Particle list:"))
        self._model_combo = QComboBox()
        self._model_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._model_combo.currentIndexChanged.connect(self._refresh_join_tubes)
        self._model_combo.currentIndexChanged.connect(self._refresh_picks)
        model_row.addWidget(self._model_combo)
        refresh_btn = QPushButton("↻")
        refresh_btn.setFixedWidth(28)
        refresh_btn.setToolTip("Refresh model list")
        refresh_btn.clicked.connect(self._refresh_models)
        model_row.addWidget(refresh_btn)
        main_layout.addLayout(model_row)

        # ---- Original picks (template for Predict / Twist) ----
        picks_row = QHBoxLayout()
        self._picks_label = QLabel("Original picks:")
        self._picks_label.setToolTip(
            "The template-matching particle list that the tubes were fitted from.\n"
            "Fit and Connect set rlnAngleRot to 0; Predict copies the real angles back\n"
            "from these picks. Twist uses them for the direction of each tube (Psi and Tilt).\n"
            "Full pipelines start from the original picks, so they don't need this.")
        picks_row.addWidget(self._picks_label)
        self._picks_combo = QComboBox()
        self._picks_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._picks_combo.setToolTip(self._picks_label.toolTip())
        self._picks_combo.currentIndexChanged.connect(self._on_picks_chosen)
        picks_row.addWidget(self._picks_combo)
        self._picks_browse_btn = QPushButton("Browse…")
        self._picks_browse_btn.setFixedWidth(65)
        self._picks_browse_btn.clicked.connect(self._browse_picks)
        picks_row.addWidget(self._picks_browse_btn)
        main_layout.addLayout(picks_row)

        # ---- Step selector ----
        step_row = QHBoxLayout()
        step_row.addWidget(QLabel("Run:"))
        self._step_combo = QComboBox()
        self._step_combo.addItem("Full pipeline, cilia (Fit → Clean → Connect → Predict)", userData="pipeline")
        self._step_combo.addItem("Full pipeline, MT (Fit → Clean → Connect → Twist)", userData="pipeline_mt")
        self._step_combo.addItem("1. Fit only",                userData="fit")
        self._step_combo.addItem("2. Clean only",              userData="clean")
        self._step_combo.addItem("3. Connect only",            userData="connect")
        self._step_combo.addItem("4. Predict only (cilia)",    userData="predict")
        self._step_combo.addItem("5. Twist only (MT)",         userData="twist")
        self._step_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._step_combo.currentIndexChanged.connect(self._on_step_changed)
        step_row.addWidget(self._step_combo)
        main_layout.addLayout(step_row)

        # ---- Parameter tabs ----
        tabs = QTabWidget()

        basic_tab = QWidget()
        basic_form = QFormLayout(basic_tab)
        basic_form.setContentsMargins(8, 8, 8, 8)
        self._voxel_size  = self._float_spin(1.0,   100.0,  14.0, 1)
        self._sample_step = self._float_spin(1.0,   500.0,  82.0, 1)
        self._min_seed    = self._int_spin(2, 50, 6)
        self._poly        = self._int_spin(1, 5,  3)
        basic_form.addRow("Voxel size (Å/px):", self._voxel_size)
        basic_form.addRow("Sample step (Å):",   self._sample_step)
        basic_form.addRow("Min seed:",           self._min_seed)
        basic_form.addRow("Polynomial order:",   self._poly)
        tabs.addTab(basic_tab, "Basic")

        cc_tab = QWidget()
        cc_form = QFormLayout(cc_tab)
        cc_form.setContentsMargins(8, 8, 8, 8)
        self._clean_dist_thres  = self._float_spin(1.0,   500.0,   250.0,  1)
        self._max_curvature     = self._float_spin(0.0,   180.0,    0.0,  1)
        self._max_curvature.setToolTip(
            "Max bend angle between consecutive segments (degrees).\n"
            "Tubes exceeding this are removed. 0 = disabled."
        )
        self._dist_extrapolate  = self._float_spin(1.0, 10000.0, 2000.0, 10)
        self._overlap_thres     = self._float_spin(1.0,   500.0,  100.0,  1)
        self._min_part_per_tube = self._int_spin(1, 50, 5)
        cc_form.addRow("Clean dist threshold (Å):", self._clean_dist_thres)
        cc_form.addRow("Max curvature (°, 0=off):", self._max_curvature)
        cc_form.addRow("Extrapolate distance (Å):", self._dist_extrapolate)
        cc_form.addRow("Overlap threshold (Å):",    self._overlap_thres)
        cc_form.addRow("Min particles per tube:",   self._min_part_per_tube)
        tabs.addTab(cc_tab, "Clean / Connect")

        pred_tab = QWidget()
        pred_form = QFormLayout(pred_tab)
        pred_form.setContentsMargins(8, 8, 8, 8)
        self._neighbor_rad  = self._float_spin(1.0,  1000.0, 100.0, 1)
        self._twist_angle   = self._float_spin(-180.0, 180.0,  0.0, 0.1)
        self._rot_window = self._int_spin(5, 201, 31)
        self._rot_window.setToolTip(
            "Rot is fitted smoothly along each tube, from the original picks. This is the\n"
            "number of neighboring particles that each fit covers: larger is smoother.\n"
            "Keep it above the length of the steps caused by the template-matching\n"
            "angle grid, usually 10-20 particles.\n"
            "Tilt and Psi come from the line itself and need no smoothing.")
        pred_form.addRow("Neighbor radius (Å):", self._neighbor_rad)
        pred_form.addRow("Twist angle/particle (°):", self._twist_angle)

        pred_form.addRow("Rot smoothing window (particles):", self._rot_window)
        tabs.addTab(pred_tab, "Predict / Twist")

        # ---- Batch folders and parameters file: a tab, to keep the panel short ----
        batch_tab = QWidget()
        batch_form = QFormLayout(batch_tab)
        batch_form.setContentsMargins(8, 8, 8, 8)
        batch_form.setVerticalSpacing(6)

        def _small_button(text):
            # macOS push buttons are much taller than text fields and would
            # spread the rows apart; tool buttons are not
            button = QToolButton()
            button.setText(text)
            return button

        # Batch input folder
        folder_row = QHBoxLayout()
        self._batch_folder_edit = QLineEdit()
        self._batch_folder_edit.setPlaceholderText("Folder of .star files for batch run")
        browse_folder_btn = _small_button("Browse…")
        browse_folder_btn.clicked.connect(self._browse_batch_folder)
        folder_row.addWidget(self._batch_folder_edit)
        folder_row.addWidget(browse_folder_btn)
        batch_form.addRow("Batch folder:", folder_row)

        picks_folder_row = QHBoxLayout()
        self._picks_folder_edit = QLineEdit()
        self._picks_folder_edit.setPlaceholderText("Predict / Twist only (default: batch folder)")
        self._picks_folder_edit.setToolTip(
            "Folder with the original picks, matched by file name:\n"
            "x_fitted_cleaned_connected.star uses x.star")
        browse_picks_folder_btn = _small_button("Browse…")
        browse_picks_folder_btn.clicked.connect(self._browse_picks_folder)
        picks_folder_row.addWidget(self._picks_folder_edit)
        picks_folder_row.addWidget(browse_picks_folder_btn)
        batch_form.addRow("Original picks folder:", picks_folder_row)

        json_row = QHBoxLayout()
        self._json_edit = QLineEdit()
        self._json_edit.setPlaceholderText("Auto-saved to Desktop on each run")
        load_json_btn = _small_button("Load…")
        load_json_btn.clicked.connect(self._load_json)
        save_json_btn = _small_button("Save…")
        save_json_btn.clicked.connect(self._save_json_as)
        json_row.addWidget(self._json_edit)
        json_row.addWidget(load_json_btn)
        json_row.addWidget(save_json_btn)
        batch_form.addRow("Params JSON:", json_row)

        # Output folder
        out_row = QHBoxLayout()
        self._output_folder_edit = QLineEdit()
        self._output_folder_edit.setPlaceholderText("Where to save processed files")
        browse_out_btn = _small_button("Browse…")
        browse_out_btn.clicked.connect(self._browse_output_folder)
        out_row.addWidget(self._output_folder_edit)
        out_row.addWidget(browse_out_btn)
        batch_form.addRow("Output folder:", out_row)
        tabs.addTab(batch_tab, "Batch / Files")

        # Take only the height the fields need
        tabs.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self._tabs, self._batch_tab = tabs, batch_tab
        main_layout.addWidget(tabs)

        # ---- Two run buttons ----
        run_row = QHBoxLayout()
        self._run_btn = QPushButton("Run")
        self._run_btn.setMinimumHeight(32)
        self._run_btn.setToolTip("Run on the selected particle list model")
        self._run_btn.clicked.connect(self._run_single)
        self._run_batch_btn = QPushButton("Run Batch")
        self._run_batch_btn.setMinimumHeight(32)
        self._run_batch_btn.setToolTip("Run on all .star files in the Batch folder")
        self._run_batch_btn.clicked.connect(self._run_batch_clicked)
        run_row.addWidget(self._run_btn)
        run_row.addWidget(self._run_batch_btn)
        main_layout.addLayout(run_row)

        # ---- Manual Tube Join ----
        # Off by default, because picking expands every selection to a whole tube,
        # which must not happen while the user is selecting single particles, e.g.
        # to delete them. The controls below only show while it is on.
        self._join_check = QCheckBox("Manual Tube Join (tick to select whole tubes)")
        self._join_check.setToolTip(
            "On: selecting one particle selects its whole tube and fills Tube A/B.\n"
            "Off: particles are selected one by one as usual.")
        self._join_check.toggled.connect(self._on_join_mode_toggled)
        main_layout.addWidget(self._join_check)

        self._join_content = QWidget()
        self._join_content.setVisible(False)
        join_layout = QVBoxLayout(self._join_content)
        join_layout.setContentsMargins(20, 0, 0, 0)

        join_row = QHBoxLayout()
        join_row.addWidget(QLabel("Tube A:"))
        self._join_tube_a = QComboBox()
        self._join_tube_a.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._join_tube_a.currentIndexChanged.connect(self._on_join_tubes_edited)
        join_row.addWidget(self._join_tube_a)
        join_row.addWidget(QLabel("Tube B:"))
        self._join_tube_b = QComboBox()
        self._join_tube_b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._join_tube_b.currentIndexChanged.connect(self._on_join_tubes_edited)
        join_row.addWidget(self._join_tube_b)
        clear_join_btn = QPushButton("Clear")
        clear_join_btn.setToolTip("Empty Tube A and Tube B and start picking again")
        clear_join_btn.clicked.connect(self._clear_join_tubes)
        join_row.addWidget(clear_join_btn)
        refresh_join_btn = QPushButton("↻")
        refresh_join_btn.setFixedWidth(28)
        refresh_join_btn.setToolTip("Refresh tube list from the selected particle list")
        refresh_join_btn.clicked.connect(self._refresh_join_tubes)
        join_row.addWidget(refresh_join_btn)
        join_layout.addLayout(join_row)

        self._join_hint = QLabel("")
        self._join_hint.setWordWrap(True)
        self._join_hint.setMinimumHeight(2 * self._join_hint.fontMetrics().lineSpacing())
        join_layout.addWidget(self._join_hint)

        join_btn_row = QHBoxLayout()
        self._join_btn = QPushButton("Join Selected Tubes")
        self._join_btn.setToolTip(
            "Join the two tubes in this particle list. Nothing is written to your file until you Save.")
        self._join_btn.clicked.connect(self._join_selected_tubes)
        join_btn_row.addWidget(self._join_btn, 1)
        self._undo_btn = QPushButton("Undo Join")
        self._undo_btn.setToolTip("Bring the particle list back to how it was before the last join")
        self._undo_btn.clicked.connect(self._undo_join)
        join_btn_row.addWidget(self._undo_btn)
        join_layout.addLayout(join_btn_row)
        main_layout.addWidget(self._join_content)

        self._join_model = None
        self._join_pid_to_tube = {}
        self._join_tube_to_pids = {}
        self._join_particle_count = 0
        self._selection_handler = self.session.triggers.add_handler(
            SELECTION_CHANGED, self._on_chimerax_selection_changed)

        # ---- Results table ----
        self._results_group = QGroupBox(
            "Results  (⚠ Problematic = 0 tubes found OR <30% particles retained)"
        )
        results_layout = QVBoxLayout(self._results_group)

        csv_row = QHBoxLayout()
        self._auto_csv_lbl = QLabel("")
        csv_row.addWidget(self._auto_csv_lbl)
        csv_row.addStretch()
        clear_btn = QPushButton("Clear")
        clear_btn.setToolTip("Clear all rows and close any models MTFit opened for them")
        clear_btn.clicked.connect(self._clear_results)
        csv_row.addWidget(clear_btn)
        combine_btn = QPushButton("Combine Selected…")
        combine_btn.setToolTip("Combine the checked output files into one STAR file")
        combine_btn.clicked.connect(self._combine_selected)
        csv_row.addWidget(combine_btn)
        save_csv_btn = QPushButton("Save CSV…")
        save_csv_btn.setToolTip("Save an additional copy of the results table")
        save_csv_btn.clicked.connect(self._save_csv)
        csv_row.addWidget(save_csv_btn)
        results_layout.addLayout(csv_row)

        # col 0 = checkbox, 1 = File, 2 = Status, 3-9 = stats / action
        self._table = QTableWidget(0, 9)
        self._table.setHorizontalHeaderLabels(
            ["", "File", "Status", "In ✦", "Out ✦", "Tubes", "Pts/Tube", "Mean Psi°", "Actions"]
        )
        hh = self._table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Fixed)
        hh.resizeSection(0, 28)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        for col in (2, 3, 4, 5, 6, 7, 8):
            hh.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.verticalHeader().setVisible(False)
        self._table.setMinimumHeight(150)
        results_layout.addWidget(self._table)

        # "Select all" checkbox living in the first column header
        from Qt.QtWidgets import QCheckBox as _QCheckBox
        self._header_cb = _QCheckBox(hh)
        self._header_cb.setToolTip("Select / deselect all rows")
        self._header_cb.clicked.connect(self._on_header_checkbox_clicked)
        hh.sectionResized.connect(lambda *_: self._position_header_checkbox())
        hh.geometriesChanged.connect(self._position_header_checkbox)
        hh.sectionClicked.connect(
            lambda sec: self._header_cb.click() if sec == 0 else None)
        QTimer.singleShot(0, self._position_header_checkbox)

        self._results_group.setVisible(False)
        main_layout.addWidget(self._results_group, 1)
        main_layout.addStretch()  # keeps the rest at the top while there are no results

        # Poll timer for batch background results
        self._poll_timer = QTimer()
        self._poll_timer.timeout.connect(self._poll_results)

        # Edits arrive as many events in a row; look at the lists once they settle
        self._edit_timer = QTimer()
        self._edit_timer.setSingleShot(True)
        self._edit_timer.setInterval(300)
        self._edit_timer.timeout.connect(self._refresh_rows)

        self._refresh_models()
        self._refresh_join_tubes()
        self._on_step_changed()

    # ------------------------------------------------------------------
    # Widget helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _typing_only(spin):
        """Make a spin box a plain number field: no arrows, no scrolling, same width for all."""
        from Qt.QtWidgets import QAbstractSpinBox
        spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spin.wheelEvent = lambda event: event.ignore()
        # macOS would otherwise size each field to the largest number it allows
        spin.setFixedWidth(_NUMBER_FIELD_WIDTH)
        return spin

    def _float_spin(self, lo, hi, default, step, suffix=""):
        from Qt.QtWidgets import QDoubleSpinBox
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setValue(default)
        w.setSingleStep(step)
        if suffix:
            w.setSuffix(f" {suffix}")
        return self._typing_only(w)

    def _int_spin(self, lo, hi, default):
        from Qt.QtWidgets import QSpinBox
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setValue(default)
        return self._typing_only(w)

    def _browse_output_folder(self):
        from Qt.QtWidgets import QFileDialog
        folder = QFileDialog.getExistingDirectory(None, "Select output folder")
        if folder:
            self._output_folder_edit.setText(folder)

    def _show_status(self, text):
        """Show a short message in ChimeraX's status line."""
        self.session.logger.status(f"MTFit: {text}")

    def _browse_picks_folder(self):
        from Qt.QtWidgets import QFileDialog
        folder = QFileDialog.getExistingDirectory(None, "Select folder with the original picks")
        if folder:
            self._picks_folder_edit.setText(folder)

    def _on_models_changed(self, trigger_name, changes):
        self._refresh_models()
        self._edit_timer.start()  # a list of the results table may have been closed

    def _on_step_changed(self):
        """Twist angle only ever reaches the CLI when Step is 'Twist only' or
        'Full pipeline, MT' -- the cilia pipeline and other steps never run a
        twist stage. Disable the field otherwise so it can't look like it's
        being applied when it silently isn't."""
        step = self._step_combo.itemData(self._step_combo.currentIndex())
        uses_twist = step in ("twist", "pipeline_mt")
        self._twist_angle.setEnabled(uses_twist)

        self._refresh_picks()

        if uses_twist:
            self._twist_angle.setToolTip(
                "Degrees added to rlnAngleRot per particle along each tube, in the\n"
                "direction the particles point. That direction is predicted from the\n"
                "original picks. With a 13-PF template it can be wrong for 14-PF\n"
                "microtubules."
            )
        else:
            self._twist_angle.setToolTip(
                "Only applied when Step is 'Twist only (MT)' or 'Full pipeline, "
                "MT' -- other steps never run a twist stage, so this value is "
                "ignored while a different step is selected."
            )

    def _first_model(self, opened):
        """Normalize the return value of an 'open' command run() call to a single model."""
        if isinstance(opened, (list, tuple)):
            opened = opened[0] if opened else None
        return opened if opened is not None and hasattr(opened, 'id') else None

    def _open_star(self, path):
        """Open a STAR file as a particle list and return its model, or None."""
        try:
            return self._first_model(run(self.session, f'open "{path}" format star'))
        finally:
            # ArtiaX brings its options panel to the front whenever a list is opened
            from Qt.QtCore import QTimer
            self._bring_to_front()
            QTimer.singleShot(0, self._bring_to_front)

    def _bring_to_front(self):
        try:
            self.tool_window.shown = True
        except Exception:
            pass  # the panel was closed in the meantime

    def _close_model(self, model):
        if model is None or model.deleted:
            return
        try:
            run(self.session, f'close {self._model_id_string(model)}')
        except Exception as e:
            self.session.logger.warning(f"MTFit: could not close {model.name}: {e}")

    def _select_model(self, model):
        """Choose a particle list in the menu at the top of the panel."""
        self._refresh_models()
        index = self._model_combo.findData(self._model_id_string(model))
        if index >= 0:
            self._model_combo.setCurrentIndex(index)

    def _confirm(self, question):
        from Qt.QtWidgets import QMessageBox
        yes, no = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No
        return QMessageBox.question(None, "MTFit", question, yes | no, no) == yes

    def _refresh_models(self):
        """Rebuild the particle list menu, keeping the current choice if it is still open."""
        previous_id = self._model_combo.currentData()
        self._model_combo.blockSignals(True)
        self._model_combo.clear()
        for m in self.session.models:
            if hasattr(m, 'name') and m.name.endswith('.star'):
                id_str = '#' + '.'.join(str(i) for i in m.id)
                self._model_combo.addItem(f"{id_str} — {m.name}", userData=id_str)
        if self._model_combo.count() == 0:
            self._model_combo.addItem("No particle lists found")
        elif previous_id:
            self._model_combo.setCurrentIndex(max(0, self._model_combo.findData(previous_id)))
        self._model_combo.blockSignals(False)

        self._refresh_picks()

        # Opening or closing an unrelated model must not discard the tubes picked so far
        if self._get_selected_model() is not self._join_model or not self._join_tube_to_pids:
            self._refresh_join_tubes()

    def _get_model_by_id(self, model_id):
        return next((m for m in self.session.models
                      if '#' + '.'.join(str(i) for i in m.id) == model_id), None)

    def _get_selected_model(self):
        idx = self._model_combo.currentIndex()
        model_id = self._model_combo.itemData(idx)
        if not model_id:
            return None
        return self._get_model_by_id(model_id)

    # ------------------------------------------------------------------
    # Original picks (template for Predict / Twist)
    # ------------------------------------------------------------------

    @staticmethod
    def _model_id_string(model):
        return '#' + '.'.join(str(i) for i in model.id)

    def _original_picks_of(self, model):
        """
        The original picks behind a particle list, as a model ID or file path, or None.

        Uses what MTFit recorded when it made the list or what the user chose for it,
        else an open list with the same name minus MTFit's suffixes.
        """
        if model is None:
            return None
        known = self._picks_for.get(model)
        if isinstance(known, str):
            if os.path.isfile(known):
                return known
        elif known is not None:
            picks = known()
            if picks is not None and any(m is picks for m in self.session.models):
                return self._model_id_string(picks)
        stem = _original_stem(model.name)
        for m in self.session.models:
            if m is not model and getattr(m, 'name', None) == stem + ".star":
                return self._model_id_string(m)
        return None

    def _remember_picks(self, model, picks):
        """Record the original picks (model ID, file path or None) of a particle list."""
        if model is None:
            return
        if picks is None:
            self._picks_for.pop(model, None)
        elif picks.startswith('#'):
            self._picks_for[model] = weakref.ref(self._get_model_by_id(picks))
        else:
            self._picks_for[model] = picks

    def _refresh_picks(self, *_):
        """Rebuild the Original picks menu for the current particle list and step."""
        step = self._step_combo.currentData()
        used = step in ("predict", "twist")
        model = self._get_selected_model()
        self._picks_combo.blockSignals(True)
        self._picks_combo.clear()
        self._picks_combo.addItem(
            {"predict": "Select the original picks…",
             "twist": "None (tube directions stay as they are)",
             "pipeline": "Not needed: uses the particle list above",
             "pipeline_mt": "Not needed: uses the particle list above"}.get(
                 step, "Not needed for this step"), userData=None)
        if used:
            for m in self.session.models:
                # The list being processed has no real angles of its own to offer
                if m is not model and getattr(m, 'name', '').endswith('.star'):
                    id_str = self._model_id_string(m)
                    self._picks_combo.addItem(f"{id_str} — {m.name}", userData=id_str)
            for path in self._browsed_picks:
                self._picks_combo.addItem(os.path.basename(path), userData=path)
            picks = self._original_picks_of(model)
            if picks is not None:
                self._picks_combo.setCurrentIndex(max(0, self._picks_combo.findData(picks)))
        self._picks_combo.blockSignals(False)
        for w in (self._picks_label, self._picks_combo, self._picks_browse_btn):
            w.setEnabled(used)

    def _on_picks_chosen(self, *_):
        self._remember_picks(self._get_selected_model(), self._picks_combo.currentData())

    def _browse_picks(self):
        from Qt.QtWidgets import QFileDialog
        path, _ = QFileDialog.getOpenFileName(
            None, "Select the original picks", "", "STAR files (*.star)")
        if not path:
            return
        if path not in self._browsed_picks:
            self._browsed_picks.append(path)
        self._remember_picks(self._get_selected_model(), path)
        self._refresh_picks()

    # ------------------------------------------------------------------
    # Manual Tube Join
    # ------------------------------------------------------------------

    def _refresh_join_tubes(self):
        """Rebuild the Tube A/B dropdowns from the currently selected particle list."""
        self._join_tube_a.blockSignals(True)
        self._join_tube_b.blockSignals(True)
        self._join_tube_a.clear()
        self._join_tube_b.clear()
        # Start empty, so that picks in the 3D view have a free slot to go to
        self._join_tube_a.addItem("Select…", userData=None)
        self._join_tube_b.addItem("Select…", userData=None)

        model = self._get_selected_model()
        self._join_model = model
        self._join_pid_to_tube = {}
        self._join_tube_to_pids = {}
        self._join_particle_count = len(getattr(model, 'particle_ids', ()))

        if not self._join_check.isChecked():
            pass  # nothing to list until the user turns tube picking on
        elif model is None:
            self.session.logger.info("MTFit: Manual Join — no particle list selected.")
        elif not (hasattr(model, 'get_particle') and hasattr(model, 'particle_ids')):
            self.session.logger.warning(
                f"MTFit: Manual Join — selected model ({type(model).__name__}) "
                "isn't an ArtiaX particle list.")
        else:
            tube_to_pids = {}
            pid_to_tube = {}
            n_errors = 0
            last_error = None
            for pid in model.particle_ids:
                try:
                    raw_tube_id = model.get_particle(pid)['rlnHelicalTubeID']
                except Exception as e:
                    n_errors += 1
                    last_error = e
                    continue
                tube_id = int(round(raw_tube_id))
                pid_to_tube[pid] = tube_id
                tube_to_pids.setdefault(tube_id, []).append(pid)
            self._join_pid_to_tube = pid_to_tube
            self._join_tube_to_pids = tube_to_pids

            if n_errors and not tube_to_pids:
                self.session.logger.warning(
                    f"MTFit: Manual Join — could not read rlnHelicalTubeID for any of "
                    f"{n_errors} particles ({last_error!r}). Available attributes: "
                    f"{model.get_particle(model.particle_ids[0]).attributes() if model.size else 'n/a'}")
            elif n_errors:
                self.session.logger.info(
                    f"MTFit: Manual Join — {n_errors} particle(s) missing rlnHelicalTubeID, skipped.")

            for tube_id in sorted(tube_to_pids.keys()):
                label = f"Tube {tube_id} ({len(tube_to_pids[tube_id])} pts)"
                self._join_tube_a.addItem(label, userData=tube_id)
                self._join_tube_b.addItem(label, userData=tube_id)

        self._join_tube_a.blockSignals(False)
        self._join_tube_b.blockSignals(False)
        self._update_join_state()

    def _on_join_mode_toggled(self, on):
        """Turn tube picking on or off with the Manual Tube Join checkbox."""
        self._join_content.setVisible(on)
        if on:
            self._refresh_join_tubes()
            # Use particles that are already selected as the first pick
            self._on_chimerax_selection_changed(None, None)
        else:
            # Don't leave whole tubes selected, where a later delete would remove them
            if self._join_tube_a.currentData() is not None or self._join_tube_b.currentData() is not None:
                self._clear_join_tubes()
            self._refresh_join_tubes()

    def _join_particles_changed(self):
        """True if particles were deleted or added since the tubes were last listed."""
        return len(self._join_model.particle_ids) != self._join_particle_count

    def _on_join_tubes_edited(self, *_):
        """A tube was chosen from one of the dropdowns."""
        self._highlight_join_selection()
        self._update_join_state()

    def _clear_join_tubes(self, *_):
        self._set_join_tubes(None, None)

    def _set_join_tubes(self, tube_a, tube_b):
        """Show these tubes (None = empty) in Tube A/B and highlight them in the 3D view."""
        for combo, tube_id in ((self._join_tube_a, tube_a), (self._join_tube_b, tube_b)):
            combo.blockSignals(True)
            # Item 0 is the empty "Select…" entry
            combo.setCurrentIndex(0 if tube_id is None else max(0, combo.findData(tube_id)))
            combo.blockSignals(False)
        self._highlight_join_selection()
        self._update_join_state()

    def _update_join_state(self, message=None):
        """Tell the user what to pick next, and allow joining only two different tubes."""
        tube_a = self._join_tube_a.currentData()
        tube_b = self._join_tube_b.currentData()
        ready = tube_a is not None and tube_b is not None and tube_a != tube_b
        self._join_btn.setEnabled(ready)
        self._undo_btn.setEnabled(bool(self._undo.get(self._join_model)
                                       if self._join_model is not None else None))
        if message is None:
            if not self._join_tube_to_pids:
                message = ("The particle list chosen at the top has no tubes. "
                           "Choose a fitted or connected one.")
            elif ready:
                message = (f"Ready to join tubes {tube_a} and {tube_b}. "
                           "Click a different tube to start over.")
            elif tube_a is None and tube_b is None:
                message = "Select a particle on each tube in the 3D view, or use the menus."
            elif tube_a == tube_b:
                message = "Tube A and Tube B are the same. Choose a different tube for one of them."
            else:
                message = (f"Tube {tube_a if tube_a is not None else tube_b} picked. "
                           "Now select a particle on the other tube.")
        self._join_hint.setText(message)

    def _highlight_join_selection(self):
        """Select both chosen tubes' particles in the 3D view."""
        model = self._join_model
        if model is None or not self._join_tube_to_pids:
            return
        wanted_pids = set()
        for combo in (self._join_tube_a, self._join_tube_b):
            wanted_pids.update(self._join_tube_to_pids.get(combo.currentData(), []))
        try:
            mask = np.array([pid in wanted_pids for pid in model.particle_ids], dtype=bool)
            # Only write real changes: each write makes ChimeraX report a new selection
            if not np.array_equal(mask, model.selected_particles):
                model.selected_particles = mask
        except Exception as e:
            self.session.logger.warning(f"MTFit: could not highlight tube selection: {e}")

    def _on_chimerax_selection_changed(self, trigger_name, data):
        """
        Fill Tube A/B from particles the user selects in the 3D view.

        One particle is enough to pick its whole tube. A selection covering two
        tubes fills both. A single tube goes to the first empty slot; if both are
        already filled, it starts a new pair.

        ChimeraX reports selection changes on the next frame, so this also runs
        after our own highlighting. It must therefore change nothing when the
        selection already matches Tube A/B.
        """
        model = self._join_model
        if not self._join_check.isChecked() or model is None or not self._join_tube_to_pids:
            return
        try:
            if model.deleted:
                return
            if self._join_particles_changed():
                self._refresh_join_tubes()
            mask = model.selected_particles
            if mask is None:
                return
            selected = {self._join_pid_to_tube[pid]
                        for pid, sel in zip(model.particle_ids, mask)
                        if sel and pid in self._join_pid_to_tube}
        except Exception:
            return

        if not selected:
            other = self._other_selected_particle_list()
            if other is not None:
                self._update_join_state(
                    f"The selected particles are in {other.name}. "
                    "Choose that particle list at the top to join its tubes.")
            return

        tube_a = self._join_tube_a.currentData()
        tube_b = self._join_tube_b.currentData()
        current = {t for t in (tube_a, tube_b) if t is not None}
        new = selected - current

        if len(selected) > 2:
            self._update_join_state(
                f"{len(selected)} tubes are selected. Select particles on two tubes only.")
            self._join_btn.setEnabled(False)  # the highlight no longer matches Tube A/B
            return
        if len(selected) == 2:
            if new:
                # Keep a tube that was already picked as Tube A
                tube_a, tube_b = sorted(selected, key=lambda t: (t not in current, t))
        elif new:
            tube_id = next(iter(new))
            if tube_a is None:
                tube_a = tube_id
            elif tube_b is None:
                tube_b = tube_id
            else:
                tube_a, tube_b = tube_id, None
        self._set_join_tubes(tube_a, tube_b)

    def _other_selected_particle_list(self):
        """Another open particle list that has selected particles, if any."""
        for m in self.session.models:
            if m is self._join_model or not hasattr(m, 'selected_particles'):
                continue
            mask = m.selected_particles
            if mask is not None and np.any(mask):
                return m
        return None

    def _join_selected_tubes(self):
        tube_a = self._join_tube_a.currentData()
        tube_b = self._join_tube_b.currentData()
        if tube_a is None or tube_b is None or tube_a == tube_b:
            self.session.logger.error("MTFit: pick two different tubes to join.")
            return
        model = self._join_model
        if model is None:
            self.session.logger.error("MTFit: no particle list selected.")
            return
        if self._join_particles_changed():
            self._refresh_join_tubes()
            self._update_join_state("The particle list has changed. Select the two tubes again.")
            return

        # The result keeps the list's name, so input and output need their own folders
        name = os.path.basename(model.name)
        if not name.lower().endswith('.star'):
            name += '.star'
        join_dir = tempfile.mkdtemp(dir=self._work_dir)
        before_star = os.path.join(join_dir, "before", name)
        joined_star = os.path.join(join_dir, "joined", name)
        os.makedirs(os.path.dirname(before_star))
        os.makedirs(os.path.dirname(joined_star))

        try:
            run(self.session, f'save "{before_star}" partlist {self._model_id_string(model)}')

            cmd = [_chimerax_python(), os.path.join(_BUNDLE_DIR, "mt_fit.py"), "join", before_star,
                   "--tube_a", str(int(tube_a)), "--tube_b", str(int(tube_b)),
                   "--angpix", str(self._voxel_size.value()),
                   "--poly_order", str(self._poly.value()),
                   "--sample_step", str(self._sample_step.value()),
                   "-o", joined_star]
            env = os.environ.copy()
            env["PYTHONPATH"] = _BUNDLE_DIR + os.pathsep + env.get("PYTHONPATH", "")
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if proc.returncode != 0:
                lines = [l for l in proc.stderr.strip().splitlines() if l.strip()]
                self.session.logger.error(
                    f"MTFit: join failed: {lines[-1] if lines else 'Unknown error'}")
                return

            row = self._row_of(model)
            if row is None:
                # A list the user opened: give it a row, so that it can be saved
                row = self._add_row(dict(
                    status="good", path=name, output_path=None, save_path=None, note="",
                    in_particles=len(model.particle_ids), **_extract_stats(before_star)))
                self._track_model(row, model)

            undo = self._undo.get(model, [])
            joined = self._replace_model(model, joined_star)
            self._undo[joined] = undo + [dict(star=before_star, after=_placements(joined))]
            self._update_join_state(
                f"Joined tubes {int(tube_a)} and {int(tube_b)}. Select two more tubes, "
                "or press Save in the results table.")
            self.session.logger.info(
                f"MTFit: joined tubes {int(tube_a)} and {int(tube_b)} in {name} (not saved yet)")
        except Exception as e:
            self.session.logger.error(f"MTFit: join failed: {e}")

    def _undo_join(self, *_):
        """Bring the current particle list back to how it was before its last join."""
        model = self._join_model
        undo = self._undo.get(model) if model is not None else None
        if not undo:
            return
        last = undo[-1]
        if not _same_placements(_placements(model), last["after"]) and not self._confirm(
                "You edited this particle list after the join. "
                "Undoing the join also undoes those edits. Continue?"):
            return
        try:
            restored = self._replace_model(model, last["star"])
            self._undo[restored] = undo[:-1]
            self._update_join_state("The last join was undone.")
        except Exception as e:
            self.session.logger.error(f"MTFit: could not undo the join: {e}")

    def _replace_model(self, model, star_path):
        """Open star_path in place of a particle list, keeping its look, row and original picks."""
        row = self._row_of(model)
        tomo_name = self._results[row].get("tomo_name") if row is not None else None
        if tomo_name:
            _set_tomo_name(star_path, tomo_name)

        new = self._open_star(star_path)
        if new is None:
            raise RuntimeError(f"could not open {star_path}")
        for attribute in ("color", "radius", "axes_size"):
            try:
                setattr(new, attribute, getattr(model, attribute))
            except Exception:
                pass  # only the look

        self._remember_picks(new, self._original_picks_of(model))
        for other, picks in list(self._picks_for.items()):
            if not isinstance(picks, str) and picks() is model:
                self._picks_for[other] = weakref.ref(new)
        if row is not None:
            self._track_model(row, new, saved=self._results[row].get("saved"))

        self._select_model(new)
        self._close_model(model)
        if row is not None:
            self._update_row(row)
        return new

    # ------------------------------------------------------------------
    # Batch folder + JSON
    # ------------------------------------------------------------------

    def _browse_batch_folder(self):
        from Qt.QtWidgets import QFileDialog
        folder = QFileDialog.getExistingDirectory(
            None, "Select folder containing .star files for batch"
        )
        if folder:
            self._batch_folder_edit.setText(folder)

    def _get_params(self):
        return dict(
            step             = self._step_combo.itemData(self._step_combo.currentIndex()),
            voxel_size       = self._voxel_size.value(),
            sample_step      = self._sample_step.value(),
            min_seed         = self._min_seed.value(),
            poly             = self._poly.value(),
            clean_dist_thres = self._clean_dist_thres.value(),
            max_curvature    = self._max_curvature.value(),
            dist_extrapolate = self._dist_extrapolate.value(),
            overlap_thres    = self._overlap_thres.value(),
            min_part_per_tube= self._min_part_per_tube.value(),
            neighbor_rad     = self._neighbor_rad.value(),
            twist_angle      = self._twist_angle.value(),
            rot_window       = self._rot_window.value(),
        )

    def _apply_params(self, p):
        step = p.get("step", "pipeline")
        idx = next((i for i in range(self._step_combo.count())
                    if self._step_combo.itemData(i) == step), 0)
        self._step_combo.setCurrentIndex(idx)
        self._voxel_size.setValue(p.get("voxel_size", 14.0))
        self._sample_step.setValue(p.get("sample_step", 82.0))
        self._min_seed.setValue(p.get("min_seed", 6))
        self._poly.setValue(p.get("poly", 3))
        self._clean_dist_thres.setValue(p.get("clean_dist_thres", 50.0))
        self._max_curvature.setValue(p.get("max_curvature", 0.0))
        self._dist_extrapolate.setValue(p.get("dist_extrapolate", 2000.0))
        self._overlap_thres.setValue(p.get("overlap_thres", 100.0))
        self._min_part_per_tube.setValue(p.get("min_part_per_tube", 5))
        self._neighbor_rad.setValue(p.get("neighbor_rad", 100.0))
        self._twist_angle.setValue(p.get("twist_angle", 0.0))
        # Not read from the old "rot_smooth_window", whose default of 5 is too small
        self._rot_window.setValue(p.get("rot_window", 31))

    def _auto_save_json(self):
        """Save params to the path in the JSON field, or default path if empty."""
        path = self._json_edit.text().strip()
        if not path:
            path = _default_params_json()
            self._json_edit.setText(path)
        try:
            with open(path, "w") as f:
                json.dump(self._get_params(), f, indent=2)
        except Exception as e:
            self.session.logger.warning(f"MTFit: could not save params JSON: {e}")

    def _load_json(self):
        from Qt.QtWidgets import QFileDialog
        path, _ = QFileDialog.getOpenFileName(
            None, "Load parameters JSON", "", "JSON files (*.json)"
        )
        if not path:
            return
        try:
            with open(path) as f:
                self._apply_params(json.load(f))
            self._json_edit.setText(path)
        except Exception as e:
            self.session.logger.error(f"MTFit: could not load params JSON: {e}")

    def _save_json_as(self):
        from Qt.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            None, "Save parameters JSON", self._json_edit.text().strip() or _default_params_json(),
            "JSON files (*.json)"
        )
        if not path:
            return
        try:
            with open(path, "w") as f:
                json.dump(self._get_params(), f, indent=2)
            self._json_edit.setText(path)
        except Exception as e:
            self.session.logger.error(f"MTFit: could not save params JSON: {e}")

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def _run_batch_clicked(self):
        if self._running:
            return
        folder = self._batch_folder_edit.text().strip()
        if not folder:
            self._tabs.setCurrentWidget(self._batch_tab)
            self.session.logger.error("MTFit: set a Batch folder first.")
            return
        self._auto_save_json()
        self._start_batch(folder)

    def _run_single(self):
        if self._running:
            return
        idx = self._model_combo.currentIndex()
        model_id = self._model_combo.itemData(idx)
        if not model_id:
            self.session.logger.error("No particle list selected.")
            return

        picks = self._picks_combo.currentData()  # None for steps that don't use them
        if self._step_combo.currentData() == "predict" and picks is None:
            self._show_status("choose the original picks for Predict")
            self.session.logger.error(
                "MTFit: Predict copies angles from the original template-matching picks. "
                "Choose them under 'Original picks', or use Browse… to find the file.")
            return

        self._auto_save_json()
        self._show_status("running…")
        self._run_btn.setEnabled(False)
        self._run_batch_btn.setEnabled(False)

        params = self._get_params()
        step   = params["step"]

        model = next((m for m in self.session.models
                      if '#' + '.'.join(str(i) for i in m.id) == model_id), None)
        if model is None:
            self._show_status("particle list not found")
            self._run_btn.setEnabled(True)
            self._run_batch_btn.setEnabled(True)
            return

        tmp_dir = tempfile.gettempdir()
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_name = os.path.basename(model.name)
        if not tmp_name.lower().endswith('.star'):
            tmp_name += '.star'
        tmp_star = os.path.join(tmp_dir, tmp_name)

        # Picks behind the result: Fit and the pipelines start from them, others inherit them
        result_picks = (model_id if step in ("fit", "pipeline", "pipeline_mt")
                        else picks or self._original_picks_of(model))

        result = None
        result_model = None
        picks_star = None
        try:
            run(self.session, f'save "{tmp_star}" partlist {model_id}')
            if picks is not None and picks.startswith('#'):
                # Own folder, as both lists can have the same name
                picks_star = os.path.join(tempfile.mkdtemp(prefix="mtfit_"), "original_picks.star")
                run(self.session, f'save "{picks_star}" partlist {picks}')
            params["template"] = picks_star or picks

            suffix   = _OUTPUT_SUFFIX[step]
            base     = os.path.splitext(tmp_name)[0]
            out_dir  = self._output_folder_edit.text().strip() or tmp_dir
            os.makedirs(out_dir, exist_ok=True)
            output_path = os.path.join(out_dir, f"{base}{suffix}.star")

            returncode, stderr = _run_one(tmp_star, params, output_path)

            if returncode != 0:
                lines = [l for l in stderr.strip().splitlines() if l.strip()]
                note  = lines[-1] if lines else "Unknown error"
                self._show_status("failed — see Log")
                self.session.logger.error(f"MTFit '{step}' failed:\n{stderr}")
                result = dict(status="failed", path=tmp_star, output_path=None,
                              in_particles="?", note=note,
                              particles=0, tubes=0, parts_per_tube="", mean_psi="", mean_tilt="")
            else:
                try:
                    import starfile as _sf
                    df_in = _sf.read(tmp_star)
                    if isinstance(df_in, dict):
                        df_in = df_in.get("particles", next(iter(df_in.values())))
                    in_count = len(df_in)
                except Exception:
                    in_count = "?"

                stats = _extract_stats(output_path)
                try:
                    result_model = self._open_star(output_path)
                    if result_model is not None:
                        self._remember_picks(result_model, result_picks)
                except Exception as e:
                    self.session.logger.warning(f"MTFit: could not auto-open result: {e}")
                self._show_status("done")
                # Without an output folder the file is only temporary: the first Save asks where
                has_folder = bool(self._output_folder_edit.text().strip())
                result = dict(status="good", path=tmp_star, output_path=output_path,
                              save_path=output_path if has_folder else None,
                              in_particles=in_count, note="", **stats)
        except Exception as e:
            self._show_status("error — see Log")
            self.session.logger.error(f"MTFit: unexpected error in '{step}': {e}")
            result = dict(status="failed", path=tmp_star, output_path=None,
                          in_particles="?", note=str(e),
                          particles=0, tubes=0, parts_per_tube="", mean_psi="", mean_tilt="")
        finally:
            for path in (tmp_star, picks_star):
                try:
                    os.remove(path)
                except Exception:
                    pass

        self._run_btn.setEnabled(True)
        self._run_batch_btn.setEnabled(True)
        row = self._add_row(result)
        if result_model is not None:
            self._track_model(row, result_model)

    # ------------------------------------------------------------------
    # Batch
    # ------------------------------------------------------------------

    def _start_batch(self, folder):
        star_files = sorted(
            os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".star")
        )
        params = self._get_params()
        picks_files = {}
        self._batch_step = params["step"]
        if params["step"] in ("predict", "twist"):
            picks_folder = self._picks_folder_edit.text().strip() or folder
            picks_files = {f: _find_picks_file(f, picks_folder) for f in star_files}
            # Originals kept next to the results are templates here, not input
            used = set(picks_files.values())
            star_files = [f for f in star_files if f not in used]
            missing = [os.path.basename(f) for f in star_files if picks_files[f] is None]
            if missing:
                self.session.logger.warning(
                    f"MTFit: no original picks found in {picks_folder} for "
                    f"{len(missing)} file(s): {', '.join(missing[:5])}"
                    f"{', …' if len(missing) > 5 else ''}")
        if not star_files:
            self.session.logger.error(f"No .star files to process in: {folder}")
            return

        if self._unsaved_rows() and not self._confirm(
                "A new batch clears the results table, and some lists in it have unsaved "
                "changes. They stay open, but can no longer be saved from the table. Continue?"):
            return

        self._running = True
        self._run_btn.setEnabled(False)
        self._run_batch_btn.setEnabled(False)
        self._results = []
        self._table.setRowCount(0)
        self._show_results()

        from Qt.QtWidgets import QTableWidgetItem
        for i, path in enumerate(star_files):
            self._table.insertRow(i)
            self._table.setItem(i, 0, QTableWidgetItem(""))
            self._table.setItem(i, 1, QTableWidgetItem(os.path.basename(path)))
            self._table.setItem(i, 2, QTableWidgetItem("⏳ Pending"))
            for col in range(3, 9):
                self._table.setItem(i, col, QTableWidgetItem(""))
            self._results.append({"status": "pending", "path": path})

        self._run_batch_btn.setText(f"Running 0 / {len(star_files)}…")
        self._poll_timer.start(200)

        out_dir  = self._output_folder_edit.text().strip() or folder
        os.makedirs(out_dir, exist_ok=True)
        threading.Thread(
            target=self._batch_worker,
            args=(star_files, params, out_dir, picks_files),
            daemon=True,
        ).start()

    def _batch_worker(self, files, params, out_dir, picks_files):
        for i, filepath in enumerate(files):
            step   = params["step"]
            suffix = _OUTPUT_SUFFIX[step]
            base   = os.path.splitext(os.path.basename(filepath))[0]
            output_path = os.path.join(out_dir, f"{base}{suffix}.star")
            plot_path = None
            if step in _PLOTTED_STEPS:
                plot_path = os.path.join(out_dir, f"{base}{suffix}_angles.png")
                if os.path.exists(plot_path):
                    os.remove(plot_path)  # never leave an old plot beside a new result

            try:
                import starfile
                df_in = starfile.read(filepath)
                if isinstance(df_in, dict):
                    df_in = df_in.get("particles", next(iter(df_in.values())))
                in_count = len(df_in)
            except Exception:
                in_count = "?"

            picks = picks_files.get(filepath)
            if step == "predict" and picks is None:
                returncode = 1
                stderr = f"Original picks not found: {_original_stem(filepath)}.star"
            else:
                returncode, stderr = _run_one(
                    filepath, dict(params, template=picks), output_path, plot_path)

            if returncode != 0:
                lines = [l for l in stderr.strip().splitlines() if l.strip()]
                note  = lines[-1] if lines else "Unknown error"
                result = dict(index=i, status="failed", path=filepath, output_path=None,
                              in_particles=in_count, note=note,
                              particles=0, tubes=0, parts_per_tube="", mean_psi="", mean_tilt="")
            else:
                stats = _extract_stats(output_path)
                out_p = stats["particles"]
                low   = (isinstance(in_count, int) and in_count > 0
                         and out_p / in_count < 0.3)
                prob  = (stats["tubes"] == 0 or low)
                if stats["tubes"] == 0:
                    note = "No tubes found"
                elif low:
                    pct  = int(100 * out_p / in_count)
                    note = f"Low yield ({pct}% kept)"
                elif step == "twist" and picks is None:
                    note = "No original picks: tube directions not set"
                elif plot_path and not os.path.exists(plot_path):
                    lines = [l for l in stderr.splitlines() if l.startswith("Angle plot")]
                    note = lines[-1] if lines else "Angle plot not made"
                else:
                    note = ""
                result = dict(index=i, status="problematic" if prob else "good",
                              path=filepath, output_path=output_path, save_path=output_path,
                              in_particles=in_count, note=note, **stats)

            self._result_queue.put(result)

        self._result_queue.put(None)  # sentinel

    def _poll_results(self):
        while True:
            try:
                result = self._result_queue.get_nowait()
            except queue.Empty:
                break

            if result is None:
                self._poll_timer.stop()
                self._running = False
                self._run_btn.setEnabled(True)
                self._run_batch_btn.setEnabled(True)
                good = sum(1 for r in self._results if r.get("status") == "good")
                prob = sum(1 for r in self._results
                           if r.get("status") in ("problematic", "failed"))
                self._run_batch_btn.setText("Run Batch")
                plots = [p for r in self._results if r.get("output_path")
                         for p in [os.path.splitext(r["output_path"])[0] + "_angles.png"]
                         if self._batch_step in _PLOTTED_STEPS and os.path.exists(p)]
                if plots:
                    self.session.logger.info(
                        f"MTFit: saved {len(plots)} angle plot(s) (*_angles.png) in "
                        f"{os.path.dirname(plots[0])}")
                self._show_status(f"batch done — {good} good, {prob} problematic")
                self._auto_save_csv()
                break

            i = result["index"]
            self._results[i] = result
            self._fill_row(i, result)
            done = sum(1 for r in self._results if r.get("status") != "pending")
            self._run_batch_btn.setText(f"Running {done} / {len(self._results)}…")

    # ------------------------------------------------------------------
    # Results table
    # ------------------------------------------------------------------

    def _show_results(self):
        self._results_group.setVisible(True)
        self._position_header_checkbox()

    def _add_row(self, result):
        """Append a result to the table and return its row number."""
        self._show_results()
        self._results.append(result)
        row = self._table.rowCount()
        self._table.insertRow(row)
        self._fill_row(row, result)
        return row

    @staticmethod
    def _model_of(result):
        """The open particle list of a row, or None."""
        ref = result.get("model")
        model = ref() if ref is not None else None
        return model if model is not None and not model.deleted else None

    def _row_of(self, model):
        return next((i for i, r in enumerate(self._results) if self._model_of(r) is model), None)

    def _track_model(self, row, model, **saved):
        """
        Make a particle list the open list of a row and watch it for edits.

        saved: placements of the list as last saved. By default the list is unedited.
        """
        result = self._results[row]
        result["model"] = weakref.ref(model)
        result["saved"] = saved["saved"] if "saved" in saved else _placements(model)
        if model not in self._watched:
            list_ref = weakref.ref(model)

            def on_edited(_name, _data):
                edited = list_ref()
                if edited is not None:
                    self._edited.add(edited)
                    self._edit_timer.start()

            # ArtiaX reports deleting, moving a marker and moving a surface/axes separately
            self._watched[model] = [
                (source.triggers, source.triggers.add_handler(name, on_edited))
                for source, name in ((model, "partlist changed"),
                                     (model.markers, "marker moved"),
                                     (model.collection_model, "models moved"))]

    def _refresh_rows(self):
        """Update the rows whose list was edited or closed."""
        for row, result in enumerate(self._results):
            if result.get("model") is None:
                continue
            model = self._model_of(result)
            if model is None:
                # Closed: the row stands for its file again
                result["model"] = None
                result["unsaved"] = False
                if result.get("output_path") and os.path.exists(result["output_path"]):
                    result.update(_extract_stats(result["output_path"]))
                self._fill_row(row, result)
            elif model in self._edited:
                self._update_row(row)
        self._edited.clear()
        for model in [m for m in self._watched if m.deleted]:
            del self._watched[model]

    def _update_row(self, row):
        """Show the current particles and unsaved state of a row's open list."""
        result = self._results[row]
        model = self._model_of(result)
        result["unsaved"] = not _same_placements(_placements(model), result.get("saved"))
        tubes = set()
        for pid in model.particle_ids:
            try:
                tubes.add(int(round(float(model.get_particle(pid)["rlnHelicalTubeID"]))))
            except Exception:
                pass
        count = len(model.particle_ids)
        result["particles"] = count
        result["tubes"] = len(tubes)
        result["parts_per_tube"] = f"{count / len(tubes):.1f}" if tubes else ""
        self._fill_row(row, result)

    def _unsaved_rows(self):
        """Rows whose open list has unsaved edits, including ones made a moment ago."""
        self._edited.update(m for m in map(self._model_of, self._results) if m is not None)
        self._refresh_rows()
        return [i for i, r in enumerate(self._results) if r.get("unsaved")]

    def _position_header_checkbox(self):
        """Centre the select-all checkbox inside the first header section."""
        hh = self._table.horizontalHeader()
        cb = self._header_cb
        w, h = cb.sizeHint().width(), cb.sizeHint().height()
        x = hh.sectionViewportPosition(0) + (hh.sectionSize(0) - w) // 2
        y = (hh.height() - h) // 2
        cb.setGeometry(x, y, w, h)
        cb.raise_()

    def _row_checkboxes(self):
        from Qt.QtWidgets import QCheckBox
        boxes = []
        for row in range(self._table.rowCount()):
            w = self._table.cellWidget(row, 0)
            cb = w.findChild(QCheckBox) if w is not None else None
            if cb is not None:
                boxes.append(cb)
        return boxes

    def _on_header_checkbox_clicked(self, checked):
        for cb in self._row_checkboxes():
            cb.blockSignals(True)
            cb.setChecked(checked)
            cb.blockSignals(False)

    def _sync_header_checkbox(self, *_):
        """Header box is checked only when every row box is checked."""
        boxes = self._row_checkboxes()
        state = bool(boxes) and all(cb.isChecked() for cb in boxes)
        self._header_cb.blockSignals(True)
        self._header_cb.setChecked(state)
        self._header_cb.blockSignals(False)

    def _fill_row(self, i, result):
        from Qt.QtWidgets import QTableWidgetItem, QPushButton, QCheckBox, QWidget, QHBoxLayout
        from Qt.QtGui import QColor
        from Qt.QtCore import Qt

        status = result["status"]
        if status == "good":
            label = "✓ Good"
            color = QColor(200, 240, 200)
        elif status == "problematic":
            label = "⚠ Problematic"
            color = QColor(255, 220, 150)
        elif status == "failed":
            label = "✗ Failed"
            color = QColor(255, 180, 180)
        else:
            label = "⏳ Running"
            color = None

        has_list = status in ("good", "problematic") and bool(
            result.get("output_path") or self._model_of(result))

        # col 0: checkbox (only for rows with output); kept when the row is updated
        if has_list and self._table.cellWidget(i, 0) is not None:
            pass
        elif has_list:
            cb_widget = QWidget()
            cb_layout = QHBoxLayout(cb_widget)
            cb_layout.setContentsMargins(4, 0, 4, 0)
            cb_layout.setAlignment(Qt.AlignCenter)
            cb = QCheckBox()
            cb.toggled.connect(self._sync_header_checkbox)
            cb_layout.addWidget(cb)
            self._table.setCellWidget(i, 0, cb_widget)
        else:
            self._table.setCellWidget(i, 0, None)
            self._table.setItem(i, 0, QTableWidgetItem(""))

        # cols 1-7: text data
        display_name = (os.path.basename(result["output_path"])
                        if result.get("output_path") else os.path.basename(result["path"]))
        if result.get("unsaved"):
            label = "● Unsaved"
            color = QColor(255, 235, 170)
        vals = [
            display_name,
            label,
            str(result.get("in_particles", "")),
            str(result.get("particles", "")),
            str(result.get("tubes", "")),
            str(result.get("parts_per_tube", "")),
            str(result.get("mean_psi", "")),
        ]
        for offset, val in enumerate(vals):
            col = offset + 1
            item = self._table.item(i, col) or QTableWidgetItem()
            item.setText(val)
            self._table.setItem(i, col, item)
            if color:
                item.setBackground(color)
        self._table.item(i, 1).setToolTip(display_name)  # the column can be narrow

        # col 8: action buttons
        if has_list and self._table.cellWidget(i, 8) is None:
            cell = QWidget()
            cell_layout = QHBoxLayout(cell)
            cell_layout.setContentsMargins(2, 2, 2, 2)
            cell_layout.setSpacing(3)
            for text, width, tip, action in (
                ("Open", 48, "Open this particle list and choose it at the top of the panel",
                 self._open_row),
                ("Save", 44, "Save your edits to this row's file, replacing it without asking.\n"
                             "Asks where to save only if there is no file yet.", self._save_row),
                ("As…", 36, "Save As: save to another file, which this row then uses",
                 self._save_row_as),
                ("✕", 24, "Close this row's list in ChimeraX (does not delete the file)",
                 self._remove_row),
            ):
                button = QPushButton(text)
                button.setFixedWidth(width)
                button.setToolTip(tip)
                button.clicked.connect(lambda _c, row=i, act=action: act(row))
                cell_layout.addWidget(button)
            self._table.setCellWidget(i, 8, cell)
            self._sync_header_checkbox()

    def _open_row(self, row):
        """Open a row's list, or go to it if it is already open."""
        result = self._results[row]
        model = self._model_of(result)
        if model is None:
            path = result["output_path"]
            try:
                model = self._open_star(path)
            except Exception as e:
                self.session.logger.warning(f"MTFit: could not open {path}: {e}")
            if model is None:
                return
            self._track_model(row, model)
        self._select_model(model)

    def _remove_row(self, row):
        model = self._model_of(self._results[row])
        if model is None:
            self.session.logger.info("MTFit: nothing open for this row.")
            return
        if row in self._unsaved_rows() and not self._confirm(
                f"{model.name} has unsaved changes. Close it and lose them?"):
            return
        self._close_model(model)
        self._refresh_rows()

    def _save_row(self, row):
        """Save a row's edits to its own file. Returns False if nothing could be saved."""
        unsaved = row in self._unsaved_rows()
        path = self._results[row].get("save_path")
        if not path:
            return self._save_row_as(row)
        if not unsaved and os.path.exists(path):
            self._show_status(f"{os.path.basename(path)} is already saved")
            return True
        return self._write_row(row, path)

    def _save_row_as(self, row):
        from Qt.QtWidgets import QFileDialog
        result = self._results[row]
        name = os.path.basename(result.get("output_path") or result["path"])
        folder = (os.path.dirname(result.get("save_path") or "")
                  or self._output_folder_edit.text().strip() or os.path.expanduser("~"))
        path, _ = QFileDialog.getSaveFileName(
            None, "Save particle list as", os.path.join(folder, name), "STAR files (*.star)")
        return self._write_row(row, path) if path else False

    def _write_row(self, row, path):
        """Write a row's list to a file, which becomes the row's file."""
        result = self._results[row]
        model = self._model_of(result)
        # Write next to the target and swap, so that a failed save can't damage the old file
        part = os.path.join(os.path.dirname(os.path.abspath(path)),
                            f".mtfit_saving_{os.path.basename(path)}")
        try:
            if model is not None:
                _save_particle_list_without_tomoname(model, part)
                if result.get("tomo_name"):
                    _set_tomo_name(part, result["tomo_name"])
            elif result.get("output_path") and os.path.exists(result["output_path"]):
                shutil.copyfile(result["output_path"], part)
            else:
                self.session.logger.error("MTFit: this list is closed and has no file to save.")
                return False
            os.replace(part, path)
        except Exception as e:
            self.session.logger.error(f"MTFit: could not save {path}: {e}")
            return False
        finally:
            if os.path.exists(part):
                os.remove(part)

        result.update(_extract_stats(path), output_path=path, save_path=path, unsaved=False)
        if model is not None:
            result["saved"] = _placements(model)
        self._fill_row(row, result)
        self._show_status(f"saved {os.path.basename(path)}")
        self.session.logger.info(f"MTFit: saved {path}")
        return True

    def _clear_results(self):
        if self._unsaved_rows() and not self._confirm(
                "Some particle lists have unsaved changes. Close them and lose the changes?"):
            return
        models = [self._model_of(r) for r in self._results]
        self._results = []
        self._table.setRowCount(0)
        for model in models:
            self._close_model(model)
        self._sync_header_checkbox()
        self._auto_csv_lbl.setText("")

    def _combine_selected(self):
        """Combine the checked output STAR files into one file."""
        from Qt.QtWidgets import QCheckBox, QFileDialog, QMessageBox

        checked_rows = []
        for row in range(self._table.rowCount()):
            cb_widget = self._table.cellWidget(row, 0)
            if cb_widget is None:
                continue
            cb = cb_widget.findChild(QCheckBox)
            if cb is not None and cb.isChecked():
                checked_rows.append(row)

        # Combine reads the files, so edits that aren't saved would be left out
        unsaved = [r for r in self._unsaved_rows() if r in checked_rows]
        if unsaved:
            names = "\n".join(self._table.item(r, 1).text() for r in unsaved)
            button = QMessageBox.StandardButton
            answer = QMessageBox.question(
                None, "MTFit",
                f"These lists have unsaved changes:\n{names}\n\n"
                "Save them before combining? No leaves the changes out.",
                button.Yes | button.No | button.Cancel, button.Yes)
            if answer == button.Cancel:
                return
            if answer == button.Yes and not all([self._save_row(r) for r in unsaved]):
                return

        paths = [self._results[r].get("output_path") for r in checked_rows]
        checked_paths = [p for p in paths if p and os.path.exists(p)]

        if not checked_paths:
            self.session.logger.warning("MTFit: no rows checked for combining.")
            return

        out_dir = self._output_folder_edit.text().strip() or os.path.expanduser("~")
        default = os.path.join(out_dir, "combined.star")
        out_path, _ = QFileDialog.getSaveFileName(
            None, "Save combined STAR file as", default, "STAR files (*.star)"
        )
        if not out_path:
            return

        try:
            from .utils.io import combine_star_files
            combine_star_files(checked_paths, out_path)
            self.session.logger.info(
                f"MTFit: combined {len(checked_paths)} files → {out_path}"
            )
        except Exception as e:
            self.session.logger.error(f"MTFit: combine failed: {e}")

    def _auto_save_csv(self):
        """Auto-save CSV to output folder after batch completes."""
        out_dir = self._output_folder_edit.text().strip()
        if not out_dir:
            return
        path = os.path.join(out_dir, "mtfit_results.csv")
        self._write_csv(path)
        self._auto_csv_lbl.setText(f"Auto-saved: {os.path.basename(path)}")
        self.session.logger.info(f"MTFit: results auto-saved to {path}")

    def _save_csv(self):
        from Qt.QtWidgets import QFileDialog
        default = os.path.join(
            self._output_folder_edit.text().strip() or os.path.expanduser("~"),
            "mtfit_results.csv"
        )
        path, _ = QFileDialog.getSaveFileName(
            None, "Save results as CSV", default, "CSV files (*.csv)"
        )
        if path:
            self._write_csv(path)

    def _write_csv(self, path):
        import csv
        headers = ["File", "Status", "Input particles", "Output particles",
                   "Tubes", "Particles/tube", "Mean Psi (deg)", "Note", "Output path"]
        try:
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(headers)
                for r in self._results:
                    w.writerow([
                        os.path.basename(r.get("path", "")),
                        r.get("status", ""),
                        r.get("in_particles", ""),
                        r.get("particles", ""),
                        r.get("tubes", ""),
                        r.get("parts_per_tube", ""),
                        r.get("mean_psi", ""),
                        r.get("note", ""),
                        r.get("output_path", ""),
                    ])
            self.session.logger.info(f"MTFit: results saved to {path}")
        except Exception as e:
            self.session.logger.error(f"MTFit: could not save CSV: {e}")