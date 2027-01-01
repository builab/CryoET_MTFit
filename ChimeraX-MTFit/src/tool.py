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
    "sort":        "_sorted",
}


def _suffix(params):
    """Ending of a result's file name: '_fitted', '_union', ..."""
    if params["step"] == "compare":
        return "_" + params["action"]
    return _OUTPUT_SUFFIX[params["step"]]


def _intersect_result(stderr):
    """Status fields for the results table, from what 'intersect' printed."""
    lines = [l for l in stderr.splitlines() if l.startswith("[intersect] ")]
    note = lines[-1][len("[intersect] "):] if lines else ""
    if note.startswith("No matching"):
        return dict(status="problematic", label="⚠ No match", note=note)
    return dict(status="good", note=note)

_JOINED_SUFFIX = "_joined"
_ACTIONS_COL = 6  # results table: checkbox, File, Status, Part, Tubes, Psi, Actions
_GROUPING, _CROSS_SECTION = "_grouping.json", "_cross_section.png"  # files made by Sort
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


def _sort_file(star_path, kind, folder=None):
    """Path of a file that goes with a sorted list: 'x_sorted.star' -> 'x_grouping.json'."""
    stem = os.path.splitext(os.path.basename(star_path))[0]
    suffix = _OUTPUT_SUFFIX["sort"]
    if stem.endswith(suffix) and stem != suffix:
        stem = stem[:-len(suffix)]
    return os.path.join(folder or os.path.dirname(star_path), stem + kind)


def _read_json(path):
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _is_manual_grouping(path):
    """True if a grouping file was made with Manual Sort."""
    return _read_json(path).get("_metadata", {}).get("method") == "manual"


def _sort_result(grouping_path):
    """Status fields for the results table, from the grouping file that Sort wrote."""
    info = _read_json(grouping_path).get("_metadata", {})
    if info.get("status") == "needs_manual":
        return dict(status="problematic", label="⚠ Needs manual sort", note=info.get("note", ""))
    return dict(status="good", note=info.get("note", ""))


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


def _ranges(tubes):
    """Tube IDs as short ranges: 1-9, 11, 13-15."""
    parts, tubes = [], sorted(tubes)
    for i, tube in enumerate(tubes):
        if i and tube == tubes[i - 1] + 1:
            continue
        end = tube
        while end + 1 in tubes:
            end += 1
        parts.append(str(tube) if end == tube else f"{tube}–{end}" if end > tube + 1
                     else f"{tube}, {end}")
    return ", ".join(parts)


def _sort_options(params):
    """Command line options of 'sort'."""
    options = ["--export-json", params["grouping"], "--plot", params["cross_section"]]
    if params.get("manual"):
        options += ["--manual", params["manual"]]
    elif params["n_cilia"]:
        options += ["--n_cilia", str(params["n_cilia"])]
    if not params["keep_stray"]:
        options.append("--remove_stray")
    return options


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
    if step == "sort":
        cmd += _sort_options(params)
    if step == "compare":
        cmd += ["--second", params["second"], "--action", params["action"],
                "--radius", str(params["radius"])]
        if params.get("pair"):
            cmd.append("--pair")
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


def _tube_id(model, pid):
    """Tube ID of a particle, or 0 if the list has none."""
    try:
        return float(model.get_particle(pid)["rlnHelicalTubeID"])
    except Exception:
        return 0.0


def _placements(model):
    """Position, orientation and tube of every particle, to tell whether a list was edited."""
    return np.array([[*np.ravel(p.full_transform().matrix), _tube_id(model, pid)]
                     for pid, p in model.data], dtype=float)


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
            QToolButton, QMenu, QButtonGroup,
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
        self._model_combo.currentIndexChanged.connect(
            lambda *_: self._refresh_second() if hasattr(self, '_second_combo') else None)
        model_row.addWidget(self._model_combo)
        refresh_btn = QPushButton("↻")
        refresh_btn.setFixedWidth(28)
        refresh_btn.setToolTip("Refresh model list")
        refresh_btn.clicked.connect(self._refresh_models)
        model_row.addWidget(refresh_btn)
        main_layout.addLayout(model_row)

        # ---- Original picks (template for Predict / Twist), shown only when used ----
        self._picks_row = QWidget()
        picks_row = QHBoxLayout(self._picks_row)
        picks_row.setContentsMargins(0, 0, 0, 0)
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
        main_layout.addWidget(self._picks_row)

        # ---- Step selector ----
        step_row = QHBoxLayout()
        step_row.addWidget(QLabel("Run:"))
        self._step_combo = QComboBox()
        self._step_combo.addItem("Full pipeline, cilia (Fit → Clean → Connect → Predict)", userData="pipeline")
        self._step_combo.addItem("Full pipeline, MT (Fit → Clean → Connect → Twist)", userData="pipeline_mt")
        self._step_combo.addItem("1. Fit",             userData="fit")
        self._step_combo.addItem("2. Clean",           userData="clean")
        self._step_combo.addItem("3. Connect",         userData="connect")
        self._step_combo.addItem("4. Predict (cilia)", userData="predict")
        self._step_combo.addItem("5. Twist (MT)",      userData="twist")
        self._step_combo.addItem("6. Sort (cilia)",    userData="sort")
        self._step_combo.addItem("7. Compare",         userData="compare")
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

        sort_tab = QWidget()
        sort_form = QFormLayout(sort_tab)
        sort_form.setContentsMargins(8, 8, 8, 8)
        self._n_cilia = QComboBox()
        self._n_cilia.addItem("Auto", userData=0)
        for n in range(1, 5):
            self._n_cilia.addItem(str(n), userData=n)
        self._n_cilia.setFixedWidth(_NUMBER_FIELD_WIDTH)
        self._n_cilia.setToolTip(
            "How many cilia the tomogram has. Not used by Manual Sort.")
        self._keep_stray = QCheckBox("Keep stray tubes")
        self._keep_stray.setChecked(True)
        self._keep_stray.setToolTip(
            "Stray tubes belong to no cilium: groups of fewer than 5 tubes, or tubes you leave\n"
            "out in Manual Sort.\n"
            "On: they stay in the result, marked with rlnCiliaGroup 0 and tube IDs from 101.\n"
            "Use this to judge how intact the cilia are.\n"
            "Off: they are removed. Use this for doublet-specific averaging.")
        settings_row = QHBoxLayout()
        settings_row.addWidget(QLabel("Number of cilia:"))
        settings_row.addWidget(self._n_cilia)
        settings_row.addSpacing(16)
        settings_row.addWidget(self._keep_stray)
        settings_row.addStretch()
        sort_form.addRow(settings_row)
        self._sort_tab = sort_tab
        tabs.addTab(sort_tab, "Sort")

        # ---- Compare: intersect, union or difference with a second list ----
        inter_tab = QWidget()
        inter_form = QFormLayout(inter_tab)
        inter_form.setContentsMargins(8, 8, 8, 8)
        second_row = QHBoxLayout()
        self._second_combo = QComboBox()
        self._second_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._second_combo.setToolTip(
            "The list to compare the particle list above with, for Run: an open list,\n"
            "or a file found with Browse…")
        self._browsed_second = []
        browse_second_btn = QToolButton()
        browse_second_btn.setText("Browse…")
        browse_second_btn.clicked.connect(self._browse_second)
        second_row.addWidget(self._second_combo)
        second_row.addWidget(browse_second_btn)
        inter_form.addRow("Second list:", second_row)

        set_row = QHBoxLayout()
        self._second_set_edit = QLineEdit()
        self._second_set_edit.setPlaceholderText("Folder or one combined file (For Batch)")
        self._second_set_edit.setToolTip(
            "For Run Batch. A folder: each file is paired with the file of the same\n"
            "tomogram in it. One combined file: each file uses its own tomogram's particles.\n"
            "Tomograms are matched by name, ignoring endings like _14.00Apx.")
        browse_set_btn = QToolButton()
        browse_set_btn.setText("Browse…")
        browse_set_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        browse_set_menu = QMenu(browse_set_btn)
        browse_set_menu.addAction("Folder…", self._browse_second_folder)
        browse_set_menu.addAction("Combined File…", self._browse_second_file)
        browse_set_btn.setMenu(browse_set_menu)
        set_row.addWidget(self._second_set_edit)
        set_row.addWidget(browse_set_btn)
        inter_form.addRow("Second set:", set_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(0)
        self._action_group = QButtonGroup(inter_tab)
        self._action_group.setExclusive(True)
        for action in ("Intersect", "Union", "Difference"):
            button = QPushButton(action)
            button.setCheckable(True)
            self._action_group.addButton(button)
            action_row.addWidget(button)
            button.setProperty("action", action.lower())
        self._action_group.buttons()[0].setChecked(True)
        self._action_group.buttonToggled.connect(self._describe_action)
        action_row.addStretch()
        inter_form.addRow("Action:", action_row)

        self._inter_radius = self._float_spin(1.0, 10000.0, 40.0, 1)
        self._inter_radius.valueChanged.connect(self._describe_action)
        self._inter_radius.setToolTip("Particles of the two lists this close count as the same")
        inter_form.addRow("Radius (Å):", self._inter_radius)
        self._action_text = QLabel("")
        self._action_text.setWordWrap(True)
        inter_form.addRow(self._action_text)
        self._inter_tab = inter_tab
        tabs.addTab(inter_tab, "Compare")
        self._describe_action()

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
        tabs.addTab(batch_tab, "Batch")

        # Take only the height the fields need
        tabs.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self._tabs, self._batch_tab, self._pred_tab = tabs, batch_tab, pred_tab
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
        self._join_check = QCheckBox("Manual Tube Join (pick tubes in 3D)")
        self._join_check.setToolTip(
            "On: selecting one particle selects its whole tube and fills Tube A/B.\n"
            "Off: particles are selected one by one as usual. Leaving this tab turns it off.")
        self._join_check.toggled.connect(self._on_join_mode_toggled)
        pred_form.addRow(self._join_check)

        self._join_content = QWidget()
        self._join_content.setVisible(False)
        join_layout = QVBoxLayout(self._join_content)
        join_layout.setContentsMargins(0, 0, 0, 0)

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
        join_layout.addWidget(self._join_hint)

        join_btn_row = QHBoxLayout()
        self._join_btn = QPushButton("Join Selected Tubes")
        self._join_btn.setToolTip(
            "Join the two tubes in this particle list. Nothing is written to your file until you Save.")
        self._join_btn.clicked.connect(self._join_selected_tubes)
        join_btn_row.addWidget(self._join_btn, 1)
        self._undo_btn = QPushButton("Undo")
        self._undo_btn.setToolTip("Bring the particle list back to how it was before the last change")
        self._undo_btn.clicked.connect(self._undo_join)
        join_btn_row.addWidget(self._undo_btn)
        join_layout.addLayout(join_btn_row)
        pred_form.addRow(self._join_content)

        # ---- Manual Sort ----
        self._sort_check = QCheckBox("Manual Sort (pick tubes in 3D)")
        self._sort_check.setToolTip(
            "Group tubes into cilia by hand and choose tube 1 of each.\n"
            "On: selecting one particle selects its whole tube.\n"
            "Off: particles are selected one by one as usual. Leaving this tab turns it off.")
        self._sort_check.toggled.connect(self._on_sort_mode_toggled)
        sort_form.addRow(self._sort_check)

        self._sort_content = QWidget()
        self._sort_content.setVisible(False)
        sort_layout = QVBoxLayout(self._sort_content)
        sort_layout.setContentsMargins(0, 0, 0, 0)

        self._sort_hint = QLabel("")
        self._sort_hint.setWordWrap(True)
        sort_layout.addWidget(self._sort_hint)

        group_row = QHBoxLayout()
        self._group_btn = QPushButton("Group as Cilium")
        self._group_btn.setToolTip("Put the selected tubes in a cilium of their own")
        self._group_btn.clicked.connect(self._group_picked)
        self._tube_1_btn = QPushButton("Set as Tube 1")
        self._tube_1_btn.setToolTip("Start the numbering of its cilium at the selected tube")
        self._tube_1_btn.clicked.connect(self._set_picked_first)
        self._leave_out_btn = QPushButton("Leave Out")
        self._leave_out_btn.setToolTip(
            "Mark the selected tubes as stray. 'Keep stray tubes' in the Sort tab decides\n"
            "whether they stay in the list.")
        self._leave_out_btn.clicked.connect(self._leave_out_picked)
        self._sort_clear_btn = QPushButton("Clear")
        self._sort_clear_btn.setToolTip("Deselect all tubes")
        self._sort_clear_btn.clicked.connect(lambda: self._pick_sort_tubes(()))
        for button in (self._group_btn, self._tube_1_btn, self._leave_out_btn, self._sort_clear_btn):
            group_row.addWidget(button)
        sort_layout.addLayout(group_row)

        self._sort_table = QTableWidget(0, 4)
        self._sort_table.setHorizontalHeaderLabels(["Cilium", "Tubes", "Tube 1", "Reverse"])
        self._sort_table.setToolTip("Click a row to select its tubes in the 3D view")
        sort_header = self._sort_table.horizontalHeader()
        for col in (0, 2, 3):
            sort_header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        sort_header.setSectionResizeMode(1, QHeaderView.Stretch)
        self._sort_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._sort_table.setSelectionMode(QAbstractItemView.NoSelection)
        self._sort_table.verticalHeader().setVisible(False)
        self._sort_table.cellClicked.connect(self._on_sort_row_clicked)
        sort_layout.addWidget(self._sort_table)

        sort_btn_row = QHBoxLayout()
        self._sort_btn = QPushButton("Sort Tubes")
        self._sort_btn.setToolTip(
            "Number the doublets clockwise around each cilium, looking along the direction the\n"
            "particles point. Nothing is written to your file until you Save.")
        self._sort_btn.clicked.connect(self._sort_manually)
        sort_btn_row.addWidget(self._sort_btn, 1)
        self._sort_undo_btn = QPushButton("Undo")
        self._sort_undo_btn.setToolTip("Bring the particle list back to how it was before the last change")
        self._sort_undo_btn.clicked.connect(self._undo_join)
        sort_btn_row.addWidget(self._sort_undo_btn)
        sort_layout.addLayout(sort_btn_row)
        sort_form.addRow(self._sort_content)

        # Each tab is only as tall as itself, not as the tallest one
        tabs.currentChanged.connect(self._on_tab_changed)
        self._on_tab_changed()

        self._sort_model = None    # list that the groups below are for
        self._sort_tubes = set()   # its tubes
        self._sort_groups = []     # cilia made by the user: dicts of tubes, first, reverse
        self._sort_rest = dict(first=None, reverse=False)  # the cilium of all remaining tubes
        self._sort_stray = set()
        self._sort_picked = set()

        self._join_model = None
        self._join_pid_to_tube = {}
        self._join_tube_to_pids = {}
        self._join_particle_count = 0
        self._selection_handler = self.session.triggers.add_handler(
            SELECTION_CHANGED, self._on_chimerax_selection_changed)

        # ---- Results table ----
        self._results_group = QGroupBox("Results")
        self._results_group.setToolTip(
            "⚠ Problematic: no tubes found, or fewer than 30% of the particles kept")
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
        combine_btn.setToolTip("Combine the checked output files into one STAR file.\n"
                               "With nothing checked, choose a folder: every STAR file in it written by\n"
                               "MTFit is combined.")
        combine_btn.clicked.connect(self._combine_selected)
        csv_row.addWidget(combine_btn)
        save_csv_btn = QPushButton("Save CSV…")
        save_csv_btn.setToolTip("Save an additional copy of the results table")
        save_csv_btn.clicked.connect(self._save_csv)
        csv_row.addWidget(save_csv_btn)
        results_layout.addLayout(csv_row)

        # col 0 = checkbox, 1 = File, 2 = Status, 3-5 = stats, 6 = actions
        self._table = QTableWidget(0, _ACTIONS_COL + 1)
        self._table.setHorizontalHeaderLabels(
            ["", "File", "Status", "Part", "Tubes", "Psi°", "Actions"]
        )
        for col, tip in ((3, "Number of particles in the result"),
                         (5, "Mean Psi of the particles (degrees)")):
            self._table.horizontalHeaderItem(col).setToolTip(tip)
        hh = self._table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Fixed)
        hh.resizeSection(0, 28)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        for col in range(2, _ACTIONS_COL + 1):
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

    def _on_tab_changed(self, *_):
        """Size the tabs to the open one, and stop picking tubes in a tab that is closed."""
        from Qt.QtWidgets import QSizePolicy
        current = self._tabs.currentWidget()
        for i in range(self._tabs.count()):
            page = self._tabs.widget(i)
            policy = QSizePolicy.Preferred if page is current else QSizePolicy.Ignored
            page.setSizePolicy(policy, policy)
        if current is not self._pred_tab:
            self._join_check.setChecked(False)
        if current is not self._sort_tab:
            self._sort_check.setChecked(False)
        self._tabs.updateGeometry()

    def _on_models_changed(self, trigger_name, changes):
        self._refresh_models()
        self._edit_timer.start()  # a list of the results table may have been closed

    def _on_step_changed(self):
        """Twist angle only ever reaches the CLI when Step is '5. Twist (MT)' or
        'Full pipeline, MT' -- the cilia pipeline and other steps never run a
        twist stage. Disable the field otherwise so it can't look like it's
        being applied when it silently isn't."""
        step = self._step_combo.itemData(self._step_combo.currentIndex())
        uses_twist = step in ("twist", "pipeline_mt")
        self._twist_angle.setEnabled(uses_twist)

        self._refresh_picks()
        if step == "sort":
            self._tabs.setCurrentWidget(self._sort_tab)
        elif step == "compare":
            self._tabs.setCurrentWidget(self._inter_tab)

        if uses_twist:
            self._twist_angle.setToolTip(
                "Degrees added to rlnAngleRot per particle along each tube, in the\n"
                "direction the particles point. That direction is predicted from the\n"
                "original picks. With a 13-PF template it can be wrong for 14-PF\n"
                "microtubules."
            )
        else:
            self._twist_angle.setToolTip(
                "Only applied when Step is '5. Twist (MT)' or 'Full pipeline, "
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
        self._refresh_second()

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
        self._picks_row.setVisible(used)

    # ------------------------------------------------------------------
    # Second list (Compare)
    # ------------------------------------------------------------------

    def _action(self):
        return self._action_group.checkedButton().property("action")

    def _describe_action(self, *_):
        radius = f"{self._inter_radius.value():g} Å"
        self._action_text.setText({
            "intersect": f"Keeps particles of the list above that have a particle of the "
                         f"second list within {radius}.",
            "union": f"Keeps all particles of the list above, and adds those of the second "
                     f"list that have none of them within {radius}.",
            "difference": f"Keeps particles of the list above that have no particle of the "
                          f"second list within {radius}.",
        }[self._action()])

    def _refresh_second(self, *_):
        """Rebuild the Second list menu, keeping the current choice if it is still there."""
        previous = self._second_combo.currentData()
        model = self._get_selected_model()
        self._second_combo.blockSignals(True)
        self._second_combo.clear()
        self._second_combo.addItem("Select the second list…", userData=None)
        for m in self.session.models:
            if m is not model and getattr(m, 'name', '').endswith('.star'):
                id_str = self._model_id_string(m)
                self._second_combo.addItem(f"{id_str} — {m.name}", userData=id_str)
        for path in self._browsed_second:
            self._second_combo.addItem(os.path.basename(path), userData=path)
        if previous is not None:
            self._second_combo.setCurrentIndex(max(0, self._second_combo.findData(previous)))
        self._second_combo.blockSignals(False)

    def _browse_second(self):
        from Qt.QtWidgets import QFileDialog
        path, _ = QFileDialog.getOpenFileName(
            None, "Select the second list", "", "STAR files (*.star)")
        if not path:
            return
        if path not in self._browsed_second:
            self._browsed_second.append(path)
        self._refresh_second()
        self._second_combo.setCurrentIndex(self._second_combo.findData(path))

    def _browse_second_folder(self):
        from Qt.QtWidgets import QFileDialog
        folder = QFileDialog.getExistingDirectory(
            None, "Folder with the second lists", self._second_set_edit.text().strip())
        if folder:
            self._second_set_edit.setText(folder)

    def _browse_second_file(self):
        from Qt.QtWidgets import QFileDialog
        path, _ = QFileDialog.getOpenFileName(
            None, "Combined second list", self._second_set_edit.text().strip(),
            "STAR files (*.star)")
        if path:
            self._second_set_edit.setText(path)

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

        if not (self._join_check.isChecked() or self._sort_check.isChecked()):
            pass  # nothing to list until the user turns tube picking on
        elif model is None:
            self.session.logger.info("MTFit: tube picking — no particle list selected.")
        elif not (hasattr(model, 'get_particle') and hasattr(model, 'particle_ids')):
            self.session.logger.warning(
                f"MTFit: tube picking — selected model ({type(model).__name__}) "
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
                    f"MTFit: tube picking — could not read rlnHelicalTubeID for any of "
                    f"{n_errors} particles ({last_error!r}). Available attributes: "
                    f"{model.get_particle(model.particle_ids[0]).attributes() if model.size else 'n/a'}")
            elif n_errors:
                self.session.logger.info(
                    f"MTFit: tube picking — {n_errors} particle(s) missing rlnHelicalTubeID, skipped.")

            for tube_id in sorted(tube_to_pids.keys()):
                label = f"Tube {tube_id} ({len(tube_to_pids[tube_id])} pts)"
                self._join_tube_a.addItem(label, userData=tube_id)
                self._join_tube_b.addItem(label, userData=tube_id)

        self._join_tube_a.blockSignals(False)
        self._join_tube_b.blockSignals(False)
        self._update_join_state()
        self._refresh_sort_groups()

    def _on_join_mode_toggled(self, on):
        """Turn tube picking on or off with the Manual Tube Join checkbox."""
        self._join_content.setVisible(on)
        if on:
            self._sort_check.setChecked(False)  # both use the selection in the 3D view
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
        self._highlight_tubes(
            combo.currentData() for combo in (self._join_tube_a, self._join_tube_b))

    def _highlight_tubes(self, tubes):
        """Select exactly these tubes' particles in the 3D view."""
        model = self._join_model
        if model is None or not self._join_tube_to_pids:
            return
        wanted_pids = set()
        for tube_id in tubes:
            wanted_pids.update(self._join_tube_to_pids.get(tube_id, []))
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
        if self._sort_check.isChecked():
            self._on_sort_selection_changed()
            return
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

        self._edit_in_place(
            model, "join",
            ["--tube_a", str(int(tube_a)), "--tube_b", str(int(tube_b)),
             "--poly_order", str(self._poly.value()),
             "--sample_step", str(self._sample_step.value())],
            f"joined tubes {int(tube_a)} and {int(tube_b)}")

    def _edit_in_place(self, model, command, options, done, files=None):
        """
        Run an mt_fit.py subcommand on an open list and show the result in its place.

        The change can be undone, and reaches the user's file only when they save it.

        Args:
            done: What was done, for the messages.
            files: Files that the command writes and that are saved along with the list,
                as {name ending: path}.

        Returns:
            The new particle list, or None if it failed.
        """
        # The result keeps the list's name, so input and output need their own folders
        name = os.path.basename(model.name)
        if not name.lower().endswith('.star'):
            name += '.star'
        work_dir = tempfile.mkdtemp(dir=self._work_dir)
        before_star = os.path.join(work_dir, "before", name)
        after_star = os.path.join(work_dir, "after", name)
        os.makedirs(os.path.dirname(before_star))
        os.makedirs(os.path.dirname(after_star))

        try:
            run(self.session, f'save "{before_star}" partlist {self._model_id_string(model)}')

            cmd = [_chimerax_python(), os.path.join(_BUNDLE_DIR, "mt_fit.py"), command, before_star,
                   "--angpix", str(self._voxel_size.value()), *options, "-o", after_star]
            env = os.environ.copy()
            env["PYTHONPATH"] = _BUNDLE_DIR + os.pathsep + env.get("PYTHONPATH", "")
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if proc.returncode != 0:
                lines = [l for l in proc.stderr.strip().splitlines() if l.strip()]
                reason = lines[-1] if lines else "Unknown error"
                self._show_status(f"{command} failed — see Log")
                self.session.logger.error(f"MTFit: {command} failed: {reason}")
                return None

            row = self._row_of(model)
            if row is None:
                # A list the user opened: give it a row, so that it can be saved
                row = self._add_row(dict(
                    status="good", path=name, output_path=None, save_path=None, note="",
                    in_particles=len(model.particle_ids), **_extract_stats(before_star)))
                self._track_model(row, model)

            undo = self._undo.get(model, [])
            result = self._results[row]
            previous = {key: result.get(key) for key in ("status", "label", "note", "files")}
            groups = self._sort_state()
            new = self._replace_model(model, after_star)
            self._undo[new] = undo + [dict(star=before_star, after=_placements(new),
                                           result=previous, groups=groups)]
            # Files of an earlier sort don't describe the list any more
            result.update(files=files or {}, status="good", label=None, note="")
            self._update_row(row)
            self._update_join_state(
                f"{done[0].upper()}{done[1:]}. Select two more tubes, "
                "or press Save in the results table.")
            self.session.logger.info(f"MTFit: {done} in {name} (not saved yet)")
            return new
        except Exception as e:
            self.session.logger.error(f"MTFit: {command} failed: {e}")
            return None

    def _undo_join(self, *_):
        """Bring the current particle list back to how it was before its last join or sort."""
        model = self._join_model
        undo = self._undo.get(model) if model is not None else None
        if not undo:
            return
        last = undo[-1]
        if not _same_placements(_placements(model), last["after"]) and not self._confirm(
                "You edited this particle list after the last join or sort. "
                "Undoing that also undoes those edits. Continue?"):
            return
        try:
            restored = self._replace_model(model, last["star"])
            self._undo[restored] = undo[:-1]
            row = self._row_of(restored)
            if row is not None:
                self._results[row].update(last["result"])
                self._update_row(row)
            self._restore_sort_state(last["groups"])
            self._update_join_state("The last change was undone.")
            self._update_sort_state("The last change was undone.")
        except Exception as e:
            self.session.logger.error(f"MTFit: could not undo: {e}")

    # ------------------------------------------------------------------
    # Manual Sort
    # ------------------------------------------------------------------

    def _on_sort_mode_toggled(self, on):
        """Turn tube picking on or off with the Manual Sort checkbox."""
        self._sort_content.setVisible(on)
        if on:
            self._join_check.setChecked(False)  # both use the selection in the 3D view
            self._refresh_join_tubes()
            # Use particles that are already selected as the first pick
            self._on_sort_selection_changed()
        else:
            # Don't leave whole tubes selected, where a later delete would remove them
            if self._sort_picked:
                self._pick_sort_tubes(())
            self._refresh_join_tubes()

    def _refresh_sort_groups(self):
        """Match the groups to the tubes of the current list, starting over for another list."""
        if not self._sort_check.isChecked():
            return
        model, tubes = self._join_model, set(self._join_tube_to_pids)
        if model is not self._sort_model:
            self._sort_model = model
            self._sort_tubes = tubes
            self._sort_picked = set()
            self._sort_groups, self._sort_stray = self._groups_of_sorted_list()
            self._sort_rest = dict(first=None, reverse=False)
            if self._sort_groups:
                # Keep the last cilium as "the rest", as when grouping by hand
                last = self._sort_groups.pop()
                self._sort_rest = dict(first=last["first"], reverse=last["reverse"])
        else:
            self._sort_tubes = tubes
            self._sort_picked &= tubes
            self._sort_stray &= tubes
            for group in self._sort_groups:
                group["tubes"] &= tubes
            self._tidy_sort_groups()
        self._update_sort_state()

    def _groups_of_sorted_list(self):
        """The cilia and stray tubes of a list that Sort numbered, else none."""
        cilia, stray = {}, set()
        for tube_id, pids in self._join_tube_to_pids.items():
            try:
                number = int(round(float(self._join_model.get_particle(pids[0])["rlnCiliaGroup"])))
            except Exception:
                return [], set()
            if number == 0:
                stray.add(tube_id)
            else:
                cilia.setdefault(number, set()).add(tube_id)
        # Another step may have renumbered the tubes since they were sorted
        numbered = all((t - 1) // 10 + 1 == n for n, tubes in cilia.items() for t in tubes)
        return [dict(tubes=tubes, first=min(tubes) if numbered else None, reverse=False)
                for _number, tubes in sorted(cilia.items())], stray

    def _rest_tubes(self):
        """Tubes that are in no group and not left out: the last cilium."""
        return self._sort_tubes - self._sort_stray - set().union(
            *(g["tubes"] for g in self._sort_groups))

    def _cilia(self):
        """All cilia in order, the remaining tubes last. Changing a dict changes the group."""
        rest = self._rest_tubes()
        return self._sort_groups + ([self._sort_rest] if rest else [])

    def _tubes_of(self, cilium):
        return self._rest_tubes() if cilium is self._sort_rest else cilium["tubes"]

    def _tidy_sort_groups(self):
        """Drop empty groups, and tube 1 of a group that no longer has it."""
        self._sort_groups = [g for g in self._sort_groups if g["tubes"]]
        for cilium in (*self._sort_groups, self._sort_rest):
            if cilium["first"] not in self._tubes_of(cilium):
                cilium["first"] = None

    def _sort_state(self):
        return dict(groups=[dict(g, tubes=set(g["tubes"])) for g in self._sort_groups],
                    rest=dict(self._sort_rest), stray=set(self._sort_stray))

    def _restore_sort_state(self, state):
        self._sort_groups = [dict(g, tubes=set(g["tubes"])) for g in state["groups"]]
        self._sort_rest = dict(state["rest"])
        self._sort_stray = set(state["stray"])
        if self._sort_check.isChecked():
            self._refresh_sort_groups()

    def _pick_sort_tubes(self, tubes):
        """Make these the selected tubes, in the panel and in the 3D view."""
        self._sort_picked = set(tubes) & self._sort_tubes
        self._highlight_tubes(self._sort_picked)
        self._update_sort_state()

    def _take_from_groups(self, tubes):
        """Remove tubes from whatever group they are in. Returns a tube 1 among them, if any."""
        first = next((c["first"] for c in self._cilia() if c["first"] in tubes), None)
        for group in self._sort_groups:
            group["tubes"] -= tubes
        self._sort_stray -= tubes
        return first

    def _group_picked(self, *_):
        picked = set(self._sort_picked)
        if not picked:
            self._update_sort_state("Select the tubes of the cilium first.")
            return
        first = self._take_from_groups(picked)
        self._sort_groups.append(dict(tubes=picked, first=first, reverse=False))
        self._tidy_sort_groups()
        self._pick_sort_tubes(())

    def _leave_out_picked(self, *_):
        picked = set(self._sort_picked)
        if not picked:
            self._update_sort_state("Select the tubes to leave out first.")
            return
        self._take_from_groups(picked)
        self._sort_stray |= picked
        self._tidy_sort_groups()
        self._pick_sort_tubes(())

    def _set_picked_first(self, *_):
        if len(self._sort_picked) != 1:
            self._update_sort_state("Select exactly one tube to make it tube 1.")
            return
        tube_id = next(iter(self._sort_picked))
        cilium = next((c for c in self._cilia() if tube_id in self._tubes_of(c)), None)
        if cilium is None:
            self._update_sort_state(f"Tube {tube_id} is left out. Group it into a cilium first.")
            return
        cilium["first"] = tube_id
        self._pick_sort_tubes(())

    def _on_sort_row_clicked(self, row, _col):
        cilia = self._cilia()
        self._pick_sort_tubes(self._tubes_of(cilia[row]) if row < len(cilia) else self._sort_stray)

    def _on_sort_selection_changed(self):
        """
        Add the tube of a particle that the user selects to the selected tubes, or take it
        away if it was selected already.

        Like in Manual Tube Join, this also runs after our own highlighting, and must then
        change nothing.
        """
        model = self._join_model
        if model is None or not self._join_tube_to_pids:
            return
        try:
            if model.deleted:
                return
            if self._join_particles_changed():
                self._refresh_join_tubes()
            mask = model.selected_particles
            if mask is None:
                return
            counts = {}
            for pid, selected in zip(model.particle_ids, mask):
                if selected and pid in self._join_pid_to_tube:
                    tube_id = self._join_pid_to_tube[pid]
                    counts[tube_id] = counts.get(tube_id, 0) + 1
        except Exception:
            return

        selected = set(counts)
        partial = {t for t, n in counts.items() if n < len(self._join_tube_to_pids[t])}
        picked = self._sort_picked
        if selected - picked:
            picked = picked | selected
        elif selected == picked and not partial:
            return  # our own highlighting
        elif selected == picked or len(selected) == 1:
            picked = picked - partial  # clicked a selected tube again
        elif not selected:
            other = self._other_selected_particle_list()
            if other is not None:
                self._update_sort_state(
                    f"The selected particles are in {other.name}. "
                    "Choose that particle list at the top to sort its tubes.")
                return
        # A click that missed all tubes ends up here too: the tubes picked so far stay
        self._pick_sort_tubes(picked)

    def _update_sort_state(self, message=None):
        """Show the groups and what can be done with the selected tubes."""
        from Qt.QtWidgets import QTableWidgetItem, QCheckBox, QHBoxLayout, QWidget
        from Qt.QtCore import Qt
        listed = lambda tubes: ", ".join(str(t) for t in sorted(tubes))
        picked = self._sort_picked
        undo = self._undo.get(self._join_model) if self._join_model is not None else None
        self._sort_undo_btn.setEnabled(bool(undo))
        self._sort_btn.setEnabled(bool(self._sort_tubes))
        if message is None:
            if not self._sort_tubes:
                message = ("The particle list chosen at the top has no tubes. "
                           "Choose a processed one.")
            elif not picked:
                message = "Select a particle on each tube of a cilium in the 3D view."
            else:
                message = (f"Selected: tube{'s' if len(picked) > 1 else ''} {listed(picked)} "
                           f"({len(picked)}). Click a selected tube again to remove it.")
        self._sort_hint.setText(message)

        cilia = self._cilia()
        rows = []
        for number, cilium in enumerate(cilia, 1):
            rest = " (rest)" if cilium is self._sort_rest and self._sort_groups else ""
            rows.append((f"{number}{rest}", _ranges(self._tubes_of(cilium)),
                         str(cilium["first"]) if cilium["first"] is not None else "Auto"))
        if self._sort_stray:
            rows.append(("Left out", _ranges(self._sort_stray), ""))
        for row in range(self._sort_table.rowCount()):
            old = self._sort_table.cellWidget(row, 3)
            if old is not None:
                old.hide()  # Qt deletes it only later, and would show it in a corner until then
                self._sort_table.removeCellWidget(row, 3)
        self._sort_table.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                self._sort_table.setItem(row, col, item)
            if row < len(cilia):
                cell = QWidget()
                box = QCheckBox(cell)
                box.setChecked(cilia[row]["reverse"])
                box.setToolTip("Number this cilium counterclockwise instead of clockwise")
                box.toggled.connect(lambda on, c=cilia[row]: c.update(reverse=on))
                cell_layout = QHBoxLayout(cell)
                cell_layout.setContentsMargins(0, 0, 0, 0)
                cell_layout.addWidget(box, 0, Qt.AlignCenter)
                self._sort_table.setCellWidget(row, 3, cell)
        # Only as high as its rows, up to four
        height = (self._sort_table.horizontalHeader().sizeHint().height()
                  + 2 * self._sort_table.frameWidth() + 2) + sum(
            self._sort_table.rowHeight(row) for row in range(min(len(rows), 4)))
        self._sort_table.setFixedHeight(height)

    def _sort_manually(self, *_):
        """Sort the current list by the groups in the table."""
        model = self._join_model
        if model is None:
            self.session.logger.error("MTFit: no particle list selected.")
            return
        if self._join_particles_changed():
            self._refresh_join_tubes()
            self._update_sort_state("The particle list has changed. Check the groups and sort again.")
            return
        cilia = self._cilia()
        if not cilia:
            self._update_sort_state("All tubes are left out. Group at least one cilium.")
            return
        for number, cilium in enumerate(cilia, 1):
            n = len(self._tubes_of(cilium))
            if n < 3:
                self._update_sort_state(
                    f"Cilium {number} has only {n} tube{'s' if n > 1 else ''}. A cilium needs "
                    "at least 3: leave out the tubes that belong to none.")
                return

        grouping = {f"cilium_{i}": dict(tubes=sorted(self._tubes_of(c)), tube_1=c["first"],
                                        reversed=c["reverse"]) for i, c in enumerate(cilia, 1)}
        grouping["stray"] = sorted(self._sort_stray)
        folder = tempfile.mkdtemp(dir=self._work_dir)
        request = os.path.join(folder, "request.json")
        with open(request, "w") as f:
            json.dump(grouping, f)
        files = {_GROUPING: os.path.join(folder, "grouping.json"),
                 _CROSS_SECTION: os.path.join(folder, "cross_section.png")}
        options = _sort_options(dict(
            grouping=files[_GROUPING], cross_section=files[_CROSS_SECTION], manual=request,
            keep_stray=self._keep_stray.isChecked()))
        reverse = [c["reverse"] for c in cilia]
        new = self._edit_in_place(model, "sort", options, "sorted the tubes", files)
        if new is None:
            self._update_sort_state("Could not sort. The reason is in ChimeraX's Log.")
            return
        # Keep the directions chosen, so that sorting again changes nothing else
        for cilium, reversed_ in zip(self._cilia(), reverse):
            cilium["reverse"] = reversed_
        row = self._row_of(new)
        self._results[row].update(_sort_result(files[_GROUPING]))
        self._update_row(row)
        self._update_sort_state(
            f"Sorted: {self._results[row]['note']}. Press Save in the results table to keep it.")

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
            n_cilia          = self._n_cilia.currentData(),
            keep_stray       = self._keep_stray.isChecked(),
            action           = self._action(),
            radius           = self._inter_radius.value(),
            second_set       = self._second_set_edit.text().strip(),
        )

    def _apply_params(self, p):
        step = p.get("step", "pipeline")
        step = {"intersect": "compare"}.get(step, step)  # its earlier name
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
        self._n_cilia.setCurrentIndex(max(0, self._n_cilia.findData(p.get("n_cilia", 0))))
        self._keep_stray.setChecked(bool(p.get("keep_stray", True)))
        for button in self._action_group.buttons():
            button.setChecked(button.property("action") == p.get("action", "intersect"))
        self._inter_radius.setValue(p.get("radius", 40.0))
        self._second_set_edit.setText(p.get("second_set", ""))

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

        second = self._second_combo.currentData()
        if self._step_combo.currentData() == "compare" and second is None:
            self._tabs.setCurrentWidget(self._inter_tab)
            self._show_status("choose the second list")
            self.session.logger.error(
                "MTFit: Compare needs two lists. Choose the second one under "
                "'Second list', or use Browse… to find the file.")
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
        picks_star = second_star = None
        try:
            run(self.session, f'save "{tmp_star}" partlist {model_id}')
            if picks is not None and picks.startswith('#'):
                # Own folder, as both lists can have the same name
                picks_star = os.path.join(tempfile.mkdtemp(prefix="mtfit_"), "original_picks.star")
                run(self.session, f'save "{picks_star}" partlist {picks}')
            params["template"] = picks_star or picks
            if step == "compare":
                if second.startswith('#'):
                    second_star = os.path.join(tempfile.mkdtemp(prefix="mtfit_"),
                                               self._get_model_by_id(second).name)
                    run(self.session, f'save "{second_star}" partlist {second}')
                    params["second"] = second_star
                else:
                    params["second"] = second
                params["pair"] = True  # the user chose these two lists to go together

            suffix   = _suffix(params)
            base     = os.path.splitext(tmp_name)[0]
            out_dir  = self._output_folder_edit.text().strip() or tmp_dir
            os.makedirs(out_dir, exist_ok=True)
            output_path = os.path.join(out_dir, f"{base}{suffix}.star")
            files = {}
            if step == "sort":
                grouping = _sort_file(output_path, _GROUPING)
                if _is_manual_grouping(grouping):  # never replace one made by hand
                    grouping = _sort_file(output_path, "_grouping_auto.json")
                files = {_GROUPING: grouping,
                         _CROSS_SECTION: _sort_file(output_path, _CROSS_SECTION)}
                params.update(grouping=files[_GROUPING], cross_section=files[_CROSS_SECTION])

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
                              in_particles=in_count, note="", files=files, **stats)
                if step == "sort":
                    result.update(_sort_result(files[_GROUPING]))
                    self._show_status(result["note"])
                if step == "compare":
                    result.update(_intersect_result(stderr))
                    self._show_status(result["note"])
        except Exception as e:
            self._show_status("error — see Log")
            self.session.logger.error(f"MTFit: unexpected error in '{step}': {e}")
            result = dict(status="failed", path=tmp_star, output_path=None,
                          in_particles="?", note=str(e),
                          particles=0, tubes=0, parts_per_tube="", mean_psi="", mean_tilt="")
        finally:
            for path in (tmp_star, picks_star, second_star):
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
        second_files = {}
        if params["step"] == "compare":
            second_set = params["second_set"]
            if not second_set or not os.path.exists(second_set):
                self._tabs.setCurrentWidget(self._inter_tab)
                self.session.logger.error(
                    "MTFit: set 'Second set' in the Compare tab to a folder or a combined file.")
                return
            from .utils.setops import tomogram_key
            if os.path.isdir(second_set):
                by_tomogram = {}
                for name in sorted(os.listdir(second_set)):
                    path = os.path.join(second_set, name)
                    if name.endswith(".star") and os.path.isfile(path):
                        by_tomogram.setdefault(tomogram_key(name), path)
                second_files = {f: by_tomogram.get(tomogram_key(f)) for f in star_files}
            else:
                second_files = {f: second_set for f in star_files}
            # Second lists kept in the batch folder are not input
            used = {os.path.abspath(p) for p in second_files.values() if p}
            star_files = [f for f in star_files if os.path.abspath(f) not in used]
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
            for col in range(3, _ACTIONS_COL):
                self._table.setItem(i, col, QTableWidgetItem(""))
            self._results.append({"status": "pending", "path": path})

        self._run_batch_btn.setText(f"Running 0 / {len(star_files)}…")
        self._poll_timer.start(200)

        out_dir  = self._output_folder_edit.text().strip() or folder
        os.makedirs(out_dir, exist_ok=True)
        threading.Thread(
            target=self._batch_worker,
            args=(star_files, params, out_dir, picks_files, second_files),
            daemon=True,
        ).start()

    def _batch_worker(self, files, params, out_dir, picks_files, second_files=None):
        for i, filepath in enumerate(files):
            step   = params["step"]
            suffix = _suffix(params)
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

            files = {}
            if step == "sort":
                # A sort done by hand is used again instead of sorting automatically
                places = [_sort_file(filepath, _GROUPING), _sort_file(filepath, _GROUPING, out_dir)]
                manual = next((p for p in places if _is_manual_grouping(p)), None)
                files = {_GROUPING: _sort_file(output_path, _GROUPING),
                         _CROSS_SECTION: _sort_file(output_path, _CROSS_SECTION)}
                params = dict(params, manual=manual, grouping=files[_GROUPING],
                              cross_section=files[_CROSS_SECTION])
                if os.path.exists(files[_CROSS_SECTION]):
                    os.remove(files[_CROSS_SECTION])  # never leave an old picture beside a new result

            picks = picks_files.get(filepath)
            if step == "predict" and picks is None:
                returncode = 1
                stderr = f"Original picks not found: {_original_stem(filepath)}.star"
            elif step == "compare" and not (second_files or {}).get(filepath):
                # Written unchanged and marked, so a missing second list is noticed
                try:
                    shutil.copyfile(filepath, output_path)
                    returncode, stderr = 0, "[intersect] No matching tomogram in the second set: unchanged"
                except OSError as e:
                    returncode, stderr = 1, str(e)
            elif step == "compare":
                returncode, stderr = _run_one(
                    filepath, dict(params, second=second_files[filepath]), output_path)
            else:
                returncode, stderr = _run_one(
                    filepath, dict(params, template=picks), output_path, plot_path)

            if returncode != 0:
                lines = [l for l in stderr.strip().splitlines() if l.strip()]
                note  = lines[-1] if lines else "Unknown error"
                if files and params["manual"]:
                    note += f" (using {os.path.basename(params['manual'])})"
                result = dict(index=i, status="failed", path=filepath, output_path=None,
                              in_particles=in_count, note=note,
                              particles=0, tubes=0, parts_per_tube="", mean_psi="", mean_tilt="")
            else:
                stats = _extract_stats(output_path)
                out_p = stats["particles"]
                low   = (isinstance(in_count, int) and in_count > 0
                         and out_p / in_count < 0.3)
                prob  = (stats["tubes"] == 0 or low)
                if step == "compare":
                    prob, note = False, ""  # fewer particles is what it is for
                elif stats["tubes"] == 0:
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
                              in_particles=in_count, note=note, files=files, **stats)
                if step == "sort":
                    result.update(_sort_result(files[_GROUPING]))
                if step == "compare":
                    result.update(_intersect_result(stderr))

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

        label = result.get("label") or label

        # cols 1-5: text data
        display_name = (os.path.basename(result["output_path"])
                        if result.get("output_path") else os.path.basename(result["path"]))
        if result.get("unsaved"):
            label = "● Unsaved"
            color = QColor(255, 235, 170)
        vals = [
            display_name,
            label,
            str(result.get("particles", "")),
            str(result.get("tubes", "")),
            str(result.get("mean_psi", "")),
        ]
        for offset, val in enumerate(vals):
            col = offset + 1
            item = self._table.item(i, col)
            if item is None:
                item = QTableWidgetItem()
                self._table.setItem(i, col, item)
            item.setText(val)
            if color:
                item.setBackground(color)
        self._table.item(i, 1).setToolTip(display_name)  # the column can be narrow
        self._table.item(i, 2).setToolTip(result.get("note") or "")

        # col 6: action buttons
        if has_list and self._table.cellWidget(i, _ACTIONS_COL) is None:
            cell = QWidget()
            cell_layout = QHBoxLayout(cell)
            cell_layout.setContentsMargins(2, 2, 2, 2)
            cell_layout.setSpacing(3)
            for text, width, tip, action in (
                ("Open", 48, "Open this particle list and choose it at the top of the panel",
                 self._open_row),
                ("Save", 44, "Save your edits to this row's file, replacing it without asking.\n"
                             "Asks where to save only if there is no file yet.", self._save_row),
            ):
                button = QPushButton(text)
                button.setFixedWidth(width)
                button.setToolTip(tip)
                button.clicked.connect(lambda _c, row=i, act=action: act(row))
                cell_layout.addWidget(button)
            close = QPushButton("✕")
            close.setFixedWidth(24)
            close.setToolTip("Close this row's list in ChimeraX (does not delete the file)")
            close.clicked.connect(lambda _c, row=i: self._remove_row(row))
            cell_layout.addWidget(close)
            self._table.setCellWidget(i, _ACTIONS_COL, cell)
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
            for kind, source in (result.get("files") or {}).items():
                target = _sort_file(path, kind)
                if os.path.exists(source) and os.path.abspath(source) != os.path.abspath(target):
                    shutil.copyfile(source, target)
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
        out_dir = self._output_folder_edit.text().strip() or os.path.expanduser("~")

        if not checked_rows:
            # Files from several batches, gathered in one folder
            folder = QFileDialog.getExistingDirectory(
                None, "Combine every STAR file in this folder", out_dir)
            if not folder:
                return
            checked_paths = sorted(
                os.path.join(folder, name) for name in os.listdir(folder)
                if name.lower().endswith(".star") and os.path.isfile(os.path.join(folder, name)))
            # Only lists written by MTFit: they have tubes and the tomogram's name.
            # This leaves out original picks kept in the same folder
            from .utils.io import read_star
            written, skipped = [], []
            for path in checked_paths:
                try:
                    columns = read_star(path).columns
                except Exception:
                    columns = ()
                if "rlnHelicalTubeID" in columns and "rlnTomoName" in columns:
                    written.append(path)
                else:
                    skipped.append(os.path.basename(path))
            if skipped:
                self.session.logger.info(
                    f"MTFit: left out {len(skipped)} file(s) not written by MTFit "
                    f"(no tube IDs or tomogram name): {', '.join(skipped)}")
            checked_paths = written
            if not checked_paths:
                self.session.logger.warning(f"MTFit: no STAR files written by MTFit in {folder}.")
                return
            out_dir = folder
        elif not checked_paths:
            self.session.logger.warning("MTFit: the checked rows have no output file to combine.")
            return

        default = os.path.join(out_dir, "combined.star")
        out_path, _ = QFileDialog.getSaveFileName(
            None, "Save combined STAR file as", default, "STAR files (*.star)"
        )
        if not out_path:
            return

        # Never combine an earlier result into itself
        checked_paths = [p for p in checked_paths
                         if os.path.abspath(p) != os.path.abspath(out_path)]
        if not checked_paths:
            self.session.logger.warning("MTFit: nothing to combine besides the output file.")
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