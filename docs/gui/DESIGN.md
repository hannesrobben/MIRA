# MIRA GUI — design (MI-90)

Status: approved 2026-12-05 (maintainer; decisions M-G1–M-G7 in §11, they win over the text where they differ)

Todo: MI-90. Follow-ups: MI-91 (skeleton), MI-92 (Registration Inspector), MI-93 (Deviation Viewer), MI-94 (surface
panel), MI-95 (EXE); nanofactorysystem T199 embeds the views. Builds on the OffAxisHolo GUI design
(`OffAxisHolo/docs/gui/DESIGN.md`, L0) for architecture, threading, `nfqt` blocks, sessions and export; this
document repeats only what is specific to MIRA. Inputs: GUI-E1–E3, E8–E11, review files
`Code/Output_Software/22_MIRA_GUI.md`, `50_…`, `70_…`, `80_…` §2.3. The maintainer's sketch is lost (2026-12-05).

## 1. Purpose and scope

`mira.gui` (extra `[gui]`, entry point `mira-gui`) is an **inspection and analysis tool** for results that the MIRA
core computes: registration of tiles, stitched layers, deviation from the target, later surface metrology and
statistics. It consists of embeddable views plus a small standalone program (GUI-E3).

Not in scope: hologram reconstruction (OffAxisHolo), device control, print planning (nanofactorysystem). The GUI
contains no registration, statistics or filter code: every number comes from `mira` functions (computation and
plotting stay separate, repository rule).

## 2. Users and use cases

| # | Use case | View | Stage |
|---|---|---|---|
| U1 | open an `experiment.h5` (read-only) or snapshot files and pick a structure / layer | browser | 1 |
| U2 | check the registration of a layer: tile outlines, shifts, confidence, flagged tiles; inspect one pair (overlay, peak, isotropy) | Registration Inspector (MI-92) | 1 |
| U3 | set control-point pairs where the automatic registration fails (repeated patterns) and see residuals; store them as an explicit override | Registration Inspector (MI-92, MI-23) | 1 |
| U4 | compare a layer with its target: deviation map, ±k·σ classes, coverage, histogram, per-segment table, line profile across target / measured / deviation | Deviation Viewer (MI-93) | 1 |
| U5 | export figures and data with metadata | all | 1 |
| U6 | surface metrology of a measured area: mask / circular ROI, hole filling, form fit, ISO 16610 filters, PSD with movable limits, parameters | Surface panel (MI-94, needs MI-85) | 2 |
| U7 | DOE statistics workbench (calibration, regression, Bland–Altman, ICC) | Statistics (later, after MI-04) | 3 |
| U8 | system GUI shows the deviation and registration of the running experiment (results come from the DHM service) | embedded views (T199) | 1 |

## 3. Where it runs and where it computes

| Started as | Computes | Input |
|---|---|---|
| standalone on the Work-PC or office PC | locally | `experiment.h5` read-only (`mira.experiment`, NFS `ExperimentFile`, MI-96), snapshot files |
| embedded in the system GUI on the Work-PC | **nowhere locally** (GUI-E2): shows `LayerProduct` / `DeviationReport` stored by the DHM service; recomputations (e.g. registration with control points) are sent as requests | products from `experiment.h5` and DHMConnect |

The data source and the computation are separate objects, as in L0 §5.3–5.4: `DataSource` (file / experiment /
remote) and `ComputeBackend` (`LocalCompute` calls `mira`; `RemoteCompute` sends requests through DHMConnect once a
MIRA call exists there — open point M-G6).

## 4. Main window (stage 1)

```
┌ MIRA · experiment.h5 › S12/E3 › rect1 › layer 41 · target: rect1_v2 · domain: height ────────────────────┐
├ File  View  Analysis  Help ──────────────────────────────────────────────────────────────────────────────┤
│┌Dock: Browser────────┐┌ Tabs: [Registration] [Deviation] ([Surface]) ─────────────────────┐┌Dock: Props┐│
││▾ S12                ││                                                                    ││ settings  ││
││  ▾ E3               ││              (central view of the active tab, see 4.1 / 4.2)       ││ form from ││
││    ▾ rect1          ││                                                                    ││ metadata  ││
││      layer 40       ││                                                                    ││ [Run]     ││
││      layer 41 ●     ││                                                                    ││ [Export…] ││
│└─────────────────────┘└────────────────────────────────────────────────────────────────────┘└───────────┘│
├ Status: registered 24 tiles · 2 flagged · RMSE 38 nm · versions mira 0.9 / offaxisholo 0.6 ───────────────┤
└ Dock: Log ───────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 4.1 Registration Inspector (MI-92)

```
┌ Tiles (table) ──────────────┬──── Layer mosaic (µm, pyqtgraph) ─────────────┬ Pair inspector ─────────┐
│ id  stage(y,x)  shift  conf │ tile outlines, colour = confidence             │ reference | moving      │
│ t03 …           0.12  0.91  │ red = flagged (stage prior kept)               │ overlay magenta / green │
│ t04 …           —     0.22 ⚑│ arrows = shift_um (scaled)                     │ blend slider, difference│
│ ☐ flagged only              │ click tile → pair inspector                    │ correlation peak,       │
│                             │ reference region shaded                        │ isotropy, residuals     │
│                             │                                                │ control points A/B      │
│                             │                                                │ [Undo] [Clear] [Fit]    │
└─────────────────────────────┴────────────────────────────────────────────────┴─────────────────────────┘
```
Computation: `register.register_pair` → `TileRegistration`; control points: `fit_control_points` →
`ControlPointFit`, `registration_from_control_points`, `check_registration` (MI-23). A control-point result becomes an
explicit `registration` override with its residuals; it never replaces the automatic result silently. `ECCRefinement`
is hidden until MI-79 is fixed.

### 4.2 Deviation Viewer (MI-93)

```
┌ Target ───────────────┬ Measured ─────────────────┬ Deviation (measured − expected) ┬ Statistics ───────┐
│ height µm             │ phase rad / height µm     │ diverging map, symmetric limit  │ RMSE, MAE, mean,  │
│                       │                           │ (99.5 % quantile, slider);      │ σ, n_valid,       │
│ linked zoom / pan in all three views              │ ±k·σ classes; invalid = grey    │ coverage, warnings│
├───────────────────────┴───────────────────────────┴─────────────────────────────────┤ per-segment table │
│ line profile across all three (band width) · histogram · radial PSD of the deviation │ [Export…]         │
└──────────────────────────────────────────────────────────────────────────────────────┴───────────────────┘
```
Computation: `deviation.compare` → `DeviationReport` (domain, stats, per-segment statistics MI-52, circular statistics
for wrapped phase MI-54); PSD and Zernike from `mira.analysis` (MI-74, MI-75). No refractive index is assumed: the
height domain is offered only when the optics are given (G7, MI-82).

### 4.3 Surface panel (MI-94, stage 2)

Mask and circular ROI, Laplace hole filling, form fit order, ISO 16610-61 Gaussian filter cut-offs (form /
waviness / roughness), ISO 25178-2 parameters (Sa, Sq, Sz, …), PSD with movable limits that cannot cross. Needs
`mira.surface` (MI-85). Template ConfocalStudio, but **without** its hard band-pass (replaced by the ISO Gaussian
filter) and with a circular ROI instead of the largest rectangle.

## 5. Architecture

```
mira.gui.app            main window, menus (thin)
mira.gui.panels.*       registration.py, deviation.py, surface.py, browser.py — views and controllers only
mira.gui.models         state without Qt: selected experiment / structure / layer, current products, overrides
mira.gui.sources        DataSource adapters (experiment.h5, snapshots, remote); no Qt
mira.gui.compute        LocalCompute (calls mira in a worker) | RemoteCompute
nfqt                    ImageView, ParamForm, Job, LatestOnly, LogDock, Session, export_bundle, BoundedLines
```

- `import mira` never imports Qt, matplotlib, OpenCV or pandas; `mira.gui` is imported only by the entry point or
  the embedding program (import-hygiene test, MI-91).
- Threading as L0 §5.2: one `Job` per long operation (rebuild a layer, register all tiles) with the core's progress /
  cancel callbacks where they exist; `LatestOnly` for interactive steps (control-point fit, limit slider).
- Settings forms: `evaluate_layer` takes free mappings today; the form needs typed settings dataclasses with
  `field(metadata=…)` (same keys as OffAxisHolo K26 / nanofactorysystem T186). Proposal: a new todo for
  `EvaluationSettings` before MI-92 (open point M-G4).
- Export: `nfqt.export_bundle` plus the existing `save_snapshot`; matplotlib plotters in `mira.visualization` render
  the exported figures (Agg), the interactive views use pyqtgraph.
- Every export states `method` and `limitations` (colleague practice C1) and the versions.

## 6. Embedding (T199)

The system GUI creates `RegistrationView` and `DeviationView` with a remote / experiment source; the browser and menus
stay in the standalone program. Views have no global state.

## 7. Templates from the colleague (GUI-E10)

| Template | Target | Computation from | Change |
|---|---|---|---|
| Albameasure `phase_comparison_panel` (A/B overlay, point pairs, undo / clear, difference, export) | Registration Inspector | `register_pair`, `fit_control_points` | automatic registration first, pairs as check / override; RMS and outliers visible |
| `phase_comparison.phase_difference` (circular) | Deviation Viewer | `deviation.compare`, `circular_stats` | ±k·σ classes, coverage, histogram |
| ConfocalStudio `gui` / `core` / `spectrum_window` | Surface panel | `mira.surface` (MI-85) | ISO Gaussian filter instead of the hard band-pass; circular ROI |
| ConfocalStudio profile with band width (≥ 50 % valid cross samples) | line profile in the Deviation Viewer | `nfqt` `LineProfile` | — |
| Deggsign `audit_formulas.py` | formula audit document (MI-86), not a GUI part | — | — |

Adapted sections carry "Adapted from <project>/<module>.<function> (colleague, used with permission)".

## 8. Coordinates

Views show the product grid in µm with axis 0 = y, axis 1 = x as stored; no display flip or axis convention is
applied (GUI-E11 amendment of 2026-12-02). The `sample` frame and its mirror come only with MI-12 after the T183
check.

## 9. Tests and delivery

Models, sources and compute without Qt; panels with `pytest-qt` offscreen (skipped without PySide6); synthetic
layers from `mira.synthetic`. English UI with `tr()`; uv extra `[gui]`; EXE of the file viewer only (MI-95, GUI-E8).

## 10. Order

MI-91 → MI-93 (Deviation Viewer, most value for the thesis) → MI-92 (Registration Inspector) → MI-94 (after MI-85) →
MI-95. Depends on `nfqt` (OffAxisHolo L10).

## 11. Decisions for the maintainer

| ID | Question | Proposal | Decision |
|---|---|---|---|
| M-G1 | Scope of stage 1 | Deviation Viewer and Registration Inspector; surface in stage 2, statistics workbench only after MI-04 | as proposed |
| M-G2 | Order inside stage 1 | Deviation Viewer before Registration Inspector (MI-93 before MI-92) | as proposed |
| M-G3 | Control-point registration result | stored as an explicit override with residuals next to the automatic result (in the snapshot / `/analysis`), never replacing it silently | when the automatic registration fails, a **manual mode** lets the user try filters and methods with adjustable parameters and save a working setting as a profile; if no filter works, the user sets points that form a polygon around the structure (manual identification of the structure / mask); every manual result is marked `manual` and stored next to the automatic one (MI-99) |
| M-G4 | Typed settings for `evaluate_layer` | new todo `EvaluationSettings` dataclass with metadata before MI-92 / MI-93 | new todo (MI-98); the settings and their UI metadata keys are interchangeable across OffAxisHolo, nanofactorysystem and MIRA, and new settings can be added later without changing the GUI |
| M-G5 | Height domain | offered only when the optics (Δn) are given explicitly; otherwise phase only | Δn from the material registry snapshot of the experiment; replaceable in the GUI (source shown) when the wrong material was entered; the change is stored with the result |
| M-G6 | Embedded recomputation | stage 1 embedded views only display stored results; a remote MIRA call through DHMConnect becomes a later todo | as proposed |
| M-G7 | Main window | one window with tabs per view and a browser dock (§4), like the OffAxisHolo GUI | as proposed |
