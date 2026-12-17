# TODO

<!--
Format rules (for humans and Claude):
- ID: MI-<number>, never reused. Follow-ups reference their origin: "(follow-up of MI-20)" or
  "(found during MI-20)". Number blocks: 0x baseline, 1x products and geometry, 2x registration,
  3x fusion, 4x stitching, 5x comparison, 6x integration, 7x–8x analysis backlog, 9x GUI (GUI-E3).
- Phase: every open todo carries "[phase: <n>]" (see "Phase plan").
- Priority: high | medium | low
- Size: S (hours) | M (about a day) | L (several days)
- Depends on: IDs or "–". IDs of the other repositories are allowed: K…/L…/P… (OffAxisHolo),
  DL-… (DHMConnect), T…/F… (NanoFactorySystem_automated); G… are the global decisions in
  docs/system/SOFTWARE_PLAN_OVERVIEW.md, M… the decisions of this repository (table below).
- Done when: one line or sub-bullets; every criterion must be verifiable.
- "Decision:" marks a question to the maintainer (working rule 3).
- Sort "Open" by phase, then by blockers/dependencies, then priority.
- "Done" is a staging area: the status review routine moves entries to ARCHIVE.md.
-->

## Phase plan

Target state (Release V1.0, decision session 2026-11-17/18, master plan v0.4): MIRA runs on **both PCs**.
On the DHM-PC, as a plug-in in worker processes of the DHMConnect service, it registers, unwraps per tile,
levels, fuses and stitches the tiles of one structure and layer into a `LayerProduct`; on the Work-PC it
compares the `LayerProduct` with the target (`evaluate_layer` → `DeviationReport` for nanofactorysystem).
The existing publication analysis keeps its results and becomes tested (MI-04).

| Phase | Topic | Todos | Gate before the dependent todos start |
|---|---|---|---|
| 0 | Baseline: clean working state, packaging, tests, import hygiene | MI-01, MI-08 (done), MI-02, MI-04, MI-07 | MI-04 regression exists before non-trivial refactoring |
| 1 | Products and geometry | MI-10, MI-11, MI-12 | DHMConnect DL-A3 for the final message schema; MI-12 needs nanofactorysystem T183 |
| 2 | Registration | MI-22, MI-20, MI-21, MI-23 | – |
| 3 | Speckle fusion | MI-30, MI-31 | – (M3, M4 decided 2026-11-18) |
| 4 | Stitching | MI-40, MI-41, MI-42 | – (G10 SA6 decided 2026-11-18) |
| 5 | Target comparison | MI-50, MI-51, MI-52, MI-53, MI-54 | – (M5, M6 decided); thresholds wait for M7 |
| 6 | Integration | MI-60, MI-62, MI-61 | MI-61 only after profiling (after V1.0) |
| A | Analysis backlog of the DOE session (publication work) and surface metrology | MI-70 … MI-86 | MI-04 for MI-79 (M11), MI-82 and MI-86 |
| G | GUI (`mira.gui` views + small program `mira-gui`, GUI-E3) | MI-90 … MI-95 | MI-90 approved by the maintainer; OffAxisHolo L10 (`nfqt`) |

Suggested order: MI-07 → MI-04 → MI-10 → MI-22 → MI-50, MI-51, MI-52, MI-53 (needed first, for the
operating modes `monitor` and `shadow` of nanofactorysystem) → MI-11, MI-20, MI-21 → MI-30, MI-31 →
MI-40, MI-41, MI-42 → MI-60, MI-62 → MI-61 after V1.0. Phase A runs whenever the maintainer needs it for a
paper; MI-76 (ICC check, done) before any ICC number is published.
Phase G (added 2026-12-02 after the review of the colleague's GUI software, `Code/Output_Software/` files 22, 40, 60,
80): MI-90 → MI-91 → MI-92 (needs MI-23) and MI-93 (needs MI-54) first, MI-94 after MI-85.

### Working rules for Claude Code (in addition to CLAUDE.md)
1. Follow the suggested order; take the first open todo whose dependencies are done. Phase A todos only
   when the maintainer names one, or when nothing else is available.
2. Design questions end with a short document in `docs/` and the line `Status: approved <date>` written
   by the maintainer before dependent work starts.
3. If a todo leaves a decision open ("Decision:" or a reference to the table below), propose an answer
   and ask the maintainer before implementing the part that depends on it.
4. The results of the publication analysis must not change (rule 7 of CLAUDE.md).
5. At the end of each phase run `python -m pytest` and append a WORKLOG.md entry
   "[Phase <n>] Phase summary" with the finished todos, open follow-ups and what the maintainer has to
   check with real data.

## Open decisions (maintainer)

| ID | Decision | When / by what | Blocks |
|---|---|---|---|
| M7 | Acceptance tolerances for registration and comparison. | **Deferred 2026-11-18:** after a sufficient data base (noise floor, effect of the speckle reduction; study M4 with OffAxisHolo K13 and MI-31). Until then synthetic tests with tolerances in the test only; monitor thresholds stay empty. | final tolerances of MI-22, MI-52 |
| M10 | ICC type for the paper statement: ICC(2,1) or ICC(3,1). | **Deferred 2026-11-18** to MI-04, with the paper. | the ICC number in the paper |
| M11 | Was `align_with(..., refine="ecc")` or `refine=True` used for published results? | **Deferred 2026-11-18** to MI-04, with the paper. Recommendation unchanged: fix it; if ECC was used, re-run and compare first. | MI-79 |

## Decided

| ID | Date | Result |
|---|---|---|
| M1 | 2026-11-18 | `docs/ATTIC_REVIEW.md` approved; executed with the attic procedure X-B (local attic, `docs/ATTIC_INDEX.md`); `bland_altman.py` stays; `MIRA_composition.py` stays until MI-10. |
| M2 | 2026-11-18 | New immutable, backend-neutral (NumPy / CuPy) types `TileProduct` (one capture: complex64 field, grid, actual position, quality, provenance) and `LayerProduct` (mosaic: unwrapped phase + `intensity_rel` float32, optional field, validity mask, tile list with transforms and anchors); units in names, `(y, x)` in µm (X-G); `from_message` / `to_message`; complex field as a regular input; the bridge `StructureProcessor.from_product()` converts µm → m and `(y, x)` → `(x, y)` in exactly one place; `StructureProcessor` unchanged. |
| M3 | 2026-11-18 | Fusion in the complex field; registration with stage prior + sub-pixel phase correlation; piston / tilt with the same complex overlap fit as stitching (one implementation, MI-21); implicit amplitude weighting, optional quality weight per capture; count / validity per pixel (`min_count`). |
| M4 | 2026-11-18 | One plan generator in nanofactorysystem (T85), **one algorithm here**: fusion (MI-30) and stitching (MI-40) are two configurations of one pipeline. Rule: at least 9 positions per structure; jitter for large structures. V1.0 scope: fusion + weighting + planned pattern; later selection and adaptive pattern. Study with K13 / MI-31: σ² ≈ σ²_t / (N_frames · N_pos) + σ²_coh / N_pos. |
| M5 | 2026-11-18 | = OM4 of nanofactorysystem: flexible comparison domain (phase preferred, else height; can be fixed); the report states its `domain`. |
| M6 | 2026-11-18 | nanofactorysystem rasterises at `pixel_um = min(half hatch distance, product pitch)`; MIRA only shifts / transforms and downsamples (area-weighted), never upsamples; exact masks from the footprint polygons; later source `design_heightmap`. |
| M8 | 2026-11-18 | CPU first on the DHM-PC (32 threads, worker processes); GPU after profiling, after V1.0. |
| M9 (G9) | 2026-11-18 | `requires-python >= 3.12`, NumPy 2; tests on 3.12 and 3.14 (MI-07). |
| G4 / G7 | 2026-11-18 | The phase ↔ height formulas are owned by OffAxisHolo `fieldops` (K20); MIRA imports them optionally or mirrors them with a parity test. No silent defaults for indices; publication scripts set n = 1.52 explicitly (MI-82). |
| G5-new / N3 | 2026-11-18 | MIRA runs as a plug-in on the DHM-PC (registration, fusion, stitching, unwrapping per tile, detection, levelling; SA5) and on the Work-PC (`evaluate_layer`, G6; offline analysis). |
| G10 SA6 | 2026-11-18 | Stitching algorithm of the maintainer (MI-40). |
| MI-04 | 2026-11-18 | No DOE3 test suite exists → a **new baseline** from the publication scripts on stored data (MI-04). |
| GUI-E1–E11 | 2026-12-02 | GUI decisions after the review of the colleague's GUI software (`Code/Output_Software/40_Offene_Entscheidungen.md`): MIRA gets embeddable views plus a small standalone program, Registration Inspector and Deviation Viewer first (E3 → MI-90 … MI-95); shared Qt blocks in the own repository `nfqt` (E1); embedded in the nanofactorysystem system GUI, nothing is computed on the Work-PC except `evaluate_layer` (G6) — further computation for the views runs in the DHM service (E2); UI metadata via `field(metadata=…)` (E4); English UI with `tr()` (E9); uv by default, EXE only for a hardware-free viewer (E8); the colleague allowed reuse of his code as template for version 0, never a 1:1 copy (E10); E11: a system-wide coordinate convention is only documented and checked (nanofactorysystem T183, F44); display axes are not taken into account for now and nothing fundamental is changed (maintainer, 2026-12-02; MI-12 waits for a decision). |

## Open

### Phase 0 — Baseline

- [ ] MI-04: Test baseline from the publication scripts (new baseline) [phase: 0]
  - Priority: high
  - Size: L
  - Depends on: the maintainer's answer on the data (asked when the work starts)
  - Done when:
    - **first** the maintainer is asked which stored data to use, together with a proposal for the
      implementation and the snapshot data format; the old experiment directory does not follow today's
      storage layout, so a mapping is part of the proposal; the maintainer provides the paper or
      information about it;
    - the publication scripts run with the current `main` on those data; key numbers (Δn, slope / R²,
      Bland-Altman, ICC, sensitivity) and one or two snapshots are frozen as a regression test with
      stated tolerances; the numbers are compared once by hand with the paper;
    - M10 (ICC form) and M11 (ECC used?) are answered with the paper and recorded in "Decided";
    - `python -m pytest` runs and its result is recorded as baseline in `WORKLOG.md`.
  - Note: reviewing the data probably needs several follow-up questions to the maintainer.

### Phase 1 — Products and geometry

- [ ] MI-12: Coordinate frames and the `sample` mirror in products and comparisons (GUI-E11) [phase: 1]
  - Priority: medium
  - Size: M
  - Depends on: nanofactorysystem T183 (approved document) and an explicit decision of the maintainer
  - Axis rule (maintainer, 2026-12-02): display axes are not taken into account for now and nothing fundamental is
    changed; existing product geometry, `apply_affine_transform` and the publication results stay as they are. This
    todo starts only when the maintainer decides a convention after the checks of nanofactorysystem T183 / F44.
  - Done when: `TileProduct` / `LayerProduct` and `DeviationReport` state their frame (`stage`, `experiment` or
    `sample`) and the version of the frame definition; one function converts between `experiment` and `sample`
    frame (mirror flag from the drop direction) through `apply_affine_transform`; a comparison of a DHM product with
    an SEM / confocal measurement uses the `sample` frame; a test with an asymmetric synthetic pattern printed with
    the drop DOWN shows the mirror.

### Phase 2 — Registration

### Phase 3 — Speckle fusion

- [ ] MI-103: Align the speckle fusion with the OffAxisHolo kernel (found during OffAxisHolo P22) [phase: 3]
  - Priority: low
  - Size: M
  - Depends on: OffAxisHolo P22 (done 2026-12-06), P23 (real data, protocol D)
  - Background: the maintainer moved the speckle fusion of one structure on one pixel grid into OffAxisHolo
    (`offaxisholo.reconstruction.speckle_fusion`: two-stage sub-pixel registration, piston / tilt, complex mean),
    because it is needed there more. MIRA MI-30 (`MosaicConfig.fusion()`) stays for groups with stage positions.
    Two implementations of the same step must not drift apart.
  - Done when: a parity test runs both on the same synthetic set (9 positions, known shifts, camera-fixed speckle)
    and documents the differences (registration with stage prior vs. correlation only, border band, weights), or
    `mira.mosaic` imports the OffAxisHolo kernel for the shift / piston step (optional import; MIRA must work without
    `offaxisholo`); decision on which one in the todo before the code.

### Phase 4 — Stitching

### Phase 5 — Target comparison

### Phase 6 — Integration

- [ ] MI-61: GPU kernels [phase: 6]
  - Priority: low
  - Size: M
  - Depends on: a profile that shows the need (after V1.0, M8)
  - Done when: only the kernels the profile names are ported, with parity tests against the CPU path.

### Phase A — Analysis backlog of the DOE session (from `docs/notes/*.txt`)

- [ ] MI-70: Integration test of the DOE analysis chain with real data [phase: A]
  - Priority: medium
  - Size: M
  - Depends on: MI-04
  - Done when:
    - one test (or documented script run) goes through load → segment → `calculate_delta_n` →
      `fit_segment_regression` → `analyze_error_vs_topology` → `sweep_delta_n_sensitivity` →
      `save_snapshot` → `load_snapshot` with real in-situ / Sensofar data and checks that everything is
      restored;
    - R² of Δn fit and regression is plausible (> 0.9 expected; otherwise segmentation or
      `edge_offset_px` is reported);
    - an existing old `.npz` snapshot loads without exception (backward compatibility);
    - the usage rules are in the docstrings: `structure.set_info(doe_id=..., print_id=...)` on every
      structure before `build_ensemble_dataframe` / `compute_icc_from_dataframe`; statistics come back
      as plain dicts after loading.

- [ ] MI-79: Invert the warp of `ECCRefinement` (found during MI-05; M11 answered in MI-04) [phase: A]
  - Priority: high
  - Size: S
  - Depends on: M11
  - Done when: `ECCRefinement.estimate` returns the matrix that maps `moving` onto `fixed` for
    `cv2.warpAffine(moving, M)`, as `RegistrationRefiner` documents (today it returns the inverse, the
    `cv2.findTransformECC` convention, so a residual shift doubles instead of vanishing); the strict
    xfail `test_ecc_refinement_maps_moving_onto_fixed` in `tests/test_processor_smoke.py` passes without
    the marker; published numbers that used ECC are re-run and compared (M11). MI-20 reuses the refiners.

- [ ] MI-82: No silent default refractive index (G7, found during the decision session 2026-11-18) [phase: A]
  - Priority: medium
  - Size: S
  - Depends on: MI-04
  - Done when: the default `n_resin = 1.52` no longer applies silently in new code paths (missing index →
    error or warning naming the source); the publication scripts pass n = 1.52 explicitly; the MI-04
    regression shows unchanged numbers.
  - Status 2026-12-06: code part done (`0cc95a7`): `n_resin` defaults to None in `convert_phase_to_height`,
    `convert_height_to_phase`, `full_phase_retrieval` and `StructureProcessor`; a missing index gives 1.52 with a
    warning naming the source (`resolve_n_resin`); numbers unchanged (test). Open: the publication scripts (not in
    this repository, MI-04) pass n = 1.52 explicitly; MI-04 regression.

### Phase G — GUI (`mira.gui`, extra `[gui]`, entry point `mira-gui`; GUI-E3)

The colleague allowed reuse of his code: Albameasure `phase_comparison_panel`, ConfocalStudio `gui` /
`spectrum_window` and Deggsign's formula audit are templates for version 0 (mapping in
`Code/Output_Software/80_Optimum_und_V0_Plan.md` §2.3), adapted by the rules of `70_Programmierung_Design.md` §3 and
never copied 1:1. Computation and plotting stay separate (CLAUDE.md); `import mira` never imports Qt.

- [ ] MI-95: Optional EXE of `mira-gui` (GUI-E8) [phase: G]
  - Priority: low
  - Size: S
  - Depends on: MI-91
  - Done when: a PyInstaller build of the viewer (files only, no hardware) is documented with a test protocol and the
    SHA-256 of the build; the uv environment stays the standard.
  - Status 2026-12-06 (maintainer: install PyInstaller and build): built with PyInstaller 6.22.3 / Python 3.14.10 outside the repository (`Code/_exe_build/`); `docs/gui/EXE.md` holds the procedure (entry `tools/exe/mira_gui.py`, the relative import of `gui/__main__.py` fails when frozen), the archive SHA-256, the smoke test (main window opens) and the test protocol. Open: the protocol on a PC without Python (maintainer).

- [ ] MI-105: Minor findings of the mira-gui acceptance test of 2026-12-09 (found during MI-104) [phase: 4]
  - Priority: low
  - Size: S
  - Depends on: –
  - Done when: (a) the tick labels of the logarithmic PSD axis in the Surface panel no longer overlap (seen as "0.050.060.070.080.09" at 1600 px width); (b) the Deviation Viewer names the missing value in its validity label when the comparison fails (today only the status line shows it); (c) the Deviation Viewer offers an explicit `phase_sign` entry (like the n_structure override, recorded as an operator override in the report context) for files whose ParameterSet lacks it, if the maintainer agrees (G7: no defaults). Each with a test.
- [ ] MI-106: Plain axes and readable tables in mira-gui (found during the design review of 2026-12-09) [phase: 4]
  - Priority: low
  - Size: S
  - Depends on: nfqt Q7 merged
  - Done when: (a) the deviation histogram (`gui/panels/deviation.py`) and the PSD plot (`gui/panels/surface.py`) call
    `nfqt.plots.plain_axes`, so no "(x0.001)" scale factor appears; (b) the table columns of the browser and the
    deviation report fit their content (resize to contents, last column stretches) at 1600 px width. Each with a test.
- [ ] MI-107: Deviation Viewer: image views squeezed and cut off when the widget is narrow (found during the colleague's review of the system GUI, 2026-12-17; NFS T253) [phase: G]
  - Priority: medium
  - Size: S
  - Depends on: –
  - Observed: embedded in the system GUI (Results → Evaluation) at 1920 × 1080, target, measured and deviation get
    about 160 px each; the settings column (`ParamForm` of `EvaluationSettings`, n_structure override) takes most of
    the width although the layout asks for 4 : 1 (`gui/panels/deviation.py:115`), so plot titles and colour bars are
    cut at the right edge. The long title "Deviation (measured − expected)" adds to it. Reported as "Deviation not
    centred, parts of the graph missing".
  - Done when: the settings column sits in a scroll area or a splitter with a bounded width; the three views keep a
    minimum width and wrap to two rows when the space is too small; at 1200 px widget width every view shows its
    full title and colour bar (offscreen test on the view geometry); same check in `mira-gui`.

## In Progress
<!-- Claude Code moves a todo here when starting work. -->

## Blocked
<!-- Format: todo as above, plus the line "Blocked by: <reason or ID>". -->
## Done
- [x] MI-104: A layer opened from an experiment file gets its ParameterSet (found during the mira-gui acceptance test of 2026-12-09) — 2026-12-09 — the browser passes the ParameterSet named by the members' `config_hash` (`/metadata/dhm/parameter_sets`) as context; before, every comparison with a height target failed on the missing `phase_sign` — commits: `c0d1eba`.
- [x] MI-101: Grid segmentation of an empty mask — 2026-12-06 — `segment_by_grid` raises `SegmentationError` instead of returning `[]`; non-empty structures unchanged (full suite green) — commits: `bc98d33`.
- [x] MI-102: Number test for the curvature — 2026-12-06 — paraboloid h = a x² + b y² on an anisotropic grid gives the exact Laplacian 2a + 2b; audit row F16 updated — commits: `6e18d52`.
- [x] MI-86: Formula audit for the publication regression — 2026-12-06 — `docs/FORMULA_AUDIT.md` (18 formulas with equation, code and test) and `tests/test_formula_audit.py` (fails when a listed code location or test disappears; new number tests for F1–F9); gaps → MI-101, MI-102; end-to-end on the publication data stays MI-04 — commits: `b251447`.
- [x] MI-71: Merge the duplicate segmentation implementations — 2026-12-06 — `Structure.segment()` delegates to `processing.segmentation.segment_structure` (grid shape and method in `info` on both paths, equality test); the processor path (publication analysis) is untouched, so the MI-04 regression cannot change; only the detection debug plot used the old code — commits: `c30643d`, `0a1e7b9`.
- [x] MI-84: `clean_structure_mask` without the deprecated `min_size` — 2026-12-06 — `max_size = min_size - 1` (fallback to `min_size` on older scikit-image); identical objects removed (test against the former rule on random masks, FutureWarning as error); the MI-04 regression does not exist yet (publication data), the change is exact by construction — commits: `7d09b5f`.
- [x] MI-100: Plot style and detection debug plot (OffAxisHolo P6, maintainer 2026-12-06) — 2026-12-06 — `mira.visualization.style.PlotStyle` with the field names of OffAxisHolo; `plot_image` takes every setting per call or from a style; `plot_detection_debug` / `plot_processor_debug` show every detection step with threshold, masks, contour, corners, edges, segments and parameters — commits: `a65870a` `724c824` `a7a2da7`.
- [x] MI-94: Surface panel — 2026-12-05 — third tab: height map with region and invalid pixels, roughness, parameters per band, radial PSD with 1/λc and 1/λs limits that cannot cross (written back into the `SurfaceSettings` form), export; computation in `mira.surface.analyse` — commits: `6739e0e` `e105f4d`.
- [x] MI-85: Surface metrology `mira.surface` (ISO 16610-61, ISO 25178-2) — 2026-12-05 — Laplace hole filling with filled mask, form removal (plane, polynomial, sphere), ISO 16610-61 Gaussian S / L filters (normalised convolution at borders and holes, documented), Sa/Sq/Sp/Sv/Sz/Ssk/Sku and a Parseval-normalised areal PSD, all checked on analytic surfaces; MI-94 is unblocked — commits: `a387ce9`.
- [x] MI-99: Manual registration mode with saved profiles and polygon fallback (found during MI-90) — 2026-12-05 — manual mode in the Registration Inspector: settings tries kept as a separate `manual` result, named profiles (`RegistrationProfile`, never overwritten), polygon on A → manual structure mask; the computation stays in `mira.register` — commits: `4d81b87` `06b624b` `845c588` `f75c134` .
- [x] MI-92: Registration Inspector — 2026-12-05 — `panels/registration.py`: A / B overlay with blend and difference, automatic `register_pair` result, control-point pairs by click with residual vectors, RMS and outliers, manual fallback (MI-99), export with method / limitations — commits: `4d81b87` `06b624b` `845c588` `f75c134` .
- [x] MI-93: Deviation Viewer — 2026-12-05 — `panels/deviation.py`: deviation map with ±k·σ classes, coverage, histogram and per-segment table of a `DeviationReport`, linked with target and measurement, `EvaluationSettings` form, n_structure override (M-G5), export — commits: `4d81b87` `06b624b` `845c588` `f75c134` .
- [x] MI-91: Package skeleton `mira.gui` — 2026-12-05 — extra `[gui]`, entry point `mira-gui`, `MiraWindow` (nfqt `AppWindow`) with file open, browser and log dock; import-hygiene tests (no Qt in `import mira`, core never imports the GUI); offscreen smoke tests skipped without the extra — commits: `4d81b87` `06b624b` `845c588` `f75c134` .
- [x] MI-98: Typed `EvaluationSettings` with UI metadata, interchangeable across the three libraries (found during MI-90) — 2026-12-05 — `mira.ui_meta` (same keys / units as offaxisholo K26 and nanofactorysystem T186) and `mira.settings` (`EvaluationSettings` for `evaluate_layer`, `RegistrationSettings` for `register_pair`; exact round trip, unknown keys kept, no invented defaults); test of the identical key set when the other packages are installed — commits: `a6ad79e` `15a4088` .
- [x] MI-90: Design `mira.gui` — 2026-12-05 — `docs/gui/DESIGN.md` approved by the maintainer with decisions M-G1–M-G7 (manual registration mode with saved profiles and polygon fallback → MI-99; shared typed settings → MI-98; Δn from the material snapshot, replaceable); MI-91 can start after `nfqt` — commits: see branch `docs/gui-design-approval`.
- [x] MI-74: Zernike decomposition of error maps — 2026-12-04 — `mira.analysis.wavefront.zernike_analysis` wraps `offaxisholo.analysis.zernike_decompose` (structure or masked map on the unit disc, named coefficients, variance share, residual RMS, optional `structure.statistics`); `plot_zernike_modes` bar chart; synthetic tests find defocus / astigmatism within 0.02 — commits: `aaa4c75`, `e8895cf`.
- [x] MI-75: Radial PSD of error and height maps — 2026-12-04 — `mira.analysis.spectral.radial_psd_analysis` wraps `offaxisholo.analysis.radial_psd` (fallback `mira.noise.radial_psd`, same normalisation) and returns a `PSDResult` with the half-power frequency; `plot_radial_psd` (log-log, reference slopes); synthetic tests — commits: `89df846`, `e8895cf`.
- [x] MI-97: Re-vendor the DHMConnect contract examples — 2026-12-04 — `tests/contracts/` exported from DHMConnect `a36cb52` (`ParameterSet` 0.3 with `frame_consistency` and `group_postprocessing`, `StageImageCalibration` 1.1); the other examples are unchanged; the contract tests pass — commits: `896cdd8`.
<!-- Claude Code adds: - [x] MI-<n>: title — YYYY-MM-DD — 1–2 sentences on what changed — commits: `<sha>`, … -->
- [x] MI-80: Detection and corners of multi-level structures — 2026-12-03 — checked: Otsu cuts the lowest level of 2 × 2 quadrants (levels 1–4), the mask becomes an L with six corners and grid segmentation silently returned 2 instead of 4 segments; documented limit in `threshold_detection`, `segment_by_grid` now raises a `SegmentationError` with the remedy (manual threshold) instead of returning fewer segments — commits: `c2c94e9`, `ad676b8`.
- [x] MI-96: Import `ExperimentFile` from the installed nanofactorysystem package — 2026-12-03 — `mira.experiment` opens paths with `nanofactorysystem.storage.ExperimentFile` (no fallback to `experiment_analysis`), the error names the new import; tests hide / fake `nanofactorysystem.storage` — commits: `3a01879`, `9e9aff9`.
- [x] MI-54: Circular statistics for wrapped-phase comparisons — 2026-12-02 — `compare(..., wrapped_phase=True)` wraps differences to (−π, π], levels with the circular mean and adds `circular_mean_rad` / `circular_std_rad` to every statistics block; `circular_stats` matches `scipy.stats.circmean` / `circstd`; unwrapped inputs give unchanged reports — commits: `762bcf2`.
- [x] MI-23: Control-point registration with residual QC — 2026-12-02 — `register.fit_control_points` (Kabsch, optional uniform scale, no mirror; RMS, residual per point, outliers by 3 x robust sigma and ≥ 0.01 µm) with errors that name the next action (< 3 pairs, RMS above `max_rms_um`, collinear, NaN); `check_registration` / `registration_from_control_points` keep the automatic registration first; 12 synthetic tests — commits: `eb0867c`.
- [x] MI-62: Offline use on experiment files — 2026-11-26 — `mira.experiment`: tiles and layers from nanofactorysystem `experiment.h5` (schema 1.3), offline fusion / stitching of a stored group through the service plug-in path (`rebuild_layer`, stored `GroupSpec`), tiles from raw frames of the file or the DHMConnect archive (`tile_from_raw` with OffAxisHolo, end-to-end test), comparison (`evaluate_group`), results under `/analysis` through nanofactorysystem's `ExperimentFile.save_result` (`save_report`, `save_layer_product`) — commits: `b6d014d`.
- [x] MI-60: Plug-in for the DHM service (G5-new) — 2026-11-19 — `mira.plugins.dhmconnect`: `open_group(GroupSpec, params)` → `GroupSession.add_tile` (product or `ProductSet` message, idempotent) → `close()` / `close_message()` → `LayerProduct` 1.0 (validated with the DHMConnect schema); fusion vs stitching from the footprint; M7 thresholds required from the parameter set; per-tile timings — commits: `b4926bb`, `2e21736`, `a2ea648`.
- [x] MI-42: Size limits — 2026-11-19 — mosaic state in complex64 / float32 throughout; `mira.mosaic.mosaic_memory_bytes` documents state and peak memory from coefficients measured with `tracemalloc` (300 µm at 63x ≈ 250 MB state, 520 MB peak); tested for 3 × 3 and 4 × 4 rasters — commits: `f6a93fb`.
- [x] MI-43: A-posteriori reference mask from detection (G10 SA4) — 2026-11-19 — `mira.mosaic.detect_reference_region` (Otsu split on the unwrapped tile with alternating plane fit, contrast test against the robust substrate noise) used per tile when no `occupied_um` exists; detections that conflict with structure seen by earlier tiles fall back to `whole_field`; stitched result equals the a-priori one within 0.015 rad on MI-22 fields — commits: `331b946`.
- [x] MI-41: Detection and fit of the calibration marks (G10 SA2) — 2026-11-19 — `mira.calibration_marks`: cross centre (weighted centroid), square corners (sub-pixel lines, symmetry resolved with the prior) → Jacobian, 3 × 3 cross raster → `fit_stage_to_image`; tested on synthetic marks — commits: `750dbf7`.
- [x] MI-40: Stitching (G10 SA6) — 2026-11-19 — `MosaicConfig.stitching()`: border band, registration against the earlier tile (partial along straight edges), unwrapping per tile with k·2π and consistency flag, global LS piston adjustment with substrate anchors, incremental `MosaicBuilder` → `LayerProduct` — commits: `810784f`, `96a0447`.
- [x] MI-30: Fusion of a speckle set (M3, M4) — 2026-11-19 — `MosaicConfig.fusion()` of the shared `mira.mosaic` pipeline: registration (stage prior), piston / tilt (MI-21), complex weighted mean with count / `min_count`, noise before / after in the product; mean vs median compared on synthetic data — commits: `810784f`, `96a0447`.
- [x] MI-31: Noise metrics — 2026-11-19 — `mira.noise`: reference-region noise (plane / piston detrend, complex input), radial PSD, correlation length, LS fit of the M4 model σ² = σt²/(Nf·Np) + σcoh²/Np and `positions_needed` — commits: `0d93431`.
- [x] MI-20: Registration by position and image — 2026-11-19 — `mira.register.register_pair`: stage prior + phase correlation restricted to the pose tolerance (excludes the optics-fixed pattern peak), spectral low-pass, sub-pixel upsampled DFT, two passes; confidence with stage fallback and flag — commits: `1e1c3b4`.
- [x] MI-11: Stage-to-image geometry — 2026-11-19 — `mira.geometry.StageToImage` (affine J + offset per objective and device), nominal fallback with caller-stated tolerance, LS fit from mark observations (3 × 3 raster independent of the galvo scale), proposed `StageImageCalibration` 1.0 file; nanofactorysystem `Transform` convertible via `from_xy_matrix` — commits: `7550d4f`.
- [x] MI-53: Stable entry point and report format — 2026-11-18 — `mira.api.evaluate_layer(product, target, context, settings)` → `DeviationReport` 1.0 with `schema_version`, `domain`, `timings_s.evaluate`, optics and versions; checked against the shared example and the DHMConnect validator — commits: `f513ef0`.
- [x] MI-52: Comparison — 2026-11-18 — `mira.deviation.compare` → `DeviationReport` 1.0: substrate levelling, deviation map, RMSE / MAE / sigma, per-segment statistics, ±k·sigma classification, validity flags; thresholds stay empty until M7 — commits: `0cf5379`.
- [x] MI-51: Forward model — 2026-11-18 — `mira.forward`: K20 formulas mirrored with a parity test against OffAxisHolo, `Optics` with sources and no defaults, Δn calibration hook, automatic / fixed domain choice (M5 = OM4) — commits: `3faf360`.
- [x] MI-50: Target on the product grid — 2026-11-18 — `mira.targets`: `LayerTarget` 1.0 and `resample_target` (pose shift + exact area-weighted downsampling, integral conserved, never upsamples); axis-aligned until MI-11 — commits: `96e7bb2`, `f4d7140`.
- [x] MI-21: Phase offset and tilt between products — 2026-11-18 — `mira.overlap.fit_piston_tilt`: tilt from neighbour increments + one weighted LS pass, piston as angle of Σ U_new·conj(U_ref) at a stated centre, residual / coherence for flags; `overlap_slices` for mosaics; tolerances measured over 30 seeds on MI-22 fields — commits: `87e841a`.
- [x] MI-22: Synthetic test fields — 2026-11-18 — `mira.synthetic`: analytic scene sampled exactly at any sub-pixel position, known piston / tilt / stage error, white + camera-fixed coherent noise (M4 model); tolerances stated in the tests, final ones wait for M7 — commits: `aaa3085`.
- [x] MI-10: Product data model `TileProduct` / `LayerProduct` (M2) — 2026-11-18 — `mira.products` with immutable, backend-neutral `TileProduct` (↔ `ProductSet` 1.0, complex field as input, grid centred on the actual stage position) and `LayerProduct` (↔ `LayerProduct` 1.0, HDF5 `header_json` + one dataset per buffer), `StructureProcessor.from_product()` as the one unit / axis bridge; tested against the vendored DHMConnect examples (`fc85f5c`); `MIRA_composition.py` moved to the attic — commits: `5771568`, `79d7091`, `0e84ba8`.
- [x] MI-02: Packaging — 2026-11-18 — Static dependencies only, extras `viz` / `analysis` / `dev`, pandas declared, author and description set; the last criterion (fresh editable install + tests) was met with the MI-07 baseline on 3.12 and 3.14 — commits: `4280aec`, `91c2cd5`, `7e6ecd7`.
- [x] MI-07: Python and NumPy baseline — 2026-11-18 — `requires-python >= 3.12`, `numpy>=2.0`, classifiers 3.12 / 3.14, black `py312`; fresh `.[dev]` installs pass `python -m pytest` on CPython 3.12.3 and 3.14.10 (119 passed, 1 xfailed each) — commits: `7e6ecd7`.
- [x] MI-01: Clean up the legacy copies — 2026-11-18 — Longer `plot_dual_profile` docstring taken over, then the approved list (M1) moved to the local attic (X-B) — commits: `dc176cd`, `2a4e995`.
- [x] MI-08: Move the approved legacy files to the attic — 2026-11-18 — Conflict copy, 19 `*_old*` modules, `bland_altman_snippet.py`, the empty `tests/_test/test_dhm.py` and `todo_claude/` moved to the local, Git-ignored `attic/`; `docs/ATTIC_INDEX.md` lists original path and last commit; 119 tests pass — commits: `2a4e995`.
- [x] MI-83: Refresh the system plan copy — 2026-11-18 — `docs/system/SOFTWARE_PLAN_OVERVIEW.md` is the unchanged copy of master v0.4 (X-D) — commits: `b611c4e`.
- [x] DOE analysis extensions (before this list existed) — 2026-11-15 committed — Bland-Altman, Δn calibration, shared segment statistics, regression, `info` / `statistics` dicts with snapshot persistence, ensembles, error vs. topology, Δn sensitivity, ICC (details in `docs/notes/zusammenfassung_aenderungen_und_tests.txt`). — commits: `254b25e`
- [x] MI-03: Project files — 2026-11-15 — `CLAUDE.md`, `TODO.md`, `WORKLOG.md` and `docs/system/SOFTWARE_PLAN_OVERVIEW.md` created; the README update is split off as MI-06. Committed 2026-11-17 on branch `docs/project-files`. — commits: `b819b2c`, `bf079be`, `fe99316`
- [x] MI-05: Import hygiene — 2026-11-17 — OpenCV, matplotlib and pandas are imported where used; a subprocess test checks `sys.modules` after `import mira`, and smoke tests run the lazy paths (they found MI-79). — commits: `e3adbbd`
- [x] MI-77: Audit the masked-array unmasking pattern — 2026-11-17 — all places checked (list in commit `a7696ae`); `fit_linear_regression` leaves masked pairs out, `bland_altman.py` is replaced by MI-72, `compute_icc` rejects masked cells (MI-76); tests in `tests/test_masked_inputs.py`. — commits: `a7696ae`, `4d88116`, `91c2cd5`
- [x] MI-72: Split Bland-Altman into compute and plot — 2026-11-17 — `bland_altman_compute()` → `BlandAltmanResult` and `plot_bland_altman(result)`; results equal the former exported function (recorded values, rel 1e-12); the former call stays in `visualization/bland_altman.py` (BREAKING CHANGE of `mira.visualization.plot_bland_altman`); a missing comma in `visualization.__all__` was fixed on the way. — commits: `a37b2d3`, `4d88116`
- [x] MI-78: Pixel-size units of the topology analysis — 2026-11-17 — the pixel size is validated as metres (finite, positive, at most 1e-3 m), so a size in µm raises instead of scaling gradient and curvature silently. — commits: `23948fc`
- [x] MI-73: Processor method for the segment regression — 2026-11-17 — `StructureProcessor.fit_segment_regression(reference, ...)` fits and stores the result with `add_statistic()` (key `segment_regression`). — commits: `374c734`
- [x] MI-76: Check the ICC implementation against a reference — 2026-11-17 — all three forms agree with `pingouin.intraclass_corr` (rel < 3e-14, incl. the ICC(2,1) CI) and reproduce the Shrout & Fleiss example; p-value via `f.sf`; incomplete tables raise; references in the docstring. The form used in the paper is still M10. — commits: `91c2cd5`
- [x] MI-06: README for the real package — 2026-11-17 — the README describes `mira`, its layout, installation with extras, StructureProcessor, the compute-then-plot analyses and the role in the four-repository system. — commits: `f212d59`
- [x] MI-81: Translate the remaining German documentation in active code — 2026-11-17 — `ImageData.save_compressed` (docstring now NumPy style) and the comments in `StructureProcessor.phase_retrieval` are in English; legacy copies and `docs/notes/*.txt` stay German on purpose (found during the cross-repository review of 2026-11-17). — commits: `076c6af`
