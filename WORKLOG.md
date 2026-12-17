# Work Log

Append-only log of completed and partial tasks. Newest entry at the bottom.
Format and rules: see "Work log (mandatory)" in CLAUDE.md. Earlier work is summarised in
`src/mira/zusammenfassung_aenderungen_und_tests.txt` and in the git history.

### 2026-11-15 23:15 CET — [MI-03] Project files: CLAUDE.md, TODO.md, system plan
- **Status:** done (README update split off as MI-06)
- **Context:** Maintainer request: create a `CLAUDE.md` in the style of NanoFactorySystem_automated and
  sort the todos. Inputs: `todo_claude/04_MIRA_PLAN.md`, `00_SOFTWARE_PLAN_OVERVIEW.md`,
  `src/mira/offene_punkte_und_zernike_psd_wrapper.txt`, `src/mira/zusammenfassung_aenderungen_und_tests.txt`,
  the current code (commit `254b25e`).
- **Decisions taken with the maintainer:** the communication package is `dhmconnect` (G1); the system plan
  is copied into every repository, master copy in NanoFactorySystem_automated; all four repositories use
  the TODO.md format of nanofactorysystem.
- **Changes:**
  - `CLAUDE.md` (new): purpose, commands, architecture of `mira`, known pitfalls, system context,
    repository rules, maintainer instructions.
  - `TODO.md` (new): phases 0–6 from the plan (MI-01 reduced, because the working state is committed in
    `254b25e`; MI-04 blocked by a question; MI-06 new) and phase A with the open points of the DOE session
    (MI-70–MI-78); decisions M1–M10.
  - `docs/system/SOFTWARE_PLAN_OVERVIEW.md` (new): copy of the system plan v0.2.
  - `WORKLOG.md` (new): this file.
- **Tests:** none (documentation only).
- **Commits:** uncommitted — proposed messages (one per topic, on a branch `docs/project-files` from `main`):
  1. `docs(system): add the plan for the four cooperating repositories [MI-03]`
     Files: `docs/system/SOFTWARE_PLAN_OVERVIEW.md` (new)
  2. `docs: add CLAUDE.md with architecture, rules and commit conventions [MI-03]`
     Files: `CLAUDE.md` (new)
  3. `docs(todo): plan registration, fusion, stitching and comparison work [MI-03]`
     Files: `TODO.md` (new), `WORKLOG.md` (new)
- **Follow-ups:** MI-04 needs the location of the DOE3 test suite; MI-01 needs the approval of the attic
  list; the untracked folder `todo_claude/` can be removed once the maintainer has reviewed these files.

### 2026-11-17 13:02 CET — [MI-03] Commit the project files
- **Status:** done
- **Context:** Maintainer request of 2026-11-17: read the whole repository (incl. `todo_claude/` and all
  `.md` files), summarise the todos and work off every todo that needs no decision. The project files of
  MI-03 were still untracked; the todo bookkeeping of this session needs them in git.
- **Changes:** none beyond committing the files of the previous entry unchanged, with the proposed
  messages, on branch `docs/project-files` (from `main`). All further work is on
  `feat/baseline-and-analysis-backlog`, branched from `docs/project-files`.
- **Tests:** none (documentation only).
- **Commits:** `b819b2c` docs(system): add the plan for the four cooperating repositories [MI-03],
  `bf079be` docs: add CLAUDE.md with architecture, rules and commit conventions [MI-03],
  `fe99316` docs(todo): plan registration, fusion, stitching and comparison work [MI-03]
- **Follow-ups:** `todo_claude/` stays untracked; it only holds the v0.1 drafts (`04_MIRA_PLAN.md`,
  `00_SOFTWARE_PLAN_OVERVIEW.md`) and the CLAUDE.md of nanofactorysystem used as template. Everything in it
  is absorbed into `CLAUDE.md`, `TODO.md` and `docs/system/`; the maintainer can delete the folder.

### 2026-11-17 13:02 CET — [MI-01] Session notes to docs/notes, attic proposal
- **Status:** partial (the move of legacy files waits for M1; follow-up MI-08)
- **Changes:**
  - `src/mira/offene_punkte_und_zernike_psd_wrapper.txt` (renamed → `docs/notes/offene_punkte_und_zernike_psd_wrapper.txt`)
  - `src/mira/zusammenfassung_aenderungen_und_tests.txt` (renamed → `docs/notes/zusammenfassung_aenderungen_und_tests.txt`)
  - `docs/ATTIC_REVIEW.md` (new): diff of the Seafile conflict copy against `plotter_2d.py` (one docstring
    of `plot_dual_profile`, no code), the 19 legacy files with lines and last commit, the Bland-Altman
    modules, two further candidates (`MIRA_composition.py`, empty `tests/_test/test_dhm.py`).
  - `CLAUDE.md`: new path of the notes.
  - `TODO.md`: new path of the notes (in the bookkeeping commit).
- **Tests:** none (documentation and file moves; no module imports the notes).
- **Commits:** `ebfc2b0` docs: move the DOE session notes to docs/notes and list attic candidates [MI-01]
- **Follow-ups:** MI-08 (move the approved files, needs M1). Note for M1: the MI-01 text says
  "`bland_altman_snippet.py` if superseded by `bland_altman.py`"; it was the other way round, see the review.

### 2026-11-17 13:02 CET — [MI-05] Import hygiene
- **Status:** done
- **Changes:**
  - `src/mira/processor.py`: cv2, matplotlib and the debug plot imported in the methods that use them;
    `_CV2_INTER_LINEAR` as default of `apply_affine_transform`.
  - `src/mira/core/structure.py`, `src/mira/processing/alignment.py`: lazy cv2 import.
  - `src/mira/processing/registration.py`: lazy cv2 import; `ECCRefinement._MOTION` holds the names of
    the cv2 constants.
  - `src/mira/core/image.py`: lazy pandas import (CSV read / write only).
  - `tests/conftest.py` (new): Agg backend.
  - `tests/test_import_hygiene.py` (new): `sys.modules` after `import mira` (and analysis/processing
    modules) in a subprocess; constant and motion names checked against cv2.
  - `tests/test_processor_smoke.py` (new): detection, perimeter, `apply_affine_transform` with segments,
    both refiners on synthetic fields.
- **Tests:** `python -m pytest`: 9 passed, 1 xfailed (ECC, see MI-79).
- **Commits:** `e3adbbd` refactor(processor): import OpenCV, matplotlib and pandas on use [MI-05]
- **Follow-ups:** MI-79 (new): `ECCRefinement` returns the inverse warp; verified on a textured field
  shifted by (2, -3) px: after `cv2.warpAffine(moving, M)` the RMS error is 0.317 with ECC and 0.0 with
  phase correlation. Test is `xfail(strict=True)`; decision M11 (new) because the fix may change published
  numbers if `refine="ecc"`/`True` was used.

### 2026-11-17 13:02 CET — [MI-02] Packaging
- **Status:** partial (Python / NumPy baseline waits for M9; follow-up MI-07)
- **Changes:**
  - `pyproject.toml`: removed the dynamic dependency table (missing `requirements.txt`); core
    dependencies numpy, scipy, opencv-python>=4.10.0.84, scikit-image, scikit-learn; extras `viz`
    (matplotlib), `analysis` (pandas), `dev` (both + pytest, black, yapf, numpydoc, pingouin); author and
    description set; pillow dropped (no module imports it).
- **Tests:** two fresh virtual environments in the scratchpad (Python 3.12.3, NumPy 2.5.5, OpenCV
  5.0.0.93, pandas 3.1.1): `pip install -e ".[dev]"` + `python -m pytest` → 9 passed, 1 xfailed;
  `pip install -e .` → `import mira` loads neither matplotlib nor pandas, detect + segment work,
  `import mira.visualization` fails with "No module named 'matplotlib'" as expected.
- **Commits:** `4280aec` build(packaging): declare dependencies once and add viz/analysis extras [MI-02]
  (pingouin added to `dev` in `91c2cd5`)
- **Follow-ups:** MI-07 (new, needs M9). The local `.venv` was empty (no numpy); the dependencies were
  installed into it. The system Python 3.12 has an OpenCV build that fails under NumPy 2.

### 2026-11-17 13:02 CET — [MI-77] Audit of the masked-array unmasking pattern
- **Status:** done
- **Changes:**
  - `src/mira/analysis/comparison.py`: `fit_linear_regression` leaves pairs masked in x or y out (it used
    `np.asarray`, which drops the mask); plain arrays take the old path.
  - `tests/test_masked_inputs.py` (new): regression parity with scipy, masked outliers, too few points,
    topology with a masked corner (2400 of 2500 pixels).
  - Audit result (also in the commit message): `analysis/topology.py` and `bland_altman_snippet.py` were
    already correct; `visualization/bland_altman.py` unmasked (replaced in MI-72); `compute_icc` unmasked
    (fixed in MI-76); all other places use `isinstance(x, ImageData)`.
- **Tests:** `python -m pytest`: 14 passed, 1 xfailed; the two new regression tests fail on the old code.
- **Commits:** `a7696ae` fix(comparison): leave masked pairs out of fit_linear_regression [MI-77]
- **Follow-ups:** none.

### 2026-11-17 13:02 CET — [MI-72] Split Bland-Altman into compute and plot
- **Status:** done
- **Changes:**
  - `src/mira/visualization/__init__.py`: missing comma joined "BlandAltmanResult" and "plot_surface" in
    `__all__` (separate fix commit); now exports the split functions.
  - `tests/test_visualization_exports.py` (new): every name in `__all__` exists.
  - `src/mira/analysis/comparison.py`: `BlandAltmanResult` (first six fields as before, plus
    `ci_multiplier`, `relative`, `means`, `differences`) and `bland_altman_compute()`.
  - `src/mira/visualization/plotter_stats.py`: `plot_bland_altman(result, ...) -> Figure`; arrays as input
    raise a `VisualizationError` that names both functions.
  - `src/mira/visualization/bland_altman.py`: former combined call `plot_bland_altman(data_1, data_2,
    ...) -> (fig, result)` as a wrapper (still raises `VisualizationError`).
  - `src/mira/visualization/bland_altman_snippet.py`: re-export only.
  - `tests/test_bland_altman.py` (new): values recorded from the former exported snippet (plain, float32,
    relative, masked, masked + relative) reproduced to rel 1e-12; masks; ImageData-like wrapper; input
    validation; plot to `tmp_path`; former call; package exports.
- **Tests:** `python -m pytest`: 26 passed, 1 xfailed.
- **Commits:** `a37b2d3` fix(visualization): separate two names in __all__ that a missing comma joined
  [MI-72], `4d88116` refactor(analysis): split Bland-Altman into compute and plot functions [MI-72]
- **Follow-ups:** BREAKING CHANGE: `mira.visualization.plot_bland_altman` now takes a result; old scripts
  should import `mira.visualization.bland_altman.plot_bland_altman`. The two former modules disagreed:
  the older `bland_altman.py` unmasked masked arrays and computed float32 input in float32 (bias
  -0.2004574239 instead of -0.2004574128 on the test data). The split follows the exported snippet.

### 2026-11-17 13:02 CET — [MI-78] Pixel-size units of the topology analysis
- **Status:** done
- **Changes:**
  - `src/mira/analysis/topology.py`: `_validate_pixel_size_m` (two finite, positive values, each at most
    `MAX_PIXEL_SIZE_M = 1e-3`) in `analyze_error_vs_topology`, `compute_gradient_magnitude` and
    `compute_curvature`; docstrings name metres. Parameter name unchanged.
  - `tests/test_topology_units.py` (new): gradient per metre, seven invalid inputs for all three
    functions, valid metres accepted.
- **Tests:** `python -m pytest`: 52 passed, 1 xfailed (after MI-73 tests were added in the same run).
- **Commits:** `23948fc` fix(topology): reject pixel sizes that are not plausible metres [MI-78]
- **Follow-ups:** none. Correlations were never affected by the unit (scale invariant); bin centres were.

### 2026-11-17 13:02 CET — [MI-73] Processor method for the segment regression
- **Status:** done
- **Changes:**
  - `src/mira/processor.py`: `StructureProcessor.fit_segment_regression(reference, offset_pixels=10,
    include_background=True, relative=True, statistic_name="segment_regression")`; reference = x, self =
    y; stored with `add_statistic()`; no background adjustment (documented).
  - `tests/test_processor_regression.py` (new): slope 3 / intercept 0 on a synthetic pair, parity with the
    analysis function, validation of unsegmented processors.
- **Tests:** `python -m pytest`: 52 passed, 1 xfailed.
- **Commits:** `374c734` feat(processor): add fit_segment_regression that stores its result [MI-73]
- **Follow-ups:** MI-80 (new): with quadrant levels 1–4 on a background of 0 the default threshold
  detection returned six corner points and an almost empty first segment; the test uses levels 11–14.

### 2026-11-17 13:02 CET — [MI-76] Check the ICC implementation against a reference
- **Status:** done (the form for the paper stays decision M10)
- **Changes:**
  - `src/mira/analysis/reliability.py`: p-value via `f.sf` instead of `1 - f.cdf`; NaN / inf cells and
    masked entries raise a `ValidationError` ("complete table"); module docstring: check result, naming
    in pingouin, full references (Shrout & Fleiss 1979, McGraw & Wong 1996, Koo & Li 2016).
  - `tests/test_reliability_reference.py` (new): 20 random balanced tables × 3 forms against
    `pingouin.intraclass_corr` with rounding off (ICC, CI, F, df, p); Shrout & Fleiss example (.17 / .29 /
    .71); pingouin's wine data set; incomplete tables (NaN, inf, masked, incomplete DataFrame).
  - `pyproject.toml`: pingouin in `dev`.
- **Tests:** `python -m pytest`: 119 passed, 1 xfailed. Largest relative difference to pingouin 0.7.0:
  3e-14 (lower CI bound of ICC(3,1)); pingouin implements the same Satterthwaite formula for ICC(2,1).
- **Commits:** `91c2cd5` test(reliability): check compute_icc against pingouin and reject gaps [MI-76]
- **Follow-ups:** the p-value change is at most 1e-15 absolute (only visible for p near 1e-15).

### 2026-11-17 13:02 CET — [MI-06] README for the real package
- **Status:** done
- **Changes:**
  - `README.md`: rewritten for `mira` (purpose, system role, installation with extras, real layout,
    StructureProcessor example, compute-then-plot analyses, conventions, development).
  - `CLAUDE.md`: architecture notes updated for MI-02, MI-05, MI-72, MI-77 and the ECC bug (separate
    commit; status sections untouched).
- **Tests:** the StructureProcessor example ran on synthetic data (Δn = 0.012 recovered, R² = 1.0,
  snapshot round trip keeps `info` and `statistics`, `DeltaNResult(**dict)` works).
- **Commits:** `f212d59` docs(readme): describe the mira package instead of image_processing [MI-06],
  `fa0a066` docs: update CLAUDE.md for lazy imports, extras, tests and Bland-Altman
- **Follow-ups:** none.

### 2026-11-17 13:02 CET — Session summary (no phase completed)
- **Status:** partial — phase 0 is not complete (MI-01 / MI-08 need M1, MI-02 / MI-07 need M9, MI-04 is
  blocked); phase A done except MI-70, MI-71 (need MI-04), MI-74, MI-75 (need OffAxisHolo P15) and the
  new MI-79 (needs M11), MI-80.
- **Not started because they need a decision or a blocked todo:** MI-10 (M2, G2), MI-11 / MI-22 / MI-20 /
  MI-21 (MI-10), MI-30 (M3, M4), MI-31 (definition of the shared noise number with OffAxisHolo K13, and
  MI-75 for the spectrum), MI-40–MI-42, MI-50–MI-53 (M5, M6, M7, G4, G7), MI-60–MI-62.
- **Tests:** `python -m pytest` on the branch: 119 passed, 1 xfailed (strict, MI-79).
- **To check with real data:** (1) run the publication scripts against this branch — they must give the
  same numbers; scripts that import `plot_bland_altman` from `mira.visualization` need
  `mira.visualization.bland_altman.plot_bland_altman` instead; (2) calls of `analyze_error_vs_topology`
  with a pixel size in µm now raise (intended); (3) whether ECC refinement was used for any published
  result (M11).
- **Commits:** see the entries above; bookkeeping in the following `docs(todo)` commit.
- **Follow-ups:** PR from `feat/baseline-and-analysis-backlog` (contains `docs/project-files`) into `main`.

### 2026-11-17 15:56 CET — [MI-81] Translate the remaining German documentation in active code
- **Status:** done
- **Changes:**
  - `src/mira/core/image.py`: `ImageData.save_compressed` docstring translated and converted to NumPy
    style; inline comments translated.
  - `src/mira/processor.py`: comments in `phase_retrieval` translated.
  - `TODO.md`: MI-81 added directly to Done.
- **Tests:** `python -m pytest`: 119 passed, 1 xfailed (strict, MI-79), unchanged.
- **Commits:** `076c6af` docs(core): translate German docstring and comments to English [MI-81];
  bookkeeping in the following `docs(todo)` commit.
- **Follow-ups:** German that stays on purpose: `docs/notes/*.txt` (session notes, translated when turned
  into documentation), the legacy copies, the cited German title in `docs/system/SOFTWARE_PLAN_OVERVIEW.md`.
  The cross-repository overview of this session lives outside the repository in
  `../_system/` (ERRORS.md, DUPLICATE_CODE.md, DECISIONS.md, …).

### 2026-11-18 17:42 CET — [MI-01, MI-08, X-C] Attic move of the approved legacy files
- **Status:** done
- **Changes:**
  - `src/mira/visualization/plotter_2d.py`: longer `plot_dual_profile` docstring from the conflict copy (M1)
  - `.gitignore`: ignore `attic/` (X-B)
  - `docs/ATTIC_INDEX.md` (new): original path, last commit, date and reason of every moved file
  - `docs/ATTIC_REVIEW.md`: status approved and executed
  - `src/mira/core/image_old.py`, `src/mira/core/structure_old.py`, `src/mira/processing/alignment_old.py`, `alignment_old1.py`, `alignment_old2.py`, `alignment_old3.py`, `detection_old.py`, `phase_retrieval_old.py`, `phase_retrieval_old1.py`, `phase_retrieval_old2.py`, `src/mira/processor_old.py`, `processor_old2.py`, `processor_old3.py`, `processor_old4.py`, `processor_old5.py`, `processor_old^1.py`, `src/mira/visualization/plotter_2d_old.py`, `plotter_2d_old1.py`, `plotter_2d_old2.py`, `src/mira/visualization/plotter_2d (SFConflict … 2026-10-06-15-55-59).py`, `src/mira/visualization/bland_altman_snippet.py`, `tests/_test/test_dhm.py`, `todo_claude/00_SOFTWARE_PLAN_OVERVIEW.md`, `todo_claude/04_MIRA_PLAN.md`, `todo_claude/CLAUDE.md` (removed from Git with `git rm --cached`, moved to the local `attic/` at the same relative path)
- **Tests:** `python -m pytest` before and after: 119 passed, 1 xfailed.
- **Commits:** `dc176cd` docs(visualization): keep the longer plot_dual_profile docstring [MI-01], `2a4e995` chore(attic): move approved legacy files to the local attic [MI-08], merged with `b733af2`; before that `6eb6798` merged `docs/translate-german` (X-J).
- **Follow-ups:** none.

### 2026-11-18 17:42 CET — [X-D, MI-04, MI-10] Revision after the decision session 2026-11-18
- **Status:** done
- **Changes:**
  - `docs/system/SOFTWARE_PLAN_OVERVIEW.md`: unchanged copy of master v0.4
  - `TODO.md`: phase plan, "Open decisions" (M7, M10, M11 deferred), new table "Decided", rewritten MI-04, MI-07, MI-10, MI-11, MI-20, MI-21, MI-30, MI-31, MI-40, MI-41, MI-50–MI-53, MI-60, MI-61, MI-79; new MI-82; MI-01, MI-08, MI-83 done
  - `CLAUDE.md`: legacy copies in the local attic, role on both PCs after G5-new
  - `WORKLOG.md`: these entries
- **Tests:** none (documentation only); the full suite ran after the attic move (119 passed, 1 xfailed).
- **Commits:** `b611c4e` docs(system): copy master plan v0.4 unchanged [X-D], `8439a2d` docs(todo): derive the todos from the decisions of 2026-11-18, plus the `docs(todo)` commit of this entry.
- **Follow-ups:** MI-04 starts by asking the maintainer which data to use (with a proposal).

### 2026-11-18 21:55 CET — [MI-07] Python and NumPy baseline
- **Status:** done
- **Changes:**
  - `pyproject.toml`: `requires-python >= 3.12` (was 3.10), classifiers 3.12 / 3.14, `numpy>=2.0`, black `target-version = ["py312"]`
- **Tests:** fresh venvs on the Office PC, 2026-11-18, `pip install -e ".[dev]"` then `python -m pytest`: CPython 3.12.3 (`%LOCALAPPDATA%\Temp\mira312`, NumPy 2.5.5, pandas 3.1.1, matplotlib 3.11.2) 119 passed, 1 xfailed; CPython 3.14.10 (`%LOCALAPPDATA%\Temp\mira314`) 119 passed, 1 xfailed (the install builds one dependency from source and took several minutes).
- **Commits:** `7e6ecd7` build(packaging): require Python 3.12 and NumPy 2 (M9) [MI-07]
- **Follow-ups:** `dev` still installs both black and yapf (ERRORS MI-E12, not part of M9); the self-referencing `mira[viz,analysis]` extra resolved fine with pip 24.0 (compare DHMConnect DL-A9).

### 2026-11-18 22:30 CET — [MI-02] Close the packaging todo
- **Status:** done
- **Changes:**
  - `TODO.md`: MI-02 moved from "In Progress" to "Done"; its only remaining criterion (Python / NumPy baseline) was met by MI-07
  - `WORKLOG.md`: this entry
- **Tests:** `python -m pytest` (`.venv`, CPython 3.12.3): 119 passed, 1 xfailed.
- **Commits:** see the `docs(todo)` commit of this entry.
- **Follow-ups:** none.

### 2026-11-18 22:36 CET — [MI-10] Product data model TileProduct / LayerProduct
- **Status:** done
- **Changes:**
  - `src/mira/products.py` (new): `Grid`, `TileRecord`, `TileProduct` (ProductSet 1.0), `LayerProduct` (LayerProduct 1.0), `to_structure_processor` (the one (y, x) µm → (x, y) m conversion)
  - `src/mira/processor.py`: classmethod `StructureProcessor.from_product` (delegates to the bridge; nothing else changed)
  - `pyproject.toml`: extra `io` (h5py), part of `dev`
  - `tests/test_products.py` (new): 14 tests against the vendored examples
  - `tests/contracts/` (new): `ProductSet`, `LayerProduct`, `ReconstructionResult`, `CaptureContext` examples + `MANIFEST.json` (DHMConnect `fc85f5c`)
  - `src/mira/MIRA_composition.py` (moved to the local attic, X-B), `docs/ATTIC_INDEX.md`: index entry
  - `TODO.md`: MI-10 to Done; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest` (`.venv`, CPython 3.12.3, h5py 3.16.0 installed for the HDF5 test): 133 passed, 1 xfailed (was 119 + 1).
- **Commits:** `5771568` feat(products): add TileProduct / LayerProduct per contracts 1.0 [MI-10], `79d7091` test(products): check the product types against vendored contracts [MI-10], `0e84ba8` chore(attic): move MIRA_composition.py to the local attic [MI-10], plus the `docs(todo)` commit of this entry.
- **Follow-ups:** the place and layout of a `LayerProduct` in `experiment.h5` is proposed here (`header_json` attribute + one dataset per buffer) and noted for nanofactorysystem T83; the tile grid is axis-aligned and centred on the actual stage position until MI-11.

### 2026-11-18 22:38 CET — [MI-22] Synthetic test fields
- **Status:** done
- **Changes:**
  - `src/mira/synthetic.py` (new): `Feature`, `SyntheticScene`, `SpeckleNoise`, `SyntheticTile`, `make_tile`
  - `tests/test_synthetic.py` (new): 7 tests
  - `TODO.md`: MI-22 to Done; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest`: all pass (see the merge); new file 7 passed.
- **Commits:** `aaa3085` feat(synthetic): add synthetic DHM fields with known ground truth [MI-22], plus the `docs(todo)` commit.
- **Follow-ups:** none; final tolerances follow M7.

### 2026-11-18 22:40 CET — [MI-21] Phase offset and tilt between products
- **Status:** done
- **Changes:**
  - `src/mira/overlap.py` (new): `OverlapFit`, `fit_piston_tilt`, `remove_piston_tilt`, `overlap_slices`
  - `tests/test_overlap.py` (new): 10 tests
  - `TODO.md`: MI-21 to Done; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest tests/test_overlap.py`: 10 passed; full suite at the merge. Measured scatter (Office PC, 30 seeds, 128² px of 0.2 µm, 0.2 rad white noise): piston std 0.0021 rad, tilt std 0.00028 rad/µm (0.0019 without the LS refinement); with an independent 0.15 rad coherent pattern (corr 1 µm): 0.031 rad and 0.0034 rad/µm. Test tolerances ≈ 3 σ.
- **Commits:** `87e841a` feat(registration): fit piston and tilt from the complex overlap [MI-21], plus the `docs(todo)` commit.
- **Follow-ups:** the coherent pattern dominates the piston error between single tiles; the speckle study (MI-31, M4) quantifies it on real data.

### 2026-11-18 22:42 CET — [MI-50] Target on the product grid
- **Status:** done
- **Changes:**
  - `src/mira/targets.py` (new): `LayerTarget`, `TargetOnGrid`, `resample_target`
  - `tests/test_targets.py` (new): 6 tests
  - `tests/contracts/`: `LayerTarget`, `DeviationReport`, `ParameterSet`, `GroupSpec` examples added, `MANIFEST.json` updated (DHMConnect `fc85f5c`)
  - `TODO.md`: MI-50 to Done; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest tests/test_targets.py`: 6 passed; full suite at the merge.
- **Commits:** `96e7bb2` test(contracts): vendor LayerTarget, DeviationReport, ParameterSet, GroupSpec [MI-50], `f4d7140` feat(comparison): transfer a LayerTarget onto the product grid [MI-50], plus the `docs(todo)` commit.
- **Follow-ups:** rotation / scale of the stage-to-image model enter with MI-11.

### 2026-11-18 22:44 CET — [MI-51] Forward model
- **Status:** done
- **Changes:**
  - `src/mira/forward.py` (new): mirrored `phase_to_height_um` / `height_to_phase_rad`, `Optics`, `choose_domain`, `to_domain`
  - `tests/test_forward.py` (new): 8 tests
  - `TODO.md`: MI-51 to Done; `WORKLOG.md`: this entry
- **Tests:** MIRA `.venv`: 7 passed, 1 skipped (parity, no OffAxisHolo); OffAxisHolo `.venv` with MIRA on the path: 8 passed (parity bit-identical).
- **Commits:** `3faf360` feat(comparison): add the height <-> phase forward model and domain choice [MI-51], plus the `docs(todo)` commit.
- **Follow-ups:** none.

### 2026-11-18 22:46 CET — [MI-52] Comparison
- **Status:** done
- **Changes:**
  - `src/mira/deviation.py` (new): `DeviationReport`, `compare`
  - `tests/test_deviation.py` (new): 7 tests
  - `TODO.md`: MI-52 to Done; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest tests/test_deviation.py`: 7 passed; full suite at the merge.
- **Commits:** `0cf5379` feat(comparison): compare a LayerProduct with its target [MI-52], plus the `docs(todo)` commit.
- **Follow-ups:** final tolerances and monitor thresholds wait for M7.

### 2026-11-18 22:47 CET — [MI-53] Stable entry point and report format
- **Status:** done
- **Changes:**
  - `src/mira/api.py` (new): `evaluate_layer`, `SETTINGS_KEYS`
  - `tests/test_api.py` (new): 5 tests
  - `TODO.md`: MI-53 to Done; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest tests/test_api.py`: 4 passed, 1 skipped (no dhmconnect); with `DHMConnect/src` on `PYTHONPATH`: 5 passed (schema validation of the report).
- **Commits:** `f513ef0` feat(api): add the stable entry point evaluate_layer [MI-53], plus the `docs(todo)` commit.
- **Follow-ups:** nanofactorysystem T90 can now call the real evaluator.

### 2026-11-18 22:47 CET — [Phase 5] Phase summary
- **Status:** done (MI-50, MI-51, MI-52, MI-53)
- **Changes:** see the entries above.
- **Tests:** `python -m pytest` at the end of the phase: see the merge commit of MI-53 (all pass).
- **Commits:** see the entries above.
- **Follow-ups / to check with real data:** the comparison levels on the substrate of the target footprint — check on a real layer that the a-priori footprint and the measured structure line up (pose shift; MI-11 / MI-20); noise level sigma for the classification and the thresholds (M7); `phase_sign` against Sensofar / AFM once (G4).

### 2026-11-19 07:47 CET — [MI-11] Stage-to-image geometry
- **Status:** done (partial result as allowed by the todo: model and estimation on synthetic data; the real calibration needs captures, nanofactorysystem T104)
- **Changes:**
  - `src/mira/geometry.py` (new): `StageToImage` (p = s + d + J (q − c), per objective and device), nominal fallback (G10 SA2), `fit_stage_to_image` (LS, unknown common mark point or known points), proposed file format `StageImageCalibration` 1.0 with `load_calibration` / `save_calibration`, `from_xy_matrix` for nanofactorysystem `Transform`
  - `tests/test_geometry.py` (new): 11 tests
  - `TODO.md`: MI-11 to Done; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest`: 185 passed, 2 skipped, 1 xfailed (Python 3.12 `.venv`).
- **Commits:** `7550d4f` feat(geometry): add the stage-to-image model and its LS fit [MI-11], plus the `docs(todo)` commit.
- **Follow-ups:** the calibration file format should become a contract in `dhmconnect/schemas` (todo added in DHMConnect); nanofactorysystem T104 writes the file (note added there); the fallback tolerance is stated by the caller until `pose_tolerance_um` is measured (T104).

### 2026-11-19 07:53 CET — [MI-20] Registration by position and image
- **Status:** done
- **Changes:**
  - `src/mira/register.py` (new): `register_pair` (stage prior + phase correlation restricted to the pose tolerance, spectral low-pass, upsampled-DFT sub-pixel step, second pass against the window bias), `TileRegistration` (shift, confidence, method, flag, reason; `to_record()` for `TileRecord.registration`), `corrected_grid`
  - `tests/test_register.py` (new): 11 tests
  - `TODO.md`: MI-20 to Done; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest`: 196 passed, 2 skipped, 1 xfailed. Measured on MI-22 fields (Office PC, 20 seeds, 128² px of 0.2 µm, offset (3, 9) µm, stage error (0.4, −0.3) µm): white noise 0.3 rad, 1 frame: rms 0.050 µm; 10 frames: 0.017 µm; unbiased (|mean| < 0.01 µm). Full whitening without low-pass: 0.73 µm rms (rejected).
- **Commits:** `1e1c3b4` feat(registration): register products by stage prior and image [MI-20], plus the `docs(todo)` commit.
- **Follow-ups:** `min_confidence` has no default until M7; the refiners in `processing/registration.py` were reviewed but not reused because they cannot restrict the search window (the coherent pattern peak would win); ECC stays affected by MI-79.

### 2026-11-19 07:55 CET — [MI-31] Noise metrics
- **Status:** done
- **Changes:**
  - `src/mira/noise.py` (new): `reference_noise` / `NoiseStats`, `radial_psd`, `correlation_length_um`, `fit_noise_model` / `NoiseModel`, `positions_needed`
  - `tests/test_noise.py` (new): 6 tests
  - `TODO.md`: MI-31 to Done; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest`: 202 passed, 2 skipped, 1 xfailed.
- **Commits:** `0d93431` feat(analysis): add shared noise metrics and the M4 noise model [MI-31], plus the `docs(todo)` commit.
- **Follow-ups:** MI-75 replaces `radial_psd` by a wrapper around OffAxisHolo P15; OffAxisHolo K13 should report its N-study with `mira.noise.reference_noise` when MIRA is available (note in OffAxisHolo K13).

### 2026-11-19 08:24 CET — [MI-30] [MI-40] Fusion and stitching (one pipeline, M4)
- **Status:** done
- **Changes:**
  - `src/mira/register.py`: structure-tensor isotropy with partial registration along undetermined directions (straight edges), estimate with half whitening and 1 px low-pass, confidence from classic phase correlation; `min_isotropy` required (BREAKING for `register_pair`)
  - `tests/test_register.py`: `min_isotropy` in all calls, new edge-only test
  - `src/mira/mosaic.py` (new): `MosaicConfig.fusion()` / `.stitching()`, incremental `MosaicBuilder` (`add_tile` / `close`), `build_mosaic`, `mosaic_grid`, `rasterise_polygons`, `border_band_estimate_um`
  - `tests/test_mosaic.py` (new): 8 tests
  - `TODO.md`: MI-30 and MI-40 to Done, new MI-43; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest`: 211 passed, 2 skipped, 1 xfailed. Measured on MI-22 fields (Office PC): fusion 9 positions × 10 frames, 0.2 rad white + 0.2 rad coherent: tile noise 0.20 → 0.11 rad (M4 model for full coverage: 0.07 rad); complex mean vs phase median: lower noise, edge width 0.8 vs 1.4 µm. Stitching 3 × 3 raster, 9 rad plateau: no 2π errors, error std < 0.2 rad. Registration: edge normal < 0.01 µm rms (before: 0.13 µm); isotropy 0.002–0.004 (edges) vs 0.44–0.61 (2-D scenes); confidence 0.055 (featureless) vs ≥ 0.35.
- **Commits:** `810784f` feat(registration): handle edge-only overlaps and noisy fields [MI-30], `96a0447` feat(stitching): one incremental pipeline for fusion and stitching [MI-30] [MI-40], plus the `docs(todo)` commit.
- **Follow-ups:** MI-43 (a-posteriori reference mask); along an undetermined edge direction the stage error remains (measure `pose_tolerance_um`, T104); `min_confidence` / `min_isotropy` / `consistency_max_fraction` are start values for tests until M7 / K11-T; K11-T study should store spatial and temporal results per layer (note kept in MI-40 text, no temporal option yet); MI-60 maps the `GroupSpec` stitching block (`border_band_um`, `min_overlap_um`, `unwrap`) onto `MosaicConfig`.

### 2026-11-19 08:27 CET — [MI-41] Detection and fit of the calibration marks
- **Status:** done (synthetic marks; real captures follow with nanofactorysystem T104)
- **Changes:**
  - `src/mira/calibration_marks.py` (new): `segment_mark`, `detect_cross`, `detect_square` (sub-pixel corners, symmetry resolved with the prior), `fit_cross_raster` (uses `mira.geometry.fit_stage_to_image`), `MarkDetection`, `SquareFit`
  - `tests/test_calibration_marks.py` (new): 5 tests
  - `TODO.md`: MI-41 to Done; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest`: 216 passed, 2 skipped, 1 xfailed. Synthetic (20x, 1.2°, shear 0.01): cross centre < 0.05 px, square Jacobian < 1.5e-3 µm/px, raster J < 1e-3 µm/px, offset < 0.03 µm.
- **Commits:** `750dbf7` feat(geometry): detect and fit the printed calibration marks [MI-41], plus the `docs(todo)` commit.
- **Follow-ups:** check on real camera / DHM images of the T104 marks (phase images may need `smooth_px` > 1); refinement from the MI-40 residual shifts stays open (no todo yet, needs real data).

### 2026-11-19 08:36 CET — [MI-43] A-posteriori reference mask from detection
- **Status:** done
- **Changes:**
  - `src/mira/mosaic.py`: `detect_reference_region` / `ReferenceDetection` (pure); `MosaicBuilder` decides the reference source per tile (a priori → a posteriori → `whole_field`), rejects detections that conflict with structure seen by earlier tiles, anchors per tile, product-level reference = detected substrate minus detected structure; new `MosaicConfig` fields `reference_detection`, `detection_min_contrast` (5 σ), `detection_min_size_px`, `structure_sign`
  - `tests/test_mosaic.py`: 4 new tests (single-tile detection, rejection without contrast, stitching without a-priori mask vs. with it, default / disabled detection)
  - `TODO.md`: MI-43 to Done, new MI-84; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest`: 220 passed, 2 skipped, 1 xfailed (Python 3.12 `.venv`). Measured on MI-22 raster fields (Office PC, seeds 5–10, margin 2 µm): a-posteriori vs a-priori stitched phase |Δmean| ≤ 0.015 rad, std within 4 %; ring tiles detect, the centre tile (disc on plateau) is rejected by the conflict check (conflict fraction > 0.5) and falls back to `whole_field`.
- **Commits:** `331b946` feat(stitching): derive an a-posteriori reference mask per tile [MI-43], plus the `docs(todo)` commit.
- **Follow-ups:** the conflict check relies on the measurement order (ring first, SA6); `detection_min_contrast` is a start value until M7; MI-84 (deprecated scikit-image parameter in `clean_structure_mask`, warning only).

### 2026-11-19 08:44 CET — [MI-42] Size limits
- **Status:** done
- **Changes:**
  - `src/mira/mosaic.py`: builder state (accumulators, stored tile fields / phases, median stack) in complex64 / float32; new `mosaic_memory_bytes` with measured coefficients
  - `tests/test_mosaic.py`: dtype test; measured memory vs estimate for 3 × 3 and 4 × 4 rasters (±20 %)
  - `TODO.md`: MI-42 to Done; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest`: 223 passed, 2 skipped, 1 xfailed. Measured with `tracemalloc` (Office PC, tiles 128² and 256²): state 23 B per mosaic pixel + 14 B per tile pixel (ratio to the estimate 1.00–1.01), add_tile temporaries ≈ 204 B per tile pixel, close ≈ 76–85 B per mosaic pixel. Extrapolated: 300 µm at 63x (1725², 7 × 7 tiles of 512²) ≈ 250 MB state, ≈ 520 MB peak, ≈ 1.1 GB with `combine="median"`.
- **Commits:** `f6a93fb` perf(stitching): keep the mosaic state in 32 bit and estimate memory [MI-42], plus the `docs(todo)` commit.
- **Follow-ups:** none; the numbers should be re-measured on the DHM-PC with the worker pool (MI-60 / DL-B9).

### 2026-11-19 08:49 CET — [MI-60] Plug-in for the DHM service
- **Status:** done
- **Changes:**
  - `src/mira/plugins/__init__.py` (new): plug-in package
  - `src/mira/plugins/dhmconnect.py` (new): `PluginParameters` (M7 thresholds required), `GroupSession` (`add_tile`, `close`, `close_message`, `status`, `timings`), `open_group`, `run_group`, `describe`
  - `tests/test_plugin_dhmconnect.py` (new): 7 tests (stitching with messages, fusion choice, schema validation when `dhmconnect` is installed, duplicates / missing positions, validation, JSON-only state)
  - `src/mira/products.py`: `TileProduct.to_message` sends the context fields of a product built from arrays (fix, found while driving the plug-in with messages)
  - `tests/test_products.py`: round trip of a tile built from arrays
  - `src/mira/mosaic.py`: tile records match the `LayerProduct` 1.0 contract (anchor enum `ring_substrate` / `overlap` / `none`, first-tile `shift_um`, piston / tilt 0 instead of null, unwrap record with `k_offset` / `consistent` for fusion) (fix, found by validating the plug-in output)
  - `tests/test_mosaic.py`: anchor name, new record test
  - `TODO.md`: MI-60 to Done; `WORKLOG.md`: this entry
- **Tests:** `python -m pytest`: 231 passed, 3 skipped (optional dhmconnect / offaxisholo), 1 xfailed. The stitched and the fused product headers of the tests were validated with `dhmconnect.schemas.validate(..., "LayerProduct")` in the DHMConnect venv (`%LOCALAPPDATA%\Temp\dhmc312`): valid.
- **Commits:** `b4926bb` fix(products): send the context fields of a tile built from arrays [MI-60], `2e21736` fix(stitching): make the tile records match the LayerProduct contract [MI-40] (merged via `f6042bf`), `a2ea648` feat(stitching): add the incremental group plug-in for DHMConnect [MI-60], plus the `docs(todo)` commit.
- **Follow-ups:** DHMConnect DL-B9 can call the plug-in (note added there); the service must pass `experiment_uuid`, `context_id`, `job_id`, `parameter_set_id`, `config_hash` as metadata and `n_surround` through the capture context (contract fields); the fusion / stitching choice from the footprint is a rule of this plug-in (M4 says one pipeline; the service can force a mode); memory per group see MI-42.

### 2026-11-19 10:55 CET — [MI-11] Vendor the `StageImageCalibration` contract (follow-up of DHMConnect DL-A11)
- **Status:** done
- **Changes:**
  - `tests/contracts/StageImageCalibration.example.json` (new): vendored example of contract 1.0 (DHMConnect `b04fe69`)
  - `tests/contracts/MANIFEST.json`: re-exported (commit `b04fe69`; the other examples unchanged)
  - `tests/test_geometry.py`: `test_vendored_contract_example_round_trips`
  - `src/mira/geometry.py`: docstring points at the contract instead of "proposed here"
  - `WORKLOG.md`: this entry
- **Tests:** `python -m pytest`: 232 passed, 3 skipped, 1 xfailed.
- **Commits:** `3ab644d` test(geometry): vendor the StageImageCalibration contract example [MI-11], `b246d61` docs(geometry): point the calibration format at the dhmconnect contract [MI-11]. Branch `test/vendor-stage-image-calibration`, not merged.
- **Follow-ups:** none (MI-11 is already Done; no TODO.md change).

### 2026-11-26 14:25 CET — [MI-62] Offline use on experiment files
- **Status:** done
- **Changes:**
  - `src/mira/experiment.py` (new): `open_experiment`, `read_tile` (ProductSet → `TileProduct`), `group_info`, `read_layer` (`LayerProduct.from_h5`), `rebuild_layer` (stored `GroupSpec` + member tiles → `GroupSession` → `LayerProduct`, plug-in parameters without defaults, M7), `tile_from_raw` (frames via `offaxisholo.io.experiment.capture_frames`, reconstruction function from the caller, capture context from the stored ProductSet), `evaluate_group` (`evaluate_layer`, source `mira.offline`), `save_report` / `save_layer_product` (`ExperimentFile.save_result`, header as attribute, buffers as datasets).
  - `tests/test_experiment_file.py` (new): vendored example (tiles, layer, group), offline rebuild, comparison against a flat target and saving through a fake `ExperimentFile`, clear errors without the access layer or OffAxisHolo, raw archive → OffAxisHolo → tiles → rebuild (skipped without OffAxisHolo; run in the OffAxisHolo venv: passed).
  - `tests/fixtures/nanofactorysystem_dhm_example.h5` (new): copy of nanofactorysystem `test/storage/data/dhm_example/experiment.h5` (`12686ef` there).
  - `tests/test_import_hygiene.py`: `import mira.experiment` stays light.
  - `TODO.md`: MI-62 to Done. `WORKLOG.md`: this entry.
- **Tests:** `.venv` (Python 3.12): `python -m pytest` 242 passed, 4 skipped, 1 xfailed (MI-79); the raw end-to-end test with OffAxisHolo installed: 2 passed; black clean.
- **Commits:** `b6d014d` feat(experiment): offline fusion, stitching and comparison on experiment.h5 [MI-62]; this docs(todo) commit.
- **Follow-ups:** the writing path was tested with a fake `ExperimentFile`; a run against the real access layer needs nanofactorysystem's `analysis/` on the path (done there when T90 stores reports). Targets in the file come with T89. Part of the cross-repository work package AP4 (planning 2026-11-26) with nanofactorysystem T83 / T79, DHMConnect DL-B7 and OffAxisHolo K12.

### 2026-12-02 13:09 CET — [GUI-E1–E11] Todos from the review of the colleague's GUI software
- **Status:** done
- **Changes:**
  - `TODO.md`: Source: review of the colleague's GUI software (`Datentransfer/Software`) with the maintainer, results and decisions GUI-E1–E11 in `Code/Output_Software/` (files 40, 60, 70, 80). New MI-12 (coordinate frames and the `sample` mirror, GUI-E11), MI-23 (control-point registration with residual QC), MI-54 (circular statistics), MI-85 (`mira.surface` with ISO 16610-61 / ISO 25178-2), MI-86 (formula audit); new phase G with MI-90–MI-95 (`mira.gui`, GUI-E3); number block 9x GUI; phase-plan rows and suggested order; decided row GUI-E1–E11.
  - `WORKLOG.md`: this entry.
- **Tests:** none (todo files only, no code changed).
- **Commits:** this docs(todo) commit on branch `docs/gui-review-todos` (not merged, not pushed).
- **Follow-ups:** MI-90 waits for OffAxisHolo L0, MI-12 for nanofactorysystem T183.

### 2026-12-02 14:16 CET — [MI-12] Axis rule: MI-12 waits for a decision
- **Status:** done
- **Changes:**
  - `TODO.md`: MI-12 waits for the T183 document and an explicit decision of the maintainer; existing product geometry stays unchanged; decided row GUI-E11 amended.
  - `WORKLOG.md`: this entry.
- **Tests:** none (todo files only).
- **Commits:** this docs(todo) commit on branch `docs/gui-review-todos`.
- **Follow-ups:** none.

### 2026-12-02 20:25 CET — [MI-23] Control-point registration with residual QC
- **Status:** done
- **Changes:**
  - `src/mira/register.py`: `ControlPointFit`, `fit_control_points`, `registration_from_control_points`, `check_registration`, `OUTLIER_K`, `OUTLIER_FLOOR_UM`.
  - `tests/test_control_points.py` (new): 12 synthetic tests (exact and noisy rigid transforms with stated tolerances, scale, mirror, outlier, fewer than three pairs, bad input, RMS limit, check / replace of an automatic registration, rotated fit).
  - `TODO.md`: MI-23 to Done. `WORKLOG.md`: this entry.
- **Tests:** `python -m pytest` (Python 3.14 venv): 196 passed, 62 skipped, 1 xfailed (before: 184 passed); black clean.
- **Commits:** `eb0867c` feat(registration): add control-point fit with residual QC [MI-23], plus this docs(todo) commit on `feat/mi-23-control-points`.
- **Follow-ups:** the defaults of the outlier rule (3.0, 0.01 µm) and the RMS limit are to be checked with real control points (M7); the GUI (MI-90 ff.) provides the point picking. Integration note: mark 4–6 features on two overlapping tiles and compare `check_registration` with the phase-correlation result.

### 2026-12-02 20:27 CET — [MI-54] Circular statistics for wrapped-phase comparisons
- **Status:** done
- **Changes:**
  - `src/mira/deviation.py`: `wrap_rad`, `circular_stats`, `compare(wrapped_phase=)` (wrapped differences, circular-mean levelling, circular keys in every statistics block; refuses the height domain).
  - `tests/test_deviation.py`: 6 new tests (scipy reference, wrap range, wrapped vs plain comparison with a piston near π, unchanged default, refusals, message round trip).
  - `TODO.md`: MI-54 to Done. `WORKLOG.md`: this entry.
- **Tests:** `python -m pytest` (Python 3.14 venv): 202 passed, 62 skipped, 1 xfailed; scipy reference check included.
- **Commits:** `762bcf2` feat(comparison): circular statistics for wrapped-phase comparisons [MI-54], plus this docs(todo) commit on `feat/mi-54-circular-stats`.
- **Follow-ups:** the DeviationReport contract (DHMConnect) lists no circular keys; they travel as extra `stats` keys. If nanofactorysystem should read them, add them to the contract there. The ±k·sigma classification on wrapped deviations still uses the plain `sigma` argument.

### 2026-12-03 12:57 CET — [MI-96] Import ExperimentFile from the installed nanofactorysystem package
- **Status:** done
- **Changes:**
  - `src/mira/experiment.py`: `_experiment_file()` imports `from nanofactorysystem.storage import ExperimentFile`; message and `save_report` docstring name it.
  - `tests/test_experiment_file.py`: missing-layer test hides `nanofactorysystem.storage`; new test with a fake `nanofactorysystem.storage.ExperimentFile`.
  - `TODO.md`: MI-96 to Done; notes at MI-74 / MI-75 (OffAxisHolo P15 signatures, separate commit). `WORKLOG.md`: this entry.
- **Tests:** targeted: `tests/test_experiment_file.py` 11 passed.
- **Commits:** `3a01879` fix(experiment): import ExperimentFile from nanofactorysystem.storage [MI-96], `9e9aff9` test(experiment): hide and fake nanofactorysystem.storage [MI-96], plus this docs(todo) commit.
- **Follow-ups:** no fallback to `experiment_analysis` (only needed for nanofactorysystem versions before T188; easy to add if the maintainer wants it). Ruff reports pre-existing RUF100 / RUF059 findings in `tests/test_experiment_file.py` lines not touched here.

### 2026-12-03 12:59 CET — [MI-80] Detection and corners of multi-level structures
- **Status:** done (documented limit with an error; detection unchanged)
- **Changes:**
  - `src/mira/processing/segmentation.py`: `segment_by_grid` raises `SegmentationError` when it gives fewer than rows × cols segments (message: cut mask, corner count, remedy `threshold_method='manual'`).
  - `src/mira/processing/detection.py`: `threshold_detection` docstring documents the Otsu limit for multi-level structures.
  - `tests/test_multilevel_detection.py` (new): 3 tests.
  - `TODO.md`: MI-80 to Done. `WORKLOG.md`: this entry.
- **Tests:** full `python -m pytest` (MIRA): 206 passed, 62 skipped, 1 xfailed.
- **Commits:** `c2c94e9` fix(segmentation): refuse a grid with empty cells instead of fewer segments [MI-80], `ad676b8` test(segmentation): multi-level quadrants with Otsu and manual threshold [MI-80], plus this docs(todo) commit.
- **Follow-ups:** finding: Otsu threshold 1.008 for the quadrants (between levels 1 and 2); with a manual threshold of 0.5 the four segments carry levels 1, 2, 3, 4 exactly. Grid segmentation of non-quadrilateral masks with all cells filled (gratings) is unchanged. Integration note: if a publication script ever produced fewer segments than requested it now stops; MI-04 (regression on the published numbers) is still missing, so this could not be checked against the publication data.

### 2026-12-04 15:41 CET — [MI-97] Re-vendor the DHMConnect contract examples
- **Status:** done
- **Changes:**
  - `tests/contracts/ParameterSet.example.json`, `tests/contracts/StageImageCalibration.example.json`, `tests/contracts/MANIFEST.json`: exported from DHMConnect `a36cb52` (`python -m dhmconnect.schemas.export tests/contracts --no-schemas --only …`).
  - `TODO.md`: MI-97 to Done. `WORKLOG.md`: this entry.
- **Tests:** every test module that reads `tests/contracts`: 56 passed.
- **Commits:** `896cdd8` test(contracts): re-vendor the DHMConnect examples of a36cb52 [MI-97], plus this docs(todo) commit.
- **Follow-ups:** `MeasurementRecipe` and `Status` are not vendored here (MIRA does not read them). The plug-in could read its thresholds from `ParameterSet.group_postprocessing` itself; today the DHM service passes them (DHMConnect DL-B9), so nothing is needed.

### 2026-12-04 18:44 CET — [K28 (OffAxisHolo)] Build DHMConfig with the new field names
- **Status:** done (the part of OffAxisHolo K28 in this repository)
- **Changes:**
  - `tests/test_experiment_file.py`: `wavelength_m` / `pixel_pitch_m` instead of the deprecated `wavelength` / `pixel_pitch`.
  - `WORKLOG.md`: this entry.
- **Tests:** the changed test module passed without the DeprecationWarning.
- **Commits:** `2065a9e` test: build DHMConfig with wavelength_m and pixel_pitch_m [K28], plus this docs(todo) commit.
- **Follow-ups:** OffAxisHolo K28 (removing the old names) waits for the maintainer's decision.

### 2026-12-04 18:47 CET — [MI-75, MI-74] Radial PSD and Zernike decomposition of maps
- **Status:** done
- **Changes:**
  - `src/mira/analysis/spectral.py` (new): `PSDResult`, `radial_psd_analysis` (MI-75).
  - `src/mira/analysis/wavefront.py` (new): `ZernikeResult`, `zernike_analysis` (MI-74).
  - `src/mira/noise.py`: module doc points to the wrapper.
  - `src/mira/visualization/plotter_stats.py`: `plot_zernike_modes`, `plot_radial_psd`.
  - `tests/test_zernike_psd.py` (new): 5 tests.
  - `TODO.md`: MI-74, MI-75 to Done. `WORKLOG.md`: this entry.
- **Tests:** `pytest tests/test_zernike_psd.py tests/test_import_hygiene.py`: 12 passed (`import mira` stays free of matplotlib).
- **Commits:** `89df846` feat(analysis): add the radial PSD of maps as a wrapper of OffAxisHolo [MI-75], `aaa4c75` feat(analysis): add the Zernike decomposition of maps as a wrapper [MI-74], `e8895cf` feat(visualization): plot Zernike modes and radial PSDs [MI-74, MI-75], plus this docs(todo) commit.
- **Follow-ups:** Structure and ImageData keep their pixel size as (x, y); the wrappers turn it into (y, x). The publication analysis is not touched (no MI-04 regression needed).

### 2026-12-05 11:45 CET — [MI-90] Design `mira.gui`
- **Status:** partial (design written, waiting for maintainer approval)
- **Changes:**
  - `docs/gui/DESIGN.md` (new): views, main window, architecture, embedding, templates, open points M-G1–M-G7
  - `TODO.md`: MI-90 moved to Blocked (waiting for approval)
- **Tests:** none (documentation only)
- **Commits:** `07eb061` docs(gui): add the design of the MIRA GUI [MI-90]
- **Follow-ups:** approval; proposed new todo for typed `EvaluationSettings` (M-G4) after the decision

### 2026-12-05 12:54 CET — [MI-90] Approve the GUI design
- **Status:** done
- **Changes:**
  - `docs/gui/DESIGN.md`: status approved 2026-12-05 12:54 CET, decisions recorded
  - `TODO.md`: MI-90 moved to Done; new MI-98 (shared typed settings), MI-99 (manual registration mode)
- **Tests:** none (documentation only)
- **Commits:** `cf83a06` docs(gui): approve the GUI design with the maintainer's decisions [MI-90]
- **Follow-ups:** MI-98 can start now; MI-91 after nfqt

### 2026-12-05 13:38 CET — [MI-98] Typed EvaluationSettings with UI metadata
- **Status:** done
- **Changes:**
  - `src/mira/ui_meta.py`, `src/mira/settings.py` (new)
  - `tests/test_ui_meta.py` (new)
  - `TODO.md`: MI-98 moved to Done
- **Tests:** tests/test_ui_meta.py → 8 passed, 1 skipped (nanofactorysystem not installed in the GUI venv)
- **Commits:** a6ad79e 15a4088 
- **Follow-ups:** MI-91 / MI-92 / MI-93 forms use it

### 2026-12-05 13:46 CET — [MI-91] Package skeleton mira.gui
- **Status:** done
- **Changes:**
  - `pyproject.toml`, `src/mira/gui/{__init__,__main__,app,data}.py`, `panels/__init__.py` (new)
  - `tests/test_import_hygiene.py`, `tests/gui/*` (new)
  - `TODO.md`: MI-91 moved to Done
- **Tests:** full suite in the GUI venv: 229 passed, 63 skipped, 1 xfailed (MIRA GUI tests 17 passed)
- **Commits:** `4d81b87` `06b624b` `845c588` `f75c134` 
- **Follow-ups:** MI-94 after MI-85, MI-95

### 2026-12-05 13:46 CET — [MI-93] Deviation Viewer
- **Status:** done
- **Changes:**
  - `src/mira/gui/panels/deviation.py` (new)
  - `TODO.md`: MI-93 moved to Done
- **Tests:** full suite in the GUI venv: 229 passed, 63 skipped, 1 xfailed (MIRA GUI tests 17 passed)
- **Commits:** `4d81b87` `06b624b` `845c588` `f75c134` 
- **Follow-ups:** –

### 2026-12-05 13:46 CET — [MI-92] Registration Inspector
- **Status:** done
- **Changes:**
  - `src/mira/gui/panels/registration.py` (new)
  - `TODO.md`: MI-92 moved to Done
- **Tests:** full suite in the GUI venv: 229 passed, 63 skipped, 1 xfailed (MIRA GUI tests 17 passed)
- **Commits:** `4d81b87` `06b624b` `845c588` `f75c134` 
- **Follow-ups:** –

### 2026-12-05 13:46 CET — [MI-99] Manual registration mode with saved profiles and polygon fallback
- **Status:** done
- **Changes:**
  - `src/mira/gui/panels/registration.py`, `src/mira/gui/data.py`
  - `TODO.md`: MI-99 moved to Done
- **Tests:** full suite in the GUI venv: 229 passed, 63 skipped, 1 xfailed (MIRA GUI tests 17 passed)
- **Commits:** `4d81b87` `06b624b` `845c588` `f75c134` 
- **Follow-ups:** –

### 2026-12-05 18:05 CET — [MI-85] Surface metrology mira.surface
- **Status:** done
- **Changes:**
  - `src/mira/surface.py` (new): `fill_holes_laplace`, `remove_form`, `gaussian_filter`, `separate`, `areal_parameters`, `areal_psd`, `circular_roi`
  - `tests/test_surface.py` (new): analytic tests (sine parameters, filter transmission at 0.5 / 1 / 2 λc, Parseval with and without mask, exact form fits, harmonic hole filling)
  - `CLAUDE.md`: architecture entry
  - `TODO.md`: MI-85 to Done
- **Tests:** `tests/test_surface.py` + `tests/test_import_hygiene.py` 24 passed
- **Commits:** `a387ce9` feat(surface): add ISO areal surface metrology for height maps [MI-85]
- **Follow-ups:** MI-94 (surface panel) can start. Integration note: compare Sa / Sq of one confocal measurement with the instrument software at the same λs / λc.

### 2026-12-05 17:37 CET — [MI-94] Surface panel
- **Status:** done
- **Changes:**
  - `src/mira/surface.py`: `SurfaceResult`, `analyse()` (hole filling → form → S / L filter → parameters per band, radial PSD)
  - `src/mira/settings.py`: `SurfaceSettings` typed front
  - `src/mira/gui/panels/surface.py` (new): `SurfacePanel`
  - `src/mira/gui/data.py`: `load_height_map` (.npz with `height_um`, `pixel_um`)
  - `src/mira/gui/app.py`: Surface tab, "Open height map" action
  - `tests/test_surface.py`, `tests/test_ui_meta.py`: pipeline and settings tests
  - `tests/gui/test_panel_surface.py` (new); `tests/gui/test_panel_gui.py`: tab list includes Surface
  - `TODO.md`: MI-94 to Done
- **Tests:** full suite 252 passed, 62 skipped, 1 xfailed
- **Commits:** `6739e0e` feat(surface): add the analyse pipeline and SurfaceSettings front [MI-94]; `e105f4d` feat(gui): add the Surface panel with ISO filters and PSD limits [MI-94]
- **Follow-ups:** a direct "height from a layer product" source needs Δn (M-G5) and could come later; check with one real confocal map.

### 2026-12-06 01:03 CET — [MI-95] Build the mira-gui EXE
- **Status:** partial (test protocol on a PC without Python open)
- **Changes:**
  - `tools/exe/mira_gui.py` (new): PyInstaller entry (the relative import of `gui/__main__.py` fails when frozen)
  - `docs/gui/EXE.md` (new): build procedure, build of 2026-12-06 (PyInstaller 6.22.3, Python 3.14.10, 399 MB, archive SHA-256 `09b1134d…d037`), smoke test, test protocol
  - `TODO.md`: MI-95 status
- **Tests:** smoke test: the EXE starts on the build PC and shows the main window after 25 s, no error dialog
- **Commits:** `72c8617` build(gui): build the mira-gui EXE and record the build [MI-95]
- **Follow-ups:** test protocol of `docs/gui/EXE.md` on a PC without Python (maintainer); build output in `Code/_exe_build/` (not versioned)

### 2026-12-06 09:22 CET — [MI-100] Plot style and structure detection debug plot
- **Status:** done
- **Changes:**
  - `src/mira/processing/detection.py`: `threshold_level` split out of `threshold_detection` (mask unchanged)
  - `src/mira/visualization/style.py` (new): `PlotStyle`, `resolve_style` and helpers; field names shared with `offaxisholo.visualization.style`
  - `src/mira/visualization/plotter_2d.py`: `plot_image` on `PlotStyle` (arguments at None take the style or the old defaults; `font_size` kept)
  - `src/mira/visualization/visualization_debug.py`: `plot_detection_debug`, `plot_processor_debug`, `DetectionDebugResult`
  - `src/mira/visualization/__init__.py`: exports
  - `tests/test_plot_style_debug.py` (new): 6 tests
  - `CLAUDE.md`: visualization entry
  - `TODO.md`: MI-100 added as Done
- **Tests:** new tests 6 passed; full suite 258 passed, 62 skipped, 1 xfailed. Debug plot checked visually on a rotated two-level square. black not run (not installed in the available venvs). MI-04 regression does not exist yet; the change touches no analysis number (threshold mask identical, tested).
- **Commits:** `a65870a` refactor(detection): split threshold_level out of threshold_detection [MI-100], `724c824` feat(visualization): add PlotStyle and the detection debug plot [MI-100], `a7a2da7` docs(claude): describe PlotStyle and the detection debug plot [MI-100]
- **Follow-ups:** integration note for the maintainer: run `plot_processor_debug` on one real DOE image and check the threshold and corner markers; `plot_image_with_profile` and the other plot functions could take `style=` as well (not done, their many arguments already cover the settings).

### 2026-12-06 12:33 CET — [MI-84] remove_small_objects without the deprecated min_size
- **Status:** done
- **Changes:**
  - `src/mira/processing/detection.py`: `_remove_small_objects` (max_size = min_size − 1, fallback for older scikit-image), used by `clean_structure_mask`
  - `tests/test_clean_mask.py` (new): 2 tests
  - `TODO.md`: MI-84 → Done
- **Tests:** `test_clean_mask.py`, `test_processor_regression.py`, `test_mosaic.py`, `test_reliability_reference.py` with `-W error::FutureWarning`: 26 passed, 62 skipped (publication data missing)
- **Commits:** `7d09b5f` fix(detection): call remove_small_objects without the deprecated min_size [MI-84]
- **Follow-ups:** confirm with the MI-04 regression once the publication data exist

### 2026-12-06 12:37 CET — [MI-82] No silent default refractive index
- **Status:** partial (publication scripts and MI-04 regression open)
- **Changes:**
  - `src/mira/processing/phase_retrieval.py`: `PUBLICATION_N_RESIN`, `resolve_n_resin`; `n_resin=None` defaults with warning in the three conversion functions
  - `src/mira/processor.py`: `StructureProcessor(n_resin=None)` resolved with warning
  - `tests/test_n_resin_default.py` (new): 2 tests
  - `TODO.md`: MI-82 status
- **Tests:** full suite 260 passed, 62 skipped, 1 xfailed (before the new test file); new tests 2 passed. Five existing tests construct a processor without `n_resin` and now show the warning (intended).
- **Commits:** `0cc95a7` fix(phase): warn when the refractive index falls back to 1.52 [MI-82]
- **Follow-ups:** publication scripts pass n = 1.52 explicitly (they live with the MI-04 data)

### 2026-12-06 12:39 CET — [MI-71] One segmentation implementation
- **Status:** done
- **Changes:**
  - `src/mira/core/structure.py`: `Structure.segment()` delegates to `segment_structure`; the duplicate `_segment_grid` / `_segment_kmeans` / `_segment_watershed` removed
  - `tests/test_segmentation_paths.py` (new): 3 tests
  - `CLAUDE.md`, `TODO.md`: MI-71 → Done
- **Tests:** segmentation paths, plot style / debug, multilevel detection, processor smoke: 15 passed, 1 xfailed
- **Commits:** `c30643d` refactor(structure): let Structure.segment use segment_structure [MI-71], `0a1e7b9` docs(claude): one segmentation implementation [MI-71]
- **Follow-ups:** none (processor path unchanged)

### 2026-12-06 12:41 CET — [MI-86] Formula audit of the publication analysis
- **Status:** done
- **Changes:**
  - `docs/FORMULA_AUDIT.md` (new): 18 formulas with equation, code location and test
  - `tests/test_formula_audit.py` (new): table check (code and test exist) and number tests for F1–F9
  - `TODO.md`: MI-86 → Done; new MI-101 (empty mask in grid segmentation), MI-102 (curvature number test)
- **Tests:** `tests/test_formula_audit.py` 26 passed
- **Commits:** `b251447` docs(analysis): add the formula audit of the publication analysis [MI-86]
- **Follow-ups:** MI-101, MI-102; MI-04 for the stored publication data

### 2026-12-06 12:42 CET — [MI-102] Curvature number test
- **Status:** done
- **Changes:**
  - `tests/test_topology_units.py`: `test_curvature_of_a_paraboloid`
  - `docs/FORMULA_AUDIT.md`: row F16 points to it, gap removed
  - `TODO.md`: MI-102 → Done
- **Tests:** topology units and formula audit: 50 passed
- **Commits:** `6e18d52` test(topology): check the curvature on an analytic paraboloid [MI-102]
- **Follow-ups:** none

### 2026-12-06 12:43 CET — [MI-101] Empty structure in grid segmentation
- **Status:** done
- **Changes:**
  - `src/mira/processing/segmentation.py`: `SegmentationError` for a structure without pixels; mask via `ma.getmaskarray`
  - `tests/test_segmentation_paths.py`: test
  - `TODO.md`: MI-101 → Done
- **Tests:** full suite 293 passed, 62 skipped, 1 xfailed
- **Commits:** `bc98d33` fix(segmentation): refuse grid segmentation of an empty structure [MI-101]
- **Follow-ups:** none

### 2026-12-06 18:34 CET — [MI-103] Todo: speckle fusion now also in OffAxisHolo
- **Status:** done (todo bookkeeping)
- **Changes:**
  - `TODO.md`: new MI-103 (parity or shared kernel with `offaxisholo.reconstruction.speckle_fusion`, OffAxisHolo P22)
- **Tests:** none (todo only)
- **Commits:** see `docs(todo): add MI-103 for the OffAxisHolo speckle fusion kernel`
- **Follow-ups:** MI-103 after OffAxisHolo P23

### 2026-12-09 18:48 CET — [MI-83] Master plan v0.6 copy and CLAUDE.md facts
- **Status:** done
- **Changes:**
  - `docs/system/SOFTWARE_PLAN_OVERVIEW.md`: byte-identical copy of the master v0.6 (GUI-E5/E6 in §12, milestone state in §8)
  - `CLAUDE.md`: `requires-python >=3.12` (was described as `>=3.10` until M9), extras `io` / `gui`, `nfqt` by hand, entry point `mira-gui`; architecture lists the product and feedback modules, the plug-in, `settings` / `ui_meta` and `gui/` (Current Status / Status Update Anchor untouched)
  - `WORKLOG.md`: this entry
- **Tests:** none (documentation only); baseline of the day: 352 passed, 3 skipped, 1 xfailed (venv `%LOCALAPPDATA%\nanofactory-venvs\mira`)
- **Commits:** `a8738cb` docs(system): copy master plan v0.6; `71335ff` docs: bring the CLAUDE.md facts up to date
- **Follow-ups:** none (branch `docs/plan-v0.6-and-claude-md` for the maintainer to merge)

### 2026-12-09 22:31 CET — [MI-104] mira-gui acceptance test and the ParameterSet of a layer
- **Status:** done
- **Changes:**
  - `src/mira/gui/data.py`: `layer_context(path, group_id)`
  - `src/mira/gui/app.py`: `BrowserPanel.load_selected_layer` passes the context
  - `tests/gui/test_data.py`, `tests/gui/test_panel_gui.py`: regression tests
  - `TODO.md`: MI-104 to Done, new MI-105 (minor findings)
- **Tests:** MIRA full suite 354 passed, 3 skipped, 1 xfailed (mira venv); `tests/gui` 13 passed. `mira-gui` driven offscreen: experiment browser on the NFS example file, Deviation compare and export, Registration automatic / manual / control points / export, Surface analysis and export, error dialog for a bad height map. The busy status text after a finished job is fixed in nfqt Q6.
- **Commits:** `c0d1eba` fix(gui): give a layer from the experiment file its ParameterSet [MI-104]
- **Follow-ups:** MI-105

### 2026-12-09 23:27 CET — [MI-106] Design review findings recorded
- **Status:** done (todo recorded; implementation open)
- **Changes:**
  - `TODO.md`: new MI-106 (plain axes on the deviation histogram and the PSD plot, table column widths)
- **Tests:** none (todo only); MIRA GUI 13 passed against nfqt Q7
- **Commits:** see the docs(todo) commit of this entry
- **Follow-ups:** MI-106 after nfqt Q7 is merged

### 2026-12-17 09:57 CET — [MI-107] Todo: Deviation Viewer layout when narrow
- **Status:** done
- **Changes:**
  - `TODO.md`: new MI-107 (settings column takes the width, image views cut off), found during the colleague's review of the system GUI (NFS T253).
- **Tests:** none (todo bookkeeping only)
- **Commits:** see `git log` of branch `docs/mi-107-deviation-layout-todo`
- **Follow-ups:** –

### 2026-12-17 11:05 CET — [MI-107] Deviation Viewer layout when narrow
- **Status:** done
- **Changes:**
  - `src/mira/gui/panels/deviation.py`: settings column in a `QScrollArea` (220–380 px) beside the views in a `QSplitter`; `_fit_side` shrinks it on narrow widths until the splitter is dragged; views in a `QGridLayout` re-arranged to 3 / 2 / 1 columns (`VIEW_MIN_WIDTH_PX` = 360).
  - `tests/gui/test_panel_gui.py`: parametrised test (800 / 1300 / 1700 px): columns, view widths, visible colour bars inside their view.
  - `TODO.md`: MI-107 → Done.
- **Tests:** `pytest tests/gui` 16 passed (mira venv, offscreen, nfqt from `feat/q8-readable-log-dock`); the new test fails against the old layout (3 failed).
- **Commits:** fix(gui): keep Deviation Viewer views readable when narrow [MI-107]; docs(todo): close MI-107
- **Follow-ups:** –
