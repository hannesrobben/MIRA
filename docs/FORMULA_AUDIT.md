# Formula audit of the publication analysis (MI-86)

Every formula the DOE publication analysis uses, with its equation, the code that computes it and the test
that checks it. `tests/test_formula_audit.py` reads the table: a row whose code location or test disappears
fails the test suite. Pattern: Deggsign `audit_formulas.py` (colleague's software, used with permission):
finding → number evidence → correction → regression test.

Symbols: φ unwrapped phase (rad), h height (m), λ wavelength (m), Δn = n_resin − n_air, i segment index
(background-relative eroded segment means), n number of points.

Status 2026-12-06: every formula below has a number test (synthetic values or a reference implementation).
The end-to-end check on the stored publication data is MI-04 (data with the maintainer); rule 7 of
`CLAUDE.md` applies.

| ID | Formula | Equation | Code | Test |
|---|---|---|---|---|
| F1 | Phase → height | h = φ λ / (2π Δn) | `mira.processing.phase_retrieval:convert_phase_to_height` | `tests/test_formula_audit.py::test_phase_to_height_and_back` |
| F2 | Height → phase | φ = 2π Δn h / λ | `mira.processing.phase_retrieval:convert_height_to_phase` | `tests/test_formula_audit.py::test_phase_to_height_and_back` |
| F3 | Height unit conversion | h_to = h_from · f_from / f_to (m 1, mm 1e-3, µm 1e-6, nm 1e-9) | `mira.processing.phase_retrieval:convert_height_unit` | `tests/test_formula_audit.py::test_height_unit_conversion` |
| F4 | Background subtraction | d' = d − mean(background) | `mira.processing.phase_retrieval:adjust_background` | `tests/test_formula_audit.py::test_background_subtraction_uses_the_background_mean` |
| F5 | Eroded segment statistics | mean, std over the segment eroded by `offset_pixels` | `mira.analysis.segment_data:extract_segment_statistics` | `tests/test_formula_audit.py::test_segment_statistics_are_background_relative_eroded_means` |
| F6 | Background-relative means | m_i,rel = m_i − m_background | `mira.analysis.segment_data:make_relative` | `tests/test_formula_audit.py::test_segment_statistics_are_background_relative_eroded_means` |
| F7 | Δn fit through the origin | c = Σ φ_i h_i / Σ h_i², Δn = c λ / (2π), R² = 1 − SS_res / SS_tot | `mira.processing.calibration:calculate_delta_n` | `tests/test_formula_audit.py::test_delta_n_fit_through_the_origin_recovers_delta_n` |
| F8 | Δn uncertainty | σ_Δn = √(σ_n_resin² + σ_n_air²) | `mira.analysis.sensitivity:propagate_delta_n_uncertainty` | `tests/test_formula_audit.py::test_delta_n_uncertainty_in_quadrature` |
| F9 | Δn sensitivity sweep | RMSE(Δn) of φ_i − (2π Δn / λ) h_i over Δn ± k σ_Δn | `mira.analysis.sensitivity:sweep_delta_n_sensitivity` | `tests/test_formula_audit.py::test_delta_n_sweep_is_best_at_the_true_delta_n` |
| F10 | Linear regression | OLS y = a x + b, R², standard errors (as `scipy.stats.linregress`) | `mira.analysis.comparison:fit_linear_regression` | `tests/test_masked_inputs.py::test_regression_plain_input_matches_scipy` |
| F11 | Segment regression | F10 on paired segment means of two structures | `mira.analysis.comparison:fit_segment_regression` | `tests/test_processor_regression.py::test_method_matches_the_analysis_function` |
| F12 | Bland-Altman | bias = mean(d), LoA = bias ± 1.96 SD(d), percent variant d / mean · 100 | `mira.analysis.comparison:bland_altman_compute` | `tests/test_bland_altman.py::test_compute_reproduces_former_function` |
| F13 | ICC(1,1), ICC(2,1), ICC(3,1) | Shrout & Fleiss 1979 from the two-way ANOVA table, CI and F test | `mira.analysis.reliability:compute_icc` | `tests/test_reliability_reference.py::test_matches_pingouin` |
| F14 | ICC reference example | Shrout & Fleiss table 2 values | `mira.analysis.reliability:compute_icc` | `tests/test_reliability_reference.py::test_shrout_fleiss_example` |
| F15 | Gradient magnitude | \|∇h\| = √((∂h/∂x)² + (∂h/∂y)²), per metre | `mira.analysis.topology:compute_gradient_magnitude` | `tests/test_topology_units.py::test_gradient_is_per_metre` |
| F16 | Curvature | Laplacian / mean curvature of h with pixel size in metres (unit check only) | `mira.analysis.topology:compute_curvature` | `tests/test_topology_units.py::test_implausible_pixel_size_is_rejected` |
| F17 | Radial PSD | Parseval-normalised 2D periodogram, radially averaged, 1/µm | `mira.analysis.spectral:radial_psd_analysis` | `tests/test_zernike_psd.py::test_psd_equals_the_minimal_mira_implementation_on_a_masked_map` |
| F18 | Zernike decomposition | least squares on Noll-normalised Z_j over the masked disc | `mira.analysis.wavefront:zernike_analysis` | `tests/test_zernike_psd.py::test_zernike_finds_defocus_and_astigmatism_on_a_structure` |

## Gaps

- F16 is checked for its units only; a number test on an analytic surface (e.g. a paraboloid with known
  curvature) is still missing.
- The default refractive index 1.52 now warns (MI-82); the publication scripts must pass it explicitly.
