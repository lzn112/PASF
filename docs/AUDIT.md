# Release audit and scientific limitations

Audit date: 2026-08-31. This local candidate does not change the development repository or manuscript.

## Final PASF versus historical labels

The manuscript defines the target estimator on direct state residuals. Its main BAcc and component rows match `no_smoothing` in the component archives:

| Configuration | U-Sleep domain-macro BAcc (%) | CNN--Transformer domain-macro BAcc (%) |
|---|---:|---:|
| Final direct-residual PASF (`no_smoothing`) | 74.70 ± 0.22 | 73.22 ± 0.49 |
| Archived smoothed PASF (`pasf`) | 74.35 ± 0.32 | 73.05 ± 0.50 |

The `marginal`, `shared_only`, and `prevalence_weighted` historical component controls still use smoothing. Therefore, relative to final direct-residual PASF, those comparisons can differ in smoothing as well as aggregation/gating. This release preserves the implementations and explicitly records the limitation; it does not claim these are new matched ablations with identical smoothing settings.

## Main negative-transfer table uses another configuration

| Configuration | U-Sleep domain-macro NTR (%) | CNN--Transformer domain-macro NTR (%) | U-Sleep ΔF1 (pp) | CNN--Transformer ΔF1 (pp) |
|---|---:|---:|---:|---:|
| Smoothed archive / current main NTR text | 42.81 | 42.13 | 2.77 | 4.40 |
| Direct-residual archive | 39.79 | 40.17 | 3.17 | 4.61 |

Source: `stable_negative_transfer_summary.csv` in the two normal-subject archives, and `no_smoothing_stable_negative_transfer_summary.csv` in the U-Sleep component archive / CNN normal-subject archive. The replay tool reads these summaries and exports the comparison; it does not reconstruct final-estimator NTR from epoch predictions.

Before publication, the authors need to either update the reliability analysis consistently using direct-residual outputs and audit all dependent counts, intervals and prose, or explicitly identify a separate smoothed diagnostic. Replacing just two percentages is insufficient. No manuscript change is made here.

The oracle appendix explicitly fixes ridge 0.001, smoothness 1 and ±12 dB clipping, and therefore remains a diagnostic of the smoothed archived estimator. It must not be represented as validation of the final direct-residual estimator.

## CNN--Transformer PSDNorm seed coverage

Two main-table cells differ from the complete five-seed metric JSONs:

| Cell | Manuscript (%) | Five-seed recomputation (%) |
|---|---:|---:|
| Sleep-EDF PSDNorm | 69.13 ± 0.78 | 69.26 ± 0.73 |
| Four-domain average PSDNorm | 70.48 ± 0.10 | 70.49 ± 0.09 |

The historical paired-recording archive lacks the seed1337/Sleep-EDF PSDNorm job. Recomputing the Sleep-EDF row and complete-domain averages using only seeds 7, 17, 23 and 42 reproduces the manuscript's two values. This supports a partial-seed summary as the explanation; it does not establish the manuscript's editing history. The other three domain cells use five available seeds. Evidence and the source CSV hash are retained in `provenance/original_psdnorm_paired_coverage.*`.

The release uses all 20 available source metric JSONs and reports the difference. It does not drop seed1337 to force agreement. The remaining 78 main-table cells, including both final PASF rows, match to the manuscript's displayed precision. Strict comparison remains available with `--strict-manuscript`.

The CNN SF-UIDA manuscript row corresponds to `cnn_transformer_sf_uida_sc_multiseed_v1`, not the later `safe_multiseed_v2` experiment. The correct `sc_v1` archive is bundled; the current runner also identifies its protocol as `sf_uida_sc_v1`.

## Statistical unit and provenance

The original analysis checks uniqueness of the historical `subject_id` column, but that field behaves as a recording key. The manuscript reports repeated nights among 740 recordings from approximately 664 participants. These are recording-level bootstrap intervals, not participant-cluster intervals. The release protocol clarifies this wording without changing numeric calculations. Source-artifact sampling is fixed; training-seed variability does not include uncertainty from rebuilding source templates.

Numeric manuscript expectations are recorded in `provenance/manuscript_expected_main.json`; its author-document fingerprint is omitted from this review snapshot. Only numeric main-table expectations are included, not the manuscript or its private editing history.

## Environment and portability

The development metadata claimed Python >=3.10 while the configured environment actually ran CPython 3.9.20. The release declares >=3.9 and records the actual validation environment. A successful local test does not establish compatibility for every later Python, CUDA, operating system, or dependency release.

The CNN--Transformer required a neighboring local SleepBand-based package. Its source package is now included under `src/physioatom_moe`; no separate private workspace is required for imports. Rights and attribution for that implementation still require review before public distribution.

Original data paths and the private preprocessing modules for unrelated datasets are omitted. Known local path prefixes are normalized in copied scripts/protocols. Path hashes and input hashes are distinct: normalizing a protocol changes its file hash, but does not change the retained hashes of the original experimental inputs.

## Not certified by this release

- Clean-machine installation across all platforms or GPU builds.
- Regeneration of raw EEG preprocessing, exact cohort selection, source training, checkpoints, templates, or epoch predictions.
- Complete replay of main mechanistic/case-study figures.
- Participant anonymity or permission to redistribute record-level derived measurements.
- An open-source license, public hosting, or a guarantee against all possible re-identification.

Actual commands and results from packaging validation are recorded in `provenance/validation.json` and `provenance/validation/`.
