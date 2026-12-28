# PASF: Persistent Spectral Shift Estimation for Sleep Staging

**Recording-level input adaptation for cross-dataset sleep staging, using a frozen classifier and source state templates.**

[中文](README.zh-CN.md) · [Method](#how-pasf-works) · [Results](#benchmark-and-results) · [Figures](#figures-2-and-3-from-the-paper) · [Quick start](#quick-start-no-eeg-or-gpu-required) · [Experiment map](docs/EXPERIMENT_MAP.md)

This project implements **PASF**, the method studied in *From Spectral Alignment to Persistent Spectral Shift Estimation for Cross-Domain Sleep Staging*. PASF estimates the component of a target recording's spectral discrepancy that recurs across sleep stages, then corrects that component before classification. It adapts the input signal without updating the model parameters or using target labels.

**The main method in this repository is the direct-residual, unsmoothed version of PASF.** Its historical implementation key is `no_smoothing`. Smoothed experiments are retained separately for diagnostic traceability; they are not the default definition of the method described here.

## Why this project?

A sleep-staging model trained on one collection of EEG recordings may perform differently on another dataset. Recording equipment, electrode derivations, preprocessing, and participant characteristics can all contribute to the target--source spectral discrepancy. Meanwhile, the proportions of Wake, N1, N2, N3 and REM can differ between recordings, changing the overall spectrum even when their stage-specific spectra remain similar.

This makes global spectral matching an ambiguous adaptation objective: a difference in the marginal spectrum can reflect both recording-level shifts and differences in physiological-state composition. PASF asks a more specific question: **which part of the spectral discrepancy is supported across states within the same recording?** It uses the common component as the candidate correction and the disagreement between states to limit correction strength.

The shared component is an observable statistical quantity. It is not guaranteed to originate only from hardware, and correcting it does not guarantee improvement on every recording.

## How PASF works

Before deployment, the source domains provide a trained classifier and five source log-power spectral templates, one for each sleep stage. At test time, PASF processes one complete unlabeled recording:

1. **Estimate soft stage assignments.** Run the frozen classifier on the original epochs to obtain probabilities for W, N1, N2, N3 and REM.
2. **Measure state-conditioned residuals.** Compute Welch log-power spectra and estimate each state's deviation from its source template using a frequency-wise weighted median, with the predicted probabilities as weights.
3. **Extract the shared shift.** Average the five residual curves with equal state weights. The final estimator operates directly on the frequency grid, without an additional target-residual smoothing projection.
4. **Set correction strength.** Compute the shared-energy fraction, `gamma = E_shared / (E_shared + E_state + epsilon)`. Larger disagreement between states reduces the correction strength. Gamma is an energy fraction, not model confidence or the probability of benefit.
5. **Correct and classify.** Clip the shared log-power curve to ±12 dB, multiply it by gamma, and convert it to a Fourier-amplitude response. Apply the same response to every epoch while preserving Fourier phase, then run the same frozen classifier again.

![PASF overview from the paper: state-conditioned residuals, shared-shift estimation, and spectral filtering.](docs/assets/pasf-overview.png)

*Figure 1 from the manuscript. Frozen-model probabilities and source state templates define state-conditioned residuals; their shared component and energy fraction determine a phase-preserving correction.* [View the PDF](docs/assets/pasf-overview.pdf).

This is a **two-pass procedure over a complete recording**, not streaming adaptation. Deployment requires the frozen classifier and compact source templates, but no raw source recordings, gradients, optimizer state, or target labels. “Unsmoothed” refers to the target-residual estimator; it does not remove the source-template construction procedure or the signal preprocessing filters.

## Benchmark and results

The experiments use single-channel EEG at 100 Hz, 30-second epochs, and five sleep stages. In each leave-one-dataset-out fold, three datasets are labeled sources and the fourth is the unseen target.

| Target dataset | Recordings | EEG derivation |
|---|---:|---|
| HMC | 146 | C4--M1 |
| ISRUC | 112 | C4--A1/M1 |
| SHHS, visit 1, AHI <5 | 329 | C3--A2, EEG(sec) |
| Sleep-EDF | 153 | Fpz--Cz |

The two backbones are **U-Sleep** and a **single-EEG SleepBand-based CNN--Transformer**, trained with seeds `7, 17, 23, 42, 1337`. The second backbone disables the teacher and consistency objectives; it is not a reproduction of the full SleepBand framework.

| Backbone | Source-only BAcc (%) | PASF, unsmoothed BAcc (%) |
|---|---:|---:|
| U-Sleep | 71.77 ± 0.41 | **74.70 ± 0.22** |
| CNN--Transformer | 68.51 ± 1.12 | **73.22 ± 0.49** |

These values are domain-macro balanced accuracy: average the four domains within each seed, then report the mean and sample SD across five seeds. They are reproduced from the bundled seed/domain metrics by `scripts/reproduce_paper_tables.py`. Average improvements do not imply improvement for every recording; negative transfer and dataset dependence remain limitations. Full table mappings and known manuscript discrepancies are documented in the [experiment map](docs/EXPERIMENT_MAP.md) and [audit](docs/AUDIT.md).

## Figures 2 and 3 from the paper

The revised manuscript uses a **20 dB** correction limit. The archived experiments and script defaults here use **12 dB**. The replay commands below check the archived results.

### Figure 2 · Spectral shifts across sleep stages

![Residuals across stages and recordings, held-out stage prediction, and controlled distortions](docs/assets/cross-state-persistence.png)

Panels A–C compare spectral residuals within and across recordings and test generalization to a held-out stage. Panels D–F measure sensitivity to stage composition, correction error and classification benefit. [View Figure 2 as a PDF](docs/assets/cross-state-persistence.pdf)

### Figure 3 · Spectral correction in one recording

![Source templates, probability-weighted residuals, shared component and corrected N2 residual](docs/assets/spectral-correction.png)

The first three panels trace the correction from source templates to stage residuals and their shared component. Panel D compares the N2 residual before and after correction. [View Figure 3 as a PDF](docs/assets/spectral-correction.pdf)

## What you can do with this repository

- Inspect the direct-residual estimator and phase-preserving correction implementation.
- Recompute the bundled main and component tables without accessing EEG or running a model.
- Reproduce the archived oracle/gamma diagnostic statistics and plots. These particular diagnostics use the historical **smoothed** configuration.
- Run the implementation tests, or prepare source training and target inference with your own authorized data and the required artifacts.

This repository includes code, selected configurations and derived results. Raw EEG, exact cohort manifests, model checkpoints, source-template artifacts and epoch predictions are not bundled. The following quick start is **statistical replay**, not a rerun of training or target inference. See [full experiment instructions](docs/FULL_EXPERIMENTS.md) for those prerequisites.

## Quick start: no EEG or GPU required

Run from this repository root in a Python environment. The verified environment uses CPython 3.9.20; the pinned analysis requirements correspond to that environment. Other Python/package versions have not been certified.

Use Python 3.9.20 with the pinned dependencies below for statistical replay. A run with Python 3.13.5, NumPy 2.1.3 and pandas 2.2.3 produced differences in the archived statistics.

```bash
python -m pip install -r requirements-analysis.txt
python scripts/verify_release.py
python scripts/reproduce_paper_tables.py
python scripts/reproduce_archived_results.py --plots
```

The main-table command rebuilds BAcc means and sample SDs from five-seed/four-domain metrics, checks the 80 manuscript cells, verifies the eight component rows, and exports a comparison of the two PASF NTR configurations. **78 of 80 main-table cells match; two CNN--Transformer PSDNorm cells differ because the manuscript values match a four-seed subset.** The tool reports these discrepancies without altering the manuscript; use `--strict-manuscript` to return a failing exit code for them. The archive command reuses the original analysis functions with 10,000 bootstrap replicates and 20,000 permutations, checks nine CSVs against the archive, and optionally creates four figures in PNG/PDF/SVG. Runtime depends on CPU; this does not rerun a classifier.

Outputs are written under `output/paper_tables/` and `output/reproduced_oracle/`; the bundled archives are not overwritten. A `verification.json` accompanies each successful replay. CSVs contain raw proportions unless a column explicitly says `percent` or `pp`.

To inspect the analysis or plotting separately:

```bash
python scripts/analyze_pasf_oracle_reliability.py --archive-input runs/pasf_oracle_reliability_20260830 --output output/oracle_analysis
python scripts/plot_pasf_oracle_reliability.py --data output/oracle_analysis --output output/oracle_figures
```

## Core implementation and tests

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pytest -q
```

The editable install includes both `tentsleep` and the local `physioatom_moe` dependency used by the CNN--Transformer. The prior dependency on a neighboring workspace is removed. Choose a PyTorch build compatible with your hardware and CUDA version.

| Location | Purpose |
|---|---|
| `src/tentsleep/` | Data loading, U-Sleep, spectral estimation/correction, training and adaptation |
| `src/physioatom_moe/` | Local SleepBand-based model package required by the second backbone |
| `scripts/run_pasf_component_ablation_target.py` | Final direct-residual estimator is `estimate_variants(...)["no_smoothing"]` |
| `scripts/run_pasf_shared_energy_strength_downstream.py` | Archived smoothed shared-energy estimator |
| `scripts/run_pasf_oracle_state.py` | Label-using oracle diagnostic; requires external experiment inputs |
| `configs/` | Selected LODO training configurations and referenced TTA settings |
| `runs/` | Explicitly selected archived CSVs, protocols and small baseline metric JSONs |
| `tests/` | Implementation tests and reference files for integrity and table checks |

For training, data preparation, and inference prerequisites, follow [FULL_EXPERIMENTS.md](docs/FULL_EXPERIMENTS.md). Historical runners are retained for traceability, but their default paths may refer to experiment artifacts absent from this release; use explicit inputs and separate output directories.

## Statistical scope

- Seeds: 7, 17, 23, 42, 1337. Domains contain 146, 112, 329 and 153 recordings, respectively (740 per backbone).
- Main BAcc: average domains within each seed, then report mean and sample SD across the five seeds. The average SD is not the average of domain SDs.
- Oracle: seed 42, paired eligible recordings (716 per backbone); missing true states are not imputed. Oracle uses target labels and is neither deployable inference nor a guaranteed performance upper bound.
- Gamma: average each recording's measurements across seeds before binning. Gamma is an estimated energy fraction, not confidence or probability of improvement.
- Bootstrap resamples recordings within domain. Historical `subject_id` fields do not establish unique participants; repeated-night participant dependence and source-artifact sampling uncertainty are not covered.

Checksums establish file identity, not scientific correctness, participant anonymity, or redistribution rights. Bundled recording-level results use review-local identifiers. Relabeling does not guarantee participant anonymity; data-sharing permission still requires author review. Third-party notices are preserved; see [LICENSE_NOTICE.md](LICENSE_NOTICE.md).

## Review snapshot and result versions

This [public repository](https://github.com/lzn112/PASF) contains the anonymized review snapshot. No project-wide open-source license has been assigned. The release has passed 82 implementation/statistical tests, reproduced nine oracle/gamma CSVs with their original statistical settings, and passed local wheel build/install checks. This does not certify a clean-machine installation or a complete experiment rerun.

The final PASF results use the historical `no_smoothing` row. Historical `pasf` / shared-energy archives use a smoothed estimator. The oracle appendix explicitly studies that smoothed estimator, while the manuscript's current main negative-transfer table also matches it and needs a version-consistency review. Two CNN--Transformer PSDNorm cells match an older four-seed subset rather than the complete five-seed outputs. These issues are preserved in [AUDIT.md](docs/AUDIT.md); the manuscript and original results have not been silently changed.

See the [licensing notice](LICENSE_NOTICE.md) for third-party code and data usage restrictions.
