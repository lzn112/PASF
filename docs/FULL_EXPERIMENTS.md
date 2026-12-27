# Full experiment prerequisites and entry points

These commands document the implementation, not a claim that the bundled files suffice for retraining. All paths below are relative to this repository. Use a prepared environment, install the local package, and read `--help` for each runner. Missing inputs should be supplied explicitly; do not replace missing measurements with synthetic data.

## 1. Data and manifests

See `data/README.md`. Obtain the four datasets under their applicable access terms and construct the exact benchmark cohort. Create these local manifests with paths resolving on your host:

```text
data/manifests/hmc_c4_like_all.csv
data/manifests/isruc_c4_like_all.csv
data/manifests/shhs_ahi_lt5_c4_like_all.csv
data/manifests/sleepedf_all.csv
```

The repository includes public-data conversion/inspection tools. Their availability is not proof they reproduce every historical preprocessing step. In particular, preserve the documented historical Sleep-EDF units and normalization; an already-microvolt file must not receive the historical ×10000 conversion again. Exact cohort manifests and input hashes are necessary to claim the original experiment was reproduced.

## 2. Source models

Training entry points for all five seeds:

```bash
python scripts/run_lodo4_full_multiseed.py --seeds 7 17 23 42 1337 --output-root runs/source_usleep --max-parallel 1
python scripts/run_cnn_transformer_lodo4_multiseed.py --seeds 7 17 23 42 1337 --output-root runs/source_cnn --max-parallel 1
```

Use `--dry-run` to inspect a job plan first. This verifies configuration/job planning, not data contents or checkpoint equivalence. The selected configuration specifies fold-dependent epoch counts, batch size, signal scaling and sequence strides. Do not infer these settings from an unrelated historical launcher.

Each completed source run should produce `best.ckpt` and `target_source_only_predictions.csv`. CUDA may be needed for practical runtime; no training runtime estimate has been benchmarked in this release.

## 3. Source spectral artifact

The artifact-fitting implementation is `run_stage_conditioned_spectral_pilot.py`. For example, after supplying the actual source checkpoint and manifests:

```bash
python scripts/run_stage_conditioned_spectral_pilot.py --checkpoint runs/source_usleep/seed42/hmc/best.ckpt --target-manifest data/manifests/hmc_c4_like_all.csv --artifact artifacts/hmc/stage_spectral_artifact.npz --output-dir output/artifact_pilot_hmc --seed 42 --max-source-records-per-manifest 32 --max-source-epochs-per-stage-record 24 --decomposition-iterations 3 --max-target-records 1
```

This runner also performs its historical target pilot; that pilot output is not final direct-residual PASF. Source manifests default to the checkpoint's source-training manifests, or may be supplied explicitly with repeated `--source-manifest`. Rebuilding source artifacts can alter results; compare their inputs and hashes before treating them as the original four artifacts.

## 4. Final direct-residual inference

The historical component runner evaluates all four variants and saves their metrics/predictions. The final manuscript method is its `no_smoothing` result:

```bash
python scripts/run_pasf_component_ablation_target.py --checkpoint runs/source_usleep/seed42/hmc/best.ckpt --artifact artifacts/hmc/stage_spectral_artifact.npz --target-manifest data/manifests/hmc_c4_like_all.csv --source-predictions runs/source_usleep/seed42/hmc/target_source_only_predictions.csv --output-dir output/direct_pasf_usleep_seed42_hmc --seed 42 --device cuda --batch-size 32
```

Use matching seed/backbone predictions and checkpoint, and the correct source-only artifact for each held-out domain. Target labels in predictions are for evaluation; curve estimation does not consult them. Repeat for the required seed/domain matrix. Do not use `run_pasf_shared_energy_multiseed.py` as the final direct-residual runner: its historical defaults explicitly retain smoothing.

## 5. Original oracle diagnostic

The preserved oracle runner requires a complete reference directory for each seed/backbone/domain containing:

- `metrics_overall.json` with valid checkpoint, artifact and target-manifest paths;
- `source_only_predictions.csv` and `corrected_predictions.csv`;
- `recording_diagnostics.csv` and `nuisance_curves.csv`;
- the referenced raw recording files, source checkpoint and artifact.

Reference roots are `runs/pasf_shared_energy_multiseed/` and `runs/cnn_transformer_pasf_shared_energy_multiseed/`. Those complete inference trees are deliberately not bundled. After preparing them, use:

```bash
python scripts/run_pasf_oracle_state.py --device cuda --seeds 42 --output-root output/oracle_inference
python scripts/analyze_pasf_oracle_reliability.py --oracle-root output/oracle_inference --output output/oracle_reanalysis
```

The original analysis path also expects paired-recording baseline CSVs in the original relative layout. For the bundled archive alone, use `--archive-input` or the quick-start wrapper instead. Per-job oracle protocols are generated by the runner and lock its input hashes; the original per-job protocols are not included in this candidate.

## 6. Baselines and other analyses

The selected runner dependency closure includes source training, TTA baselines, SF-UIDA ports, cross-channel evaluation and controlled analyses. Consult the experiment map for what was actually verified. A script being present does not establish that its historical default inputs are bundled or that all its configurations match the current manuscript.
