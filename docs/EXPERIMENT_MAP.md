# Manuscript-to-code and result map

This map distinguishes verified statistical replay from preserved but unexecuted experiment code. No historical row was silently renamed in the original CSVs.

| Manuscript item | Implementation / archive | Release coverage |
|---|---|---|
| Main BAcc table (`tab:main_results`) | TTA per-seed/domain CSVs; U-Sleep missing-baseline CSV; CNN PSDNorm/CMMN metric JSONs; CNN SF-UIDA `sc_v1` CSV; component archive `no_smoothing` | Recomputed by `reproduce_paper_tables.py`; 78/80 manuscript cells match; two PSDNorm discrepancies documented |
| Component table (`tab:ablation`) | `run_pasf_component_ablation_target.py`; two `*_pasf_component_ablation_multiseed` archives | Four rows per backbone recomputed; raw `pasf` is not the manuscript's final row |
| Main NTR table | Two `*normal_subject_negative_transfer/stable_negative_transfer_summary.csv` archives | Existing summary values retained; final direct-residual summary also retained for version audit. Recording-level NTR recomputation for the final estimator is not bundled |
| Oracle state appendix | `run_pasf_oracle_state.py`; `runs/pasf_oracle_reliability_20260830/` | Measurements and complete statistical replay included; inference requires omitted inputs |
| Gamma bins/correlations appendix | `analyze_pasf_oracle_reliability.py`, `plot_pasf_oracle_reliability.py` | Five-seed and recording-level CSVs, full replay, plots and comparison included |
| Mechanistic validation / spectral case study | `analyze_pasf_cross_stage_persistence.py`, `materialize_pasf_no_spline_mechanism_curves.py`, controlled-corruption scripts | Implementation retained; complete raw inputs, figure composition workflow and full replay not packaged or certified |
| Cross-channel analyses | `run_shared_energy_cross_channel_multiseed.py`, matching summary script/archive | Selected summaries and code retained; additional channel-specific data needed |
| Backbone training | `run_lodo4_full_multiseed.py`, `run_cnn_transformer_lodo4_multiseed.py`, `configs/` | Code/configuration included; no training rerun or checkpoint distribution |

The bundled core retains historical package names (`tentsleep`, `physioatom_moe`) to preserve imports and serialized model compatibility. File names containing `reliability` are historical; they do not redefine gamma as confidence.

The original source hashes are in `provenance/source_files.json`. Release hashes are separate because documentation, path normalization, package configuration, and the archive-input path were added during packaging. The original archive protocol's upstream input hashes remain intact even when their referenced input files are not bundled.
