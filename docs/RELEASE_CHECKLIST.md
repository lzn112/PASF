# Before external publication

Completed locally:

- [x] Separate candidate directory; original code and manuscript untouched.
- [x] PASF-specific English/Chinese README and experiment map.
- [x] Separate archived-statistics replay from training/inference prerequisites.
- [x] Preserve original numeric CSVs and source hashes; record packaging changes.
- [x] Include local second-backbone dependency rather than rely on a sibling workspace.
- [x] Omit raw EEG, model weights, private manifests, logs and unrelated projects.
- [x] Add `.gitignore` and a file-integrity check.
- [x] Prepare an independent review snapshot without Git history; sanitize known author traces and figure metadata.
- [x] Relabel recording keys consistently and verify all other CSV cells are unchanged.

Needs author/external decisions; not silently completed:

- [ ] Resolve the main-table versus NTR PASF configuration discrepancy and review dependent prose.
- [ ] Update/audit the two CNN--Transformer PSDNorm cells whose current manuscript values match four seeds, not five.
- [ ] Review whether smoothing differences confound the component comparisons.
- [ ] Select the software license and confirm third-party redistribution rights.
- [ ] Review permissions and identifiability of recording-level derived CSVs.
- [ ] Decide how to supply exact manifests/cohort selection, source checkpoints and source artifacts.
- [ ] Validate data preprocessing and the full inference workflow from the supplied artifacts.
- [ ] Supply complete reproduction inputs/workflow for the main mechanism figures.
- [ ] Test installation on a clean external machine and record GPU/runtime requirements.
- [ ] Inspect the final hosted version as an unauthenticated visitor, including links and downloadable files.
- [ ] Add the actual public repository/archive URL and update manuscript reproducibility wording.

There is no remote configured by this packaging task. A local Git repository or ZIP is not a published code release. `provenance/validation.json` states precisely which checks were run; passing tests does not certify the unchecked items above.
