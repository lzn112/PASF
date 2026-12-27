# Anonymous review snapshot

This snapshot contains the PASF implementation, selected archived observations,
statistical replay scripts, implementation tests, and the manuscript overview
figure. The main PASF configuration is the direct-residual **`no_smoothing`**
variant. Historical smoothed diagnostics are explicitly identified; anonymization
does not reconcile the scientific discrepancies recorded in [AUDIT.md](AUDIT.md).

## Changes made for review

- This directory was assembled from an explicit file list. No Git history,
  remotes, author account configuration, raw EEG, model weights, private cohort
  manifests, installation transcripts, or original manuscript are included.
- Known personal workspace paths and environment labels were removed.
- Three recording-level CSVs use consistent keys `recording_0001` through
  `recording_0740`. A key identifies a recording, not a verified participant.
  The mapping is shared across backbones and seeds. Original identifiers and
  the reverse mapping are not included. Non-statistical job fingerprint strings
  are replaced with review-local labels.
- All other CSV cells, row counts, and row order are preserved. No measured
  values, seeds, eligibility decisions, or statistical settings were changed.
- The overview figure is the manuscript figure, not a redraw. PDF authoring
  metadata, annotations, links, and embedded-file containers were removed.
  Page geometry and rendered pixels were checked against the original. Its PNG
  preview was regenerated from the sanitized PDF.
- Third-party code attributions and license notices are preserved. Names in
  those notices credit upstream software; removing them would lose attribution.

## Reproducibility and provenance

After installing the documented dependencies, run from this directory:

```bash
python scripts/verify_release.py
python scripts/reproduce_paper_tables.py
python scripts/reproduce_archived_results.py --plots
python -m pytest -q
```

`provenance/release_files.json` hashes the files in this review snapshot, excluding
the manifest itself. Original input hashes retained in experiment protocols
describe the historical experiment inputs, not the relabeled review CSVs.
`provenance/source_files.json` distinguishes upstream, local release, and review
hashes. Identifier changes do not claim to reproduce inaccessible raw data.

Archive replay reconstructs nine CSVs and four diagnostic plots from the bundled
observations. It does not rerun training or model inference. The main-table check
reports two known PSDNorm differences, while `--strict-manuscript` intentionally
returns a nonzero status for those differences. Full experiment inputs and the
remaining scientific limitations are documented in [FULL_EXPERIMENTS.md](FULL_EXPERIMENTS.md)
and [AUDIT.md](AUDIT.md).

## Limits of this preparation

Removing author traces and relabeling recordings are distinct operations.
Recording-level measurements may remain linkable to source datasets; replacing
identifiers does not establish participant anonymity or redistribution rights.
The authors must confirm permission before uploading derived measurements.
This review snapshot does not grant a project-wide open-source license.

The local audit covers the included files and known identifiers. It cannot
guarantee that the research content is unrecognizable, or that a hosting service,
account, external links, or future edits will remain anonymous. No reviewer
tracking code has been added. Any hosted version needs a separate inspection as
an unauthenticated visitor. Public links are accessible beyond the review panel.
