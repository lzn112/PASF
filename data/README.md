# Data contract; no real EEG is bundled

`manifest.example.csv` is a schema example only. Its one placeholder record does not exist and must never be included in an experiment.

The loader uses NPZ recordings with signal key `x`, label key `y`, 30-s epochs at 100 Hz, and one EEG channel. Labels are W=0, N1=1, N2=2, N3=3, REM=4; unknown/movement handling must follow the preprocessing protocol. See `src/tentsleep/data/npz.py` for supported shapes and loading behavior; a usual single-channel recording has `x` shaped `(epochs, 1, 3000)` and `y` shaped `(epochs,)`.

| Domain | Manuscript cohort | Channel |
|---|---:|---|
| HMC | 146 recordings | C4--M1 |
| ISRUC | 112 recordings | C4--A1/M1 |
| SHHS | 329 visit-1 recordings, AHI <5 | EEG(sec), C3--A2 |
| Sleep-EDF | 153 recordings | Fpz--Cz |

Obtain datasets and use their official access procedures; this release does not redistribute them. Subject and recording identifiers must be handled distinctly when multiple nights belong to one participant.

Historical preprocessing differs by dataset. HMC/ISRUC/SHHS used resampling to 100 Hz, zero-phase fourth-order 0.3--40 Hz Butterworth filtering and a 50 Hz notch (Q=30). Sleep-EDF used the documented MNE conversion, N3/N4 merging, movement/unknown exclusion and a 30-min Wake margin. Its historical saved units were `100 × volts`, so configurations apply `signal_scales.sleepedf: 10000.0` to obtain microvolts. Check units before applying that factor to newly converted files.

The exact cohort manifests and their participant grouping are not bundled. Reconstructing the cohort by count alone does not establish equivalence. The analysis archive's recording identifiers are derived research metadata and require a sharing/identifiability review before publication.
