# EEGMMIDB data and subject splits

Loads PhysioNet EEG Motor Movement/Imagery Dataset runs 4, 8 and 12 (imagined left vs right fist). Source: https://physionet.org/content/eegmmidb/1.0.0/

## Setup and audit

Use Python 3 with MNE and NumPy installed. Obtain EDF files from PhysioNet and point the loader at their root directory. Files may be in subject subfolders; each SnnnRrr.edf must appear exactly once under the root.

Run: `python3 bci_loader.py /path/to/edf-root split10.json --report audit10.csv`. For the larger cohorts, substitute `split50.json`/`audit50.csv` or `split100.json`/`audit100.csv`.

The CSV records every subject/run, status, sample count and error. Failures are logged and the command exits 1 if any run fails. It checks 64 channels, 160 Hz, nonempty finite data and T1/T2 annotations; it does not silently replace missing subjects or files.

## Split policy

`split10.json`: train S001-S008 (8); test S009-S010 (2). `split50.json`: train S001-S008 and S011-S042 (40); test S009-S010 and S043-S050 (10). `split100.json`: train S001-S008, S011-S042 and S051-S090 (80); test S009-S010, S043-S050 and S091-S100 (20). These fixed, ordered, non-random splits are nested. All runs for a subject stay together. Document exclusions rather than moving subjects across splits.

Keep test subjects untouched until final evaluation. Fit learned preprocessing and model selection only on training subjects; use subject-grouped validation within training. The small, ordered holdout may not represent all 109 subjects.

## API and limitations

`read_manifest(path)` validates the lists and runs. `load_run(root, subject, run)` returns `(raw, path)` as an MNE Raw object with annotations; close the raw when finished. For these runs T1 is left-fist imagery, T2 is right-fist imagery and T0 is rest. Epoching, filtering, artifact handling and classification are not performed here.

Syntax and split integrity were checked locally. With MNE 1.13.2, S001R04 loaded (64 channels, 160 Hz, 20,000 samples, T0/T1/T2). A synthetic audit logged missing files and an invalid EDF. Audits for the 10-, 50-, and 100-subject splits are complete; this is not a complete data quality assessment.

Local audits (runs 4, 8, and 12):
- `audit10.csv` (S001-S010, 30 EDF files): 30 ok, 0 errors.
- `audit50.csv` (S001-S050, 150 EDF files): 150 ok, 0 errors.
- `audit100.csv` (S001-S100, 300 EDF files): 291 ok (97 subjects), 9 errors (3 subjects; exit code 1). Among the 291 ok runs, sample counts are 19,680 (220 runs), 19,840 (17 runs), or 20,000 (54 runs), i.e., ~123-125 s at 160 Hz.

All 9 errors in `audit100.csv` are `Unexpected EDF dimensions or sampling rate` for S088 (train), S092 (test), and S100 (test) across runs 4, 8, and 12. Header inspection showed those 9 files have 64 channels and T0/T1/T2 annotations, but are recorded at 128 Hz instead of 160 Hz (S088: 15,872 samples; S092: 15,872 samples; S100: 15,744 samples). Because `load_run` checks sampling rate before checking sample finiteness, finiteness was not verified for those 9 files. This is a PhysioNet source-data difference, not a corrupt download. Keep S088, S092, and S100 in their assigned splits and either explicitly exclude them (leaving 79 train / 18 test = 97 subjects at 160 Hz) or resample them from 128 Hz to 160 Hz during preprocessing.
