"""Load and audit PhysioNet EEGMMIDB imagined left/right runs."""

from __future__ import annotations
import argparse, csv, json, logging
from pathlib import Path
RUNS = (4, 8, 12)

def read_manifest(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    train, test = data["train_subjects"], data["test_subjects"]
    subjects = train + test
    if not train or not test or any(type(s) is not int or not 1 <= s <= 109 for s in subjects):
        raise ValueError("Invalid subject list")
    if len(set(subjects)) != len(subjects) or data.get("runs") != list(RUNS):
        raise ValueError("Duplicate/overlapping subjects or incorrect runs")
    return data

def find_file(root, subject, run):
    if run not in RUNS:
        raise ValueError("Only imagined left/right runs 4, 8, 12 are supported")
    matches = sorted(Path(root).rglob(f"S{subject:03d}R{run:02d}.edf"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one S{subject:03d}R{run:02d}.edf; found {len(matches)}")
    return matches[0]

def load_run(root, subject, run):
    import mne
    import numpy as np
    path = find_file(root, subject, run)
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    if len(raw.ch_names) != 64 or raw.info["sfreq"] != 160 or raw.n_times <= 0:
        raw.close()
        raise ValueError("Unexpected EDF dimensions or sampling rate")
    if not {"T1", "T2"}.issubset(raw.annotations.description) or not np.isfinite(raw.get_data()).all():
        raw.close()
        raise ValueError("Missing T1/T2 annotations or non-finite samples")
    return raw, path

def audit(root, manifest, report):
    rows = []
    for group in ("train", "test"):
        for subject in manifest[f"{group}_subjects"]:
            for run in RUNS:
                try:
                    raw, path = load_run(root, subject, run)
                    rows.append({"split": group, "subject": subject, "run": run, "path": str(path), "status": "ok", "samples": raw.n_times, "error": ""})
                    raw.close()
                except Exception as exc:
                    logging.warning("S%03d R%02d: %s", subject, run, exc)
                    rows.append({"split": group, "subject": subject, "run": run, "path": "", "status": "error", "samples": "", "error": str(exc)})
    with Path(report).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["split", "subject", "run", "path", "status", "samples", "error"])
        writer.writeheader()
        writer.writerows(rows)
    return all(row["status"] == "ok" for row in rows)
def main():
    parser = argparse.ArgumentParser(description="Audit EEGMMIDB imagined left/right runs")
    parser.add_argument("root", help="Directory containing EDF files")
    parser.add_argument("manifest", help="JSON subject split manifest")
    parser.add_argument("--report", default="audit.csv", help="Output CSV report")
    args = parser.parse_args()
    try:
        import mne
        import numpy
    except ImportError as exc:
        parser.error(f"Missing dependency: {exc}. Install mne and numpy first.")
    manifest = read_manifest(args.manifest)
    ok = audit(args.root, manifest, args.report)
    print(f"Audit written to {args.report}")
    return 0 if ok else 1
if __name__ == "__main__":
    raise SystemExit(main())