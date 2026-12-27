"""Recompute all nine oracle/gamma summary CSVs and compare against the archive."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "runs/pasf_oracle_reliability_20260830"
TABLES = ["reliability_by_recording.csv", "gamma_bins.csv", "gamma_bins_by_seed.csv",
          "gamma_correlations.csv", "gamma_correlations_by_seed.csv", "oracle_summary.csv",
          "oracle_support.csv", "reliability_by_seed_recording.csv", "oracle_by_seed_recording.csv"]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/reproduced_oracle")
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    subprocess.run([sys.executable, str(ROOT/'scripts/verify_release.py')], check=True)
    subprocess.run([sys.executable, str(ROOT/'scripts/analyze_pasf_oracle_reliability.py'),
                    '--archive-input', str(ARCHIVE), '--output', str(output),
                    '--bootstrap', '10000', '--permutations', '20000'], check=True)
    checked = []
    for name in TABLES:
        expected = pd.read_csv(ARCHIVE/name, dtype={"subject_id":str, "recording_id":str})
        actual = pd.read_csv(output/name, dtype={"subject_id":str, "recording_id":str})
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False,
                                      rtol=1e-10, atol=1e-12)
        checked.append({"file":name, "rows":len(actual), "status":"matched"})
    if args.plots:
        subprocess.run([sys.executable, str(ROOT/'scripts/plot_pasf_oracle_reliability.py'),
                        '--data', str(output), '--output', str(output/'figures')], check=True)
    (output/'verification.json').write_text(json.dumps({"status":"passed", "tables":checked,
        "rtol":1e-10, "atol":1e-12, "inference_rerun":False},indent=2)+'\n',encoding='utf-8')
    print(f"PASS: {len(checked)} CSVs reproduced from archived measurements; no model inference rerun.")

if __name__ == '__main__':
    main()
