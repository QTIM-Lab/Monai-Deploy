"""MAP output vs Scott's own predictions on the same DICOMs (his compare_predictions.py, our side).

    python maps/abnormal_cfp_od/tools/check_parity.py IMAGES_DIR OUTPUT_DIR SPLIT_CSV PREDICTIONS_CSV [...more pairs]

IMAGES_DIR      the DICOM tree the MAP was run on (his input_dicoms_seed42/images)
OUTPUT_DIR      the MAP's /var/holoscan/output
SPLIT_CSV       his test.csv / val.csv (image_filename relative to IMAGES_DIR, in prediction order)
PREDICTIONS_CSV his predictions_test.csv / predictions_val.csv (y_pred, p_1, same row order)

Pass = every output linked (map_ops.verify_outputs), every listed image got exactly one SR, same
class, and |p_1 - ours| <= 1e-4 (the SR rounds to 4 places). Prints aggregates only, no patient IDs.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the MAP folder, holding map_ops/
from map_ops.verify_outputs import verify  # noqa: E402

TOL = 1e-4


def main() -> int:
    if len(sys.argv) < 5 or len(sys.argv) % 2 == 0:
        print(__doc__, file=sys.stderr)
        return 2
    images, output = Path(sys.argv[1]), Path(sys.argv[2])

    report = verify(images, output)
    failures = [f"link: {v}" for v in report["violations"]]
    ours, count = {}, Counter()
    for entry in report["outputs"]:
        values = dict(v.split(" = ", 1) for v in entry.get("values", []) if " = " in v)
        prob = float(values["Probability"])
        p1 = prob if values.get("Optic disc appearance") == "Abnormal" else 1.0 - prob
        for sop in entry.get("references", []):
            count[sop] += 1
            ours[sop] = (int(values.get("Optic disc appearance") == "Abnormal"), p1)

    for split_csv, pred_csv in zip(sys.argv[3::2], sys.argv[4::2]):
        rows = list(csv.DictReader(open(split_csv)))
        preds = list(csv.DictReader(open(pred_csv)))
        if len(rows) != len(preds):
            failures.append(f"{split_csv}: {len(rows)} rows vs {len(preds)} predictions")
            continue
        n = agree = missing = same_class = 0
        worst = 0.0
        for row, pred in zip(rows, preds):
            sop = pydicom.dcmread(images / row["image_filename"], stop_before_pixels=True).SOPInstanceUID
            n += 1
            if count[sop] != 1:
                missing += 1
                failures.append(f"{Path(split_csv).name} row {pred['index']}: {count[sop]} SRs")
                continue
            cls, p1 = ours[sop]
            diff = abs(p1 - float(pred["p_1"]))
            worst = max(worst, diff)
            same_class += cls == int(pred["y_pred"])
            if cls == int(pred["y_pred"]) and diff <= TOL:
                agree += 1
            else:
                failures.append(f"{Path(split_csv).name} row {pred['index']}: ours ({cls}, {p1:.4f}) vs his ({pred['y_pred']}, {float(pred['p_1']):.4f})")
        print(f"{Path(split_csv).name}: class {same_class}/{n}, class and p_1 within {TOL} {agree}/{n}, {missing} without exactly one SR, max |dp_1| = {worst:.2e}")

    print(f"{len(report['outputs'])} SRs, all linked: {not report['violations']}")
    for failure in failures[:20]:
        print(f"  FAIL {failure}")
    print("PASS" if not failures else f"FAIL ({len(failures)})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
