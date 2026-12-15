"""Kiểm tra kết quả PubMedBERT trước khi gửi Long.

Cách dùng:  python kiem_tra_ket_qua.py duong/dan/toi/new_results
Cần: pandas, scikit-learn.

Kiểm tra: đủ file, đúng cột, đủ số dòng, ID không trùng, phân bố nhãn gốc khớp tập test của nhóm,
nhãn dự đoán hợp lệ. Sau đó tính F1 đúng (micro trên các lớp dương, giống PRF1 của LinkBERT/BLURB)
cho từng seed và mean ± SD.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

SEEDS = [42, 43, 44, 45, 46]
COLS = ["example_id", "label_name", "prediction"]
# Phân bố nhãn gốc của tập test nhóm (đếm từ new_results/seed-42 và khớp với test của BioLinkBERT)
EXPECTED = {
    "chemprot": {"false": 12315, "CPR:4": 1655, "CPR:3": 663, "CPR:9": 642, "CPR:6": 292, "CPR:5": 178},
    "gad": {"1": 281, "0": 253},
    "ddi": {"false": 4737, "effect": 360, "mechanism": 302, "advise": 221, "int": 96},
}
NEG = {"chemprot": "false", "gad": "0", "ddi": "false"}
SEED42_KNOWN = {"chemprot": 77.56, "gad": 80.57, "ddi": 80.14}  # micro F1 đúng của new_results seed 42


def scores(t: pd.Series, p: pd.Series, neg: str) -> dict:
    pos = sorted(set(t) - {neg})
    tp = ((t == p) & (p != neg)).sum()
    P = tp / max((p != neg).sum(), 1)
    R = tp / max((t != neg).sum(), 1)
    return {
        "P": 100 * P, "R": 100 * R, "micro_F1": 200 * P * R / (P + R) if P + R else 0.0,
        "macro_F1_lop_duong": 100 * f1_score(t, p, labels=pos, average="macro", zero_division=0),
        "accuracy": 100 * (t == p).mean(),
    }


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    root = Path(sys.argv[1])
    errors, warnings, rows = [], [], []
    for ds, expected in EXPECTED.items():
        n_expected = sum(expected.values())
        for seed in SEEDS:
            f = root / ds / f"seed-{seed}" / "test_predictions.csv"
            if not f.exists():
                (warnings if seed == 42 else errors).append(f"Thiếu file: {f}")
                continue
            d = pd.read_csv(f, dtype=str, keep_default_na=False)
            if list(d.columns) != COLS:
                errors.append(f"{f}: cột là {list(d.columns)}, cần {COLS}")
                continue
            if len(d) != n_expected:
                errors.append(f"{f}: {len(d)} dòng, cần {n_expected}")
            if d.example_id.duplicated().any():
                errors.append(f"{f}: có {d.example_id.duplicated().sum()} example_id bị trùng")
            got = d.label_name.value_counts().to_dict()
            if got != expected:
                errors.append(f"{f}: phân bố nhãn gốc {got} khác tập test của nhóm {expected}")
            bad = set(d.prediction) - set(expected)
            if bad:
                errors.append(f"{f}: nhãn dự đoán lạ {sorted(bad)}")
                continue
            s = scores(d.label_name, d.prediction, NEG[ds])
            rows.append({"dataset": ds, "seed": seed, **{k: round(v, 2) for k, v in s.items()}})
            if seed == 42 and abs(s["micro_F1"] - SEED42_KNOWN[ds]) > 0.01:
                warnings.append(f"{ds} seed 42: micro F1 {s['micro_F1']:.2f} khác số đã gửi trước "
                                f"({SEED42_KNOWN[ds]}). Có phải đã chạy lại seed 42 với code khác?")

    if rows:
        t = pd.DataFrame(rows)
        pd.set_option("display.width", 160)
        print("F1 đúng (micro trên các lớp dương), tính từ test_predictions.csv:\n")
        print(t.to_string(index=False))
        print("\nMean ± SD theo dataset (các seed có mặt):")
        for ds, g in t.groupby("dataset", sort=False):
            if len(g) >= 2:
                print(f"  {ds:9s} n={len(g)}  micro F1 = {g.micro_F1.mean():.2f} ± {g.micro_F1.std(ddof=1):.2f}")
    for w in warnings:
        print("CẢNH BÁO:", w)
    for e in errors:
        print("LỖI:", e)
    print("\nKẾT QUẢ:", "ĐẠT" if not errors else f"CHƯA ĐẠT ({len(errors)} lỗi)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
