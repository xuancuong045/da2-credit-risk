"""Champion — Logistic/WOE 61 feature (notebook 06b), đóng gói theo định dạng bài nộp để chấm OOT.

    python predict.py --input <file.parquet> --output <file.csv>

Đầu vào: parquet cùng cấu trúc cột với features.parquet, không cần cột target, tuần bất kỳ.
Đầu ra: CSV case_id, score (xác suất vỡ nợ của Logistic).
Dùng nguyên models/champion_final_61.joblib (fit tuần 20–43, KHÔNG fit lại).
Tiền xử lý: apply_rules (R2–R4, phần cố định của R1) như khi tạo model_table.parquet, rồi WOE
theo bộ chia bin đã lưu (metric='woe', metric_missing='empirical'), giống hệt to_woe() ở notebook 06b.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import polars as pl

SUB = Path(__file__).resolve().parent
REPO = SUB.parents[1]
sys.path.insert(0, str(REPO))
from src.features.prepare import apply_rules   # noqa: E402

MODEL = REPO / 'models' / 'champion_final_61.joblib'
CHUNK = 250_000


def to_woe(df: pl.DataFrame, feats: list[str], binning: dict, kw: dict) -> np.ndarray:
    out = np.empty((df.height, len(feats)), dtype=np.float64)
    for j, c in enumerate(feats):
        s = df[c]
        x = s.to_numpy() if s.dtype == pl.String else s.cast(pl.Float64).to_numpy()
        out[:, j] = binning[c].transform(x, **kw)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()

    ch = joblib.load(MODEL)
    feats, binning, model = ch['feats'], ch['binning'], ch['model']
    kw = ch.get('woe_kwargs', {'metric': 'woe', 'metric_missing': 'empirical'})
    assert len(feats) == 61 and not any('sex_738L' in f or 'gender_992L' in f for f in feats)

    lf = apply_rules(pl.scan_parquet(a.input))
    missing = [c for c in feats if c not in lf.collect_schema().names()]
    if missing:
        raise SystemExit(f'Đầu vào thiếu {len(missing)} cột cần thiết, vd {missing[:5]}')
    lf = lf.select(['case_id'] + feats)
    n = lf.select(pl.len()).collect().item()

    ids, scores = [], []
    for off in range(0, n, CHUNK):
        part = lf.slice(off, CHUNK).collect()
        scores.append(model.predict_proba(to_woe(part, feats, binning, kw))[:, 1])
        ids.append(part['case_id'].to_numpy())
        print(f'{min(off + CHUNK, n):,} / {n:,} dòng', flush=True)

    out = pl.DataFrame({'case_id': np.concatenate(ids), 'score': np.concatenate(scores)})
    assert out.height == n and not out['score'].is_nan().any()
    out.write_csv(a.output)
    print(f'Ghi {a.output}: {n:,} dòng | Champion 61 feature (fit tuần {ch.get("train_weeks")})')


if __name__ == '__main__':
    main()
