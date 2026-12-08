"""Challenger-H — dự đoán xác suất vỡ nợ.

    python predict.py --input <file.parquet> --output <file.csv>                 # mô hình fit tuần 0–51 (mặc định, dùng cho OOT)
    python predict.py --input <file.parquet> --output <file.csv> --model valid   # mô hình fit tuần 0–39 (ES 40–43), khớp preds_valid.csv

Đầu vào: parquet cùng cấu trúc cột với features.parquet, không cần cột target, tuần bất kỳ.
Đầu ra: CSV case_id, score (trung bình xác suất của 5 seed).
Chỉ đọc artifacts/ và file đầu vào; không huấn luyện lại. Danh mục chưa gặp khi fit → NaN.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

SUB = Path(__file__).resolve().parent
REPO = SUB.parents[1]
sys.path.insert(0, str(REPO))
from src.features.prepare import apply_rules   # noqa: E402
from src.features import encode as E            # noqa: E402

ART = SUB / 'artifacts'
CHUNK = 250_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--model', choices=['final', 'valid'], default='final')
    a = ap.parse_args()

    feats = json.loads((ART / 'feats.json').read_text(encoding='utf-8'))
    cfg = json.loads((ART / 'config.json').read_text(encoding='utf-8'))
    enc = E.load_encoder(ART / a.model / 'encoder.json')
    assert enc['feats_in'] == feats
    models = [lgb.Booster(model_file=str(ART / a.model / f'lgb_s{s}.txt')) for s in cfg['seeds']]

    lf = apply_rules(pl.scan_parquet(a.input))
    missing = [c for c in feats if c not in lf.collect_schema().names()]
    if missing:
        raise SystemExit(f'Đầu vào thiếu {len(missing)} cột cần thiết, vd {missing[:5]}')
    # Cột danh mục luôn ép về String (an toàn khi một cột toàn null bị đọc thành kiểu Null)
    str_cols = set(enc['cat_cols']) | set(enc['hc_cols'])
    lf = lf.select(['case_id'] + [pl.col(c).cast(pl.String) if c in str_cols else pl.col(c) for c in feats])
    n = lf.select(pl.len()).collect().item()

    ids, scores = [], []
    for off in range(0, n, CHUNK):
        part = lf.slice(off, CHUNK).collect()
        X = E.transform(part, enc)
        scores.append(np.mean([m.predict(X) for m in models], axis=0))
        ids.append(part['case_id'].to_numpy())
        print(f'{min(off + CHUNK, n):,} / {n:,} dòng', flush=True)

    out = pl.DataFrame({'case_id': np.concatenate(ids), 'score': np.concatenate(scores)})
    assert out.height == n and not out['score'].is_nan().any()
    out.write_csv(a.output)
    print(f'Ghi {a.output}: {n:,} dòng | mô hình {a.model} ({len(models)} seed)')


if __name__ == '__main__':
    main()
