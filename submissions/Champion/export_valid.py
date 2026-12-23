"""Xuất preds_valid.csv của Champion từ reports/champion_valid_preds.parquet (dự đoán lưu ở notebook 06b).

    python submissions/Champion/export_valid.py

Dùng để auto_checks so predict.py với dự đoán gốc trên Valid: Spearman phải ≈ 1, sai khác ≈ 0.
"""
from pathlib import Path

import polars as pl

SUB = Path(__file__).resolve().parent
src = SUB.parents[1] / 'reports' / 'champion_valid_preds.parquet'
df = pl.read_parquet(src).select('case_id', pl.col('pred_champion').alias('score'))
df.write_csv(SUB / 'preds_valid.csv')
print(f'Ghi {SUB / "preds_valid.csv"}: {df.height:,} dòng (từ {src.name})')
