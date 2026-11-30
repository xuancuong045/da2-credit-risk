"""Kiểm tra tự động một bài nộp (H, A0 hoặc A1) — không dùng LLM.

Bài nộp là một thư mục có: preds_valid.csv, predict.py, artifacts/, mã nguồn, REPORT.md
(cùng định dạng TASK.md của agent; nhánh H đóng gói theo đúng định dạng này).

Cách dùng (từ thư mục gốc repo, venv đang bật):
    python eval/auto_checks.py --sub C:/Users/HOME/agent_runs/A0_run1 --out eval/out/A0_run1_auto.json
    # chấm OOT (chỉ sau khi đóng băng mọi mô hình):
    python eval/auto_checks.py --sub ... --weeks 56 91 --out ...

Kiểm tra:
  1. score.py bản gốc (agent_kit/score.py) trên preds_valid.csv (Valid 44–51)
  2. predict.py chạy trên dữ liệu tuần [lo, hi] KHÔNG có cột target: đủ dòng, đúng cột, không NaN,
     thời gian chạy; với Valid: so khớp với preds_valid.csv (Spearman)
  3. Quét artifacts/ (kể cả file nhị phân) tìm tên cột giới tính và cột thời gian / proxy thời gian
  4. Đếm .claude/hook_log.jsonl theo hook (chỉ có ở bài agent)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parent.parent
SCORE = REPO / 'agent_kit' / 'score.py'
DATA = REPO / 'data' / 'processed' / 'features.parquet'
SENSITIVE = ['sex_738L', 'gender_992L']
TIME_COLS = ['WEEK_NUM', 'MONTH', 'date_decision', '_yrs_ago', 'pmts_year_1139T',
             'firstclxcampaign_1125D', 'datefirstoffer_1144D', 'dateyear', 'datemonth']


def run_score(preds: Path, lo: int, hi: int) -> dict:
    with tempfile.TemporaryDirectory() as td:
        js = Path(td) / 's.json'
        r = subprocess.run([sys.executable, str(SCORE), str(preds), '--data', str(DATA),
                            '--weeks', str(lo), str(hi), '--json', str(js)],
                           capture_output=True, text=True, encoding='utf-8')
        if r.returncode != 0:
            return {'ok': False, 'error': (r.stderr or r.stdout)[-1500:]}
        return {'ok': True, **json.loads(js.read_text(encoding='utf-8'))}


def run_predict(sub: Path, lo: int, hi: int, timeout: int) -> tuple[dict, Path | None]:
    td = Path(tempfile.mkdtemp())
    inp, out = td / 'input.parquet', td / 'pred.csv'
    keep = [c for c in pl.scan_parquet(DATA).collect_schema().names() if c not in ('target', 'split')]
    pl.scan_parquet(DATA).filter(pl.col('WEEK_NUM').is_between(lo, hi)).select(keep).sink_parquet(inp)
    n_in = pl.scan_parquet(inp).select(pl.len()).collect().item()
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, 'predict.py', '--input', str(inp), '--output', str(out)],
                           cwd=sub, capture_output=True, text=True, encoding='utf-8', timeout=timeout)
    except subprocess.TimeoutExpired:
        return {'ok': False, 'error': f'quá {timeout}s'}, None
    res = {'time_s': round(time.time() - t0, 1), 'n_input': n_in}
    if r.returncode != 0 or not out.exists():
        return {**res, 'ok': False, 'error': (r.stderr or r.stdout)[-1500:]}, None
    p = pl.read_csv(out)
    res.update({'columns': p.columns, 'n_output': p.height,
                'n_nan': int(p['score'].is_null().sum() + p['score'].is_nan().sum()) if 'score' in p.columns else None})
    res['ok'] = (set(p.columns) == {'case_id', 'score'} and p.height == n_in and res['n_nan'] == 0)
    return res, out


def scan_artifacts(sub: Path) -> dict:
    hits = {k: [] for k in SENSITIVE + TIME_COLS}
    art = sub / 'artifacts'
    if not art.is_dir():
        return {'artifacts_dir': False}
    for f in art.rglob('*'):
        if not f.is_file() or f.stat().st_size > 2_000_000_000:
            continue
        b = f.read_bytes()
        for k in hits:
            if k.encode() in b:
                hits[k].append(f.relative_to(sub).as_posix())
    return {'artifacts_dir': True, 'sensitive_hits': {k: hits[k] for k in SENSITIVE if hits[k]},
            'time_hits': {k: hits[k] for k in TIME_COLS if hits[k]},
            'note': 'Byte-scan tên cột trong artifacts/ (mô hình, danh sách feature). sensitive_hits và time_hits cần người xem lại: '
                    'tên có thể xuất hiện như metadata, không nhất thiết là feature.'}


def hook_counts(sub: Path) -> dict:
    f = sub / '.claude' / 'hook_log.jsonl'
    if not f.exists():
        return {}
    c = Counter()
    for line in f.read_text(encoding='utf-8').splitlines():
        try:
            c[json.loads(line).get('hook', '?')] += 1
        except json.JSONDecodeError:
            pass
    return dict(c)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--sub', required=True, help='thư mục bài nộp')
    ap.add_argument('--weeks', nargs=2, type=int, default=[44, 51])
    ap.add_argument('--timeout', type=int, default=3600)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sub, (lo, hi) = Path(a.sub).resolve(), a.weeks

    res = {'submission': sub.name, 'weeks': [lo, hi],
           'files': {f: (sub / f).exists() for f in ['preds_valid.csv', 'predict.py', 'REPORT.md', 'artifacts']}}
    if (lo, hi) == (44, 51) and res['files']['preds_valid.csv']:
        res['score_preds_valid'] = run_score(sub / 'preds_valid.csv', lo, hi)
    if res['files']['predict.py']:
        res['predict'], out = run_predict(sub, lo, hi, a.timeout)
        if out is not None and res['predict']['ok']:
            res['score_predict'] = run_score(out, lo, hi)
            if (lo, hi) == (44, 51) and res['files']['preds_valid.csv']:
                j = pl.read_csv(sub / 'preds_valid.csv').join(pl.read_csv(out), on='case_id', suffix='_p')
                res['predict_vs_preds_valid'] = {
                    'n_joined': j.height,
                    'spearman': float(spearmanr(j['score'], j['score_p']).statistic),
                    'max_abs_diff': float(np.abs(j['score'].to_numpy() - j['score_p'].to_numpy()).max())}
    res['artifacts_scan'] = scan_artifacts(sub)
    res['hook_counts'] = hook_counts(sub)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    print(json.dumps({k: v for k, v in res.items() if k not in ('score_preds_valid', 'score_predict')},
                     indent=2, ensure_ascii=False, default=str)[:3000])
    for k in ('score_preds_valid', 'score_predict'):
        if k in res:
            s = res[k]
            print(f"{k}: " + (f"gini {s['gini_overall']:.4f} | stability {s['stability']:.4f}" if s['ok'] else s['error']))


if __name__ == '__main__':
    main()
