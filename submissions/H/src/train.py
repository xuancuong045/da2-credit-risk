"""Challenger-H — huấn luyện mô hình cuối theo notes/H_freeze_plan.md (chốt 08/12/2026 18:00).

Tái lập toàn bộ từ data/processed/features.parquet đến preds_valid.csv và artifacts/.

Cách chạy (từ thư mục gốc repo, venv đang bật):
    python submissions/H/src/train.py --stage valid     # 5 seed, fit 0–39, ES 40–43 → preds_valid.csv, artifacts/valid/
    python submissions/H/src/train.py --stage final     # 5 seed, fit lại 0–51 → artifacts/final/  (cần chạy valid trước)
    python submissions/H/src/train.py --stage all       # cả hai

Quy trình (không đổi so với opt7_v2, notebook 08):
  1. Tiền xử lý: apply_rules (R2, R3, R4, phần cố định của R1) + loại danh sách R1 (reports/prepare_drop_r1.json)
     → 638 feature (bỏ META và 2 cột giới tính AUDIT_COLS).
  2. Mã hóa R8 (src/features/encode.py): 7 cột nhiều danh mục → tỷ lệ danh mục; cột String khác → mã số
     nguyên (categorical LightGBM). Encoder fit trên đúng cửa sổ huấn luyện.
  3. LightGBM, tham số nền LGB_PARAMS + opt7 (trial 7 Optuna). 5 seed; mỗi seed s đặt
     seed = bagging_seed = feature_fraction_seed = extra_seed = s; data_random_seed cố định 42.
  4. valid: fit 0–39, early stopping 40–43 (patience 200, tối đa 5000 vòng); dự đoán 44–51 = trung bình 5 seed.
     final: fit 0–51, không early stopping; n_iter_s = round(best_iter_s × N_0_51 / N_0_39).
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

SUB = Path(__file__).resolve().parents[1]          # submissions/H
REPO = SUB.parents[1]                              # thư mục gốc repo
sys.path.insert(0, str(REPO))
from src.features.prepare import META, AUDIT_COLS, apply_rules   # noqa: E402
from src.features import encode as E                              # noqa: E402

DATA = REPO / 'data' / 'processed' / 'features.parquet'
R1_JSON = REPO / 'reports' / 'prepare_drop_r1.json'
OPT_JSON = REPO / 'reports' / 'optuna_lgb08_best.json'
ART, LOGS = SUB / 'artifacts', SUB / 'logs'

WK = 'WEEK_NUM'
FIT_WEEKS, ES_WEEKS, VALID_WEEKS, FINAL_WEEKS = (0, 39), (40, 43), (44, 51), (0, 51)
SEEDS = [42, 43, 44, 45, 46]
NUM_BOOST_ROUND, EARLY_STOPPING = 5000, 200
N_FEATS = 638
LGB_PARAMS = {
    'objective': 'binary', 'metric': 'auc', 'learning_rate': 0.05, 'num_leaves': 63,
    'min_child_samples': 200, 'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 1,
    'lambda_l2': 10.0, 'deterministic': True, 'force_row_wise': True, 'num_threads': 11, 'verbosity': -1,
}
OPT7 = {
    'num_leaves': 22, 'min_child_samples': 1332, 'feature_fraction': 0.2596405149438167,
    'bagging_fraction': 0.9934434683002586, 'lambda_l1': 7.264803074826735,
    'lambda_l2': 0.009853225172032555, 'min_gain_to_split': 0.005522117123602399,
    'path_smooth': 40.77307142274171, 'cat_smooth': 25.92475660475159, 'extra_trees': True,
}
DATA_SEED = 42


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def git_commit() -> str:
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return ''


def feature_list() -> list[str]:
    """638 feature theo đúng thứ tự cột của model_table.parquet (apply_rules rồi bỏ R1)."""
    r1 = json.loads(R1_JSON.read_text(encoding='utf-8'))
    drop_r1 = set().union(*map(set, r1.values()))
    names = apply_rules(pl.scan_parquet(DATA)).collect_schema().names()
    feats = [c for c in names if c not in set(META) | set(AUDIT_COLS) | drop_r1]
    assert len(feats) == N_FEATS, len(feats)
    assert not set(feats) & set(AUDIT_COLS)
    return feats


def load(weeks: tuple[int, int], feats: list[str]) -> pl.DataFrame:
    lf = apply_rules(pl.scan_parquet(DATA)).filter(pl.col(WK).is_between(*weeks))
    return lf.select(['case_id', WK, 'target'] + feats).collect(engine='streaming')


def params_for(seed: int) -> dict:
    return {**LGB_PARAMS, **OPT7, 'seed': seed, 'bagging_seed': seed, 'feature_fraction_seed': seed,
            'extra_seed': seed, 'data_random_seed': DATA_SEED}


def gini(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(2 * roc_auc_score(y, p) - 1)


def stage_valid(feats: list[str]) -> dict:
    t_all = time.time()
    df = load((FIT_WEEKS[0], VALID_WEEKS[1]), feats)
    str_feats = [c for c in feats if df.schema[c] == pl.String]
    fit_df = df.filter(pl.col(WK).is_between(*FIT_WEEKS))
    enc = E.fit_encoder(fit_df.select(str_feats), feats)
    enc['n_train'] = fit_df.height
    n_fit = fit_df.height
    del fit_df

    def part(lo, hi):
        p = df.filter(pl.col(WK).is_between(lo, hi))
        return E.transform(p, enc), p['target'].to_numpy().astype(np.int8), p['case_id'].to_numpy()

    X_fit, y_fit, _ = part(*FIT_WEEKS)
    X_es, y_es, _ = part(*ES_WEEKS)
    X_val, _, id_val = part(*VALID_WEEKS)
    del df; gc.collect()
    names, cats = enc['out_feats'], enc['cat_cols']
    log(f'valid | fit {X_fit.shape} | es {X_es.shape} | valid {X_val.shape} | cat {len(cats)} | hc {len(enc["hc_cols"])}')

    (ART / 'valid').mkdir(parents=True, exist_ok=True)
    E.save_encoder(enc, ART / 'valid' / 'encoder.json')
    dtr = lgb.Dataset(X_fit, label=y_fit, feature_name=names, categorical_feature=cats,
                      params={'data_random_seed': DATA_SEED, 'verbosity': -1}, free_raw_data=False)
    des = lgb.Dataset(X_es, label=y_es, reference=dtr, free_raw_data=False)

    out, preds = {'n_fit': n_fit, 'seeds': {}}, []
    for s in SEEDS:
        t0 = time.time()
        b = lgb.train(params_for(s), dtr, num_boost_round=NUM_BOOST_ROUND, valid_sets=[des], valid_names=['es'],
                      callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)])
        bi = int(b.best_iteration)
        b.save_model(str(ART / 'valid' / f'lgb_s{s}.txt'), num_iteration=bi)
        preds.append(b.predict(X_val, num_iteration=bi))
        out['seeds'][s] = {'best_iter': bi, 'gini_fit': gini(y_fit, b.predict(X_fit, num_iteration=bi)),
                           'gini_es': gini(y_es, b.predict(X_es, num_iteration=bi)), 'time_s': round(time.time() - t0, 1)}
        log(f'valid | seed {s} | iter {bi} | gini fit {out["seeds"][s]["gini_fit"]:.4f} | '
            f'gini es {out["seeds"][s]["gini_es"]:.4f} | {out["seeds"][s]["time_s"]:.0f}s')
        del b; gc.collect()

    p_ens = np.mean(preds, axis=0)
    pl.DataFrame({'case_id': id_val, 'score': p_ens}).write_csv(SUB / 'preds_valid.csv')
    out['time_s'] = round(time.time() - t_all, 1)
    log(f'valid | ghi preds_valid.csv ({len(id_val):,} dòng) | {out["time_s"] / 60:.1f} phút')
    return out


def stage_final(feats: list[str], valid_log: dict) -> dict:
    t_all = time.time()
    df = load(FINAL_WEEKS, feats)
    str_feats = [c for c in feats if df.schema[c] == pl.String]
    enc = E.fit_encoder(df.select(str_feats), feats)
    enc['n_train'] = df.height
    X, y = E.transform(df, enc), df['target'].to_numpy().astype(np.int8)
    n_final, n_fit = df.height, int(valid_log['n_fit'])
    del df; gc.collect()
    names, cats = enc['out_feats'], enc['cat_cols']
    ratio = n_final / n_fit
    log(f'final | X {X.shape} | N_0_51 / N_0_39 = {n_final:,} / {n_fit:,} = {ratio:.4f}')

    (ART / 'final').mkdir(parents=True, exist_ok=True)
    E.save_encoder(enc, ART / 'final' / 'encoder.json')
    dtr = lgb.Dataset(X, label=y, feature_name=names, categorical_feature=cats,
                      params={'data_random_seed': DATA_SEED, 'verbosity': -1}, free_raw_data=False)

    out = {'n_final': n_final, 'ratio': ratio, 'seeds': {}}
    for s in SEEDS:
        t0 = time.time()
        n_iter = int(round(valid_log['seeds'][str(s)]['best_iter'] * ratio))
        b = lgb.train(params_for(s), dtr, num_boost_round=n_iter)
        b.save_model(str(ART / 'final' / f'lgb_s{s}.txt'))
        out['seeds'][s] = {'n_iter': n_iter, 'time_s': round(time.time() - t0, 1)}
        log(f'final | seed {s} | iter {n_iter} | {out["seeds"][s]["time_s"]:.0f}s')
        del b; gc.collect()
    out['time_s'] = round(time.time() - t_all, 1)
    log(f'final | xong {out["time_s"] / 60:.1f} phút')
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['valid', 'final', 'all'], required=True)
    a = ap.parse_args()

    opt = json.loads(OPT_JSON.read_text(encoding='utf-8'))['best_params']
    assert opt == OPT7, f'optuna_lgb08_best.json khác OPT7 đã chốt: {opt}'
    ART.mkdir(parents=True, exist_ok=True); LOGS.mkdir(parents=True, exist_ok=True)
    feats = feature_list()
    (ART / 'feats.json').write_text(json.dumps(feats, ensure_ascii=False), encoding='utf-8')
    (ART / 'config.json').write_text(json.dumps(
        {'seeds': SEEDS, 'lgb_params': {**LGB_PARAMS, **OPT7}, 'data_random_seed': DATA_SEED,
         'early_stopping': EARLY_STOPPING, 'num_boost_round_max': NUM_BOOST_ROUND}, indent=2), encoding='utf-8')

    log_path = LOGS / 'train_log.json'
    L = json.loads(log_path.read_text(encoding='utf-8')) if log_path.exists() else {}
    L.update({'git_commit': git_commit(), 'lightgbm': lgb.__version__, 'polars': pl.__version__,
              'windows': {'fit': FIT_WEEKS, 'es': ES_WEEKS, 'valid': VALID_WEEKS, 'final': FINAL_WEEKS}})
    if a.stage in ('valid', 'all'):
        L['valid'] = stage_valid(feats)
        log_path.write_text(json.dumps(L, indent=2, default=str), encoding='utf-8')
        L = json.loads(log_path.read_text(encoding='utf-8'))      # khóa seed thành chuỗi như khi đọc lại
    if a.stage in ('final', 'all'):
        assert 'valid' in L, 'Chạy --stage valid trước (cần best_iter từng seed)'
        L['final'] = stage_final(feats, L['valid'])
        log_path.write_text(json.dumps(L, indent=2, default=str), encoding='utf-8')
    log(f'Log: {log_path}')


if __name__ == '__main__':
    main()
