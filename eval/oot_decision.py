"""Áp quy tắc thay Champion trên OOT 56–91 (chốt 08/12/2026 18:00, claude/H_freeze_plan.md mục 4).

Đầu vào: kết quả auto_checks --weeks 56 91 của từng mô hình, ví dụ eval/out/oot/Champion_oot.json, H_oot.json...

    python eval/oot_decision.py --dir eval/out/oot --champion Champion --challengers H A0_1 A0_2 A1_1 A1_2

Một Challenger C được nhận nếu thỏa CẢ HAI:
  1. stability_OOT(C) >= stability_OOT(Champion) + DELTA       (DELTA = 0.01)
  2. gini_w(C) > gini_w(Champion) ở >= MIN_WINS tuần OOT        (MIN_WINS = 22 / 36)
Nhiều bài đạt → chọn stability_OOT cao nhất. Không bài nào đạt → giữ Champion.
Ghi: decision.json, weekly_gini.csv (cho biểu đồ Chương 6).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

DELTA, MIN_WINS, WEEKS = 0.01, 22, list(range(56, 92))


def load(d: Path, name: str) -> dict:
    r = json.loads((d / f'{name}_oot.json').read_text(encoding='utf-8'))
    assert r['weeks'] == [56, 91], f'{name}: không phải kết quả OOT 56–91'
    s = r.get('score_predict') or {}
    if not s.get('ok'):
        raise SystemExit(f'{name}: predict.py/score.py lỗi trên OOT → {r.get("predict")} {s.get("error")}')
    wk = {int(k): v for k, v in s['weekly_gini'].items()}
    assert sorted(wk) == WEEKS, f'{name}: thiếu tuần OOT'
    return {'gini_overall': s['gini_overall'], 'stability': s['stability'], 'mean_gini': s['mean_gini'],
            'slope_a': s['slope_a'], 'std_resid': s['std_resid'], 'weekly': wk,
            'predict_time_s': r['predict'].get('time_s')}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='eval/out/oot')
    ap.add_argument('--champion', default='Champion')
    ap.add_argument('--challengers', nargs='+', required=True)
    a = ap.parse_args()
    d = Path(a.dir)

    ch = load(d, a.champion)
    rows, res = [], {'rule': {'delta': DELTA, 'min_wins': MIN_WINS, 'n_weeks': len(WEEKS)},
                     a.champion: {k: v for k, v in ch.items() if k != 'weekly'}, 'challengers': {}}
    for name in a.challengers:
        c = load(d, name)
        d_stab = c['stability'] - ch['stability']
        wins = sum(c['weekly'][w] > ch['weekly'][w] for w in WEEKS)
        ok = d_stab >= DELTA and wins >= MIN_WINS
        res['challengers'][name] = {**{k: v for k, v in c.items() if k != 'weekly'},
                                    'delta_stability': d_stab, 'wins': wins, 'pass': ok}
        rows.append((name, c, d_stab, wins, ok))

    passed = [r for r in rows if r[4]]
    winner = max(passed, key=lambda r: r[1]['stability'])[0] if passed else a.champion
    res['decision'] = winner

    print(f"{'Mô hình':10s} {'Gini':>7s} {'stab':>7s} {'mean':>7s} {'slope_a':>9s} {'std_res':>7s} {'Δstab':>7s} {'thắng':>6s}  đạt")
    print(f"{a.champion:10s} {ch['gini_overall']:7.4f} {ch['stability']:7.4f} {ch['mean_gini']:7.4f} "
          f"{ch['slope_a']:+9.5f} {ch['std_resid']:7.4f} {'—':>7s} {'—':>6s}")
    for name, c, d_stab, wins, ok in rows:
        print(f"{name:10s} {c['gini_overall']:7.4f} {c['stability']:7.4f} {c['mean_gini']:7.4f} "
              f"{c['slope_a']:+9.5f} {c['std_resid']:7.4f} {d_stab:+7.4f} {wins:3d}/36  {'CÓ' if ok else 'không'}")
    print(f'\nQuy tắc: Δstab ≥ {DELTA} VÀ thắng ≥ {MIN_WINS}/36 tuần. Kết luận: '
          + (f'{winner} thay Champion.' if winner != a.champion else 'giữ Champion.'))

    (d / 'decision.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
    names = [a.champion] + a.challengers
    allw = {a.champion: ch['weekly'], **{n: c['weekly'] for n, c, *_ in rows}}
    pl.DataFrame({'WEEK_NUM': WEEKS, **{n: [allw[n][w] for w in WEEKS] for n in names}}
                 ).write_csv(d / 'weekly_gini.csv')
    print(f'Ghi {d / "decision.json"} và {d / "weekly_gini.csv"}')


if __name__ == '__main__':
    main()
