"""Gộp điểm của hội đồng giám khảo LLM (quy tắc chốt 23/12/2026, claude/do-an-2-context.md).

    python eval/aggregate_judges.py --judges judge_v2 judge_v3b judge_v4 --out eval/out/judges_agg

- Mỗi lần chấm: điểm từng tiêu chí phải là số nguyên trong [0, 4]; ngoài thang → lần chấm đó KHÔNG HỢP LỆ
  cho tiêu chí đó (loại, ghi lại).
- Mỗi giám khảo: trung vị các lần hợp lệ (3 lần) cho từng bài × tiêu chí.
- Điểm chính: TRUNG VỊ của các giám khảo cho từng bài × tiêu chí; tổng = tổng 8 điểm chính.
- Bất đồng: hai giám khảo lệch nhau ≥ 2 điểm ở một ô → ghi rõ để đối chiếu tay.
Tên bài lấy từ key.json của từng thư mục (bài ẩn tên X/Y/Z/U/V).
Ghi: <out>/aggregate.json, <out>/aggregate.md
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from judge import valid_scores  # noqa: E402

CRIT = [f'C{i}' for i in range(1, 9)]
ORDER = ['H', 'A0_1', 'A0_2', 'A1_1', 'A1_2']


def score_of(v):
    if isinstance(v, dict):
        v = v.get('score')
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(f) if f.is_integer() and 0 <= f <= 4 else None


def load_judge(d: Path) -> dict:
    key = json.loads((d / 'key.json').read_text(encoding='utf-8'))
    summ = json.loads((d / 'summary.json').read_text(encoding='utf-8'))
    out = {'dir': d.name, 'model': summ.get('model'), 'scores': {}, 'invalid': []}
    for letter, name in key.items():
        runs = sorted(d.glob(f'resp_{letter}_r*.json'))
        per = {c: [] for c in CRIT}
        n_ok = 0
        for f in runs:
            d_ok = valid_scores(json.loads(f.read_text(encoding='utf-8')))
            if d_ok is None:
                continue                                  # bị cắt / thiếu điểm: không tính là một lần chấm
            n_ok += 1
            sc = d_ok['scores']
            for c in CRIT:
                s = score_of(sc.get(c))
                if s is None:
                    out['invalid'].append({'bai': name, 'tieu_chi': c, 'file': f.name, 'gia_tri': sc.get(c, {}).get('score') if isinstance(sc.get(c), dict) else sc.get(c)})
                else:
                    per[c].append(s)
        out['scores'][name] = {c: {'median': statistics.median(v) if v else None, 'runs': v} for c, v in per.items()}
        out['scores'][name]['_n_runs'] = n_ok
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(HERE / 'out'))
    ap.add_argument('--judges', nargs='+', required=True)
    ap.add_argument('--out', default=str(HERE / 'out' / 'judges_agg'))
    a = ap.parse_args()
    J = [load_judge(Path(a.root) / j) for j in a.judges]
    for j in J:
        for name in ORDER:
            n = j['scores'][name]['_n_runs']
            if n != 3:
                raise SystemExit(f"{j['dir']}: bài {name} mới có {n}/3 lần chấm hoàn chỉnh, chưa đủ điều kiện vào hội đồng")
    agg, disagree = {}, []
    for name in ORDER:
        agg[name] = {}
        for c in CRIT:
            meds = [j['scores'][name][c]['median'] for j in J]
            agg[name][c] = statistics.median(meds)
            if max(meds) - min(meds) >= 2:
                disagree.append({'bai': name, 'tieu_chi': c, **{j['dir']: m for j, m in zip(J, meds)}})
        agg[name]['tong'] = sum(agg[name][c] for c in CRIT)
    res = {'judges': [{'dir': j['dir'], 'model': j['model']} for j in J], 'diem_chinh': agg,
           'tung_giam_khao': {j['dir']: {n: {c: j['scores'][n][c]['median'] for c in CRIT} for n in ORDER} for j in J},
           'bat_dong_ge2': disagree, 'khong_hop_le': [dict(i, judge=j['dir']) for j in J for i in j['invalid']]}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'aggregate.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
    fmt = lambda v: ('%g' % v) if v is not None else '–'
    lines = ['## Điểm chính (trung vị của %d giám khảo)' % len(J), '',
             '| Bài | ' + ' | '.join(CRIT) + ' | Tổng |', '|' + '---|' * (len(CRIT) + 2)]
    for n in ORDER:
        lines.append(f'| {n} | ' + ' | '.join(fmt(agg[n][c]) for c in CRIT) + f" | {fmt(agg[n]['tong'])} |")
    for j in J:
        lines += ['', f"## {j['dir']} ({j['model']})", '', '| Bài | ' + ' | '.join(CRIT) + ' | Tổng |', '|' + '---|' * (len(CRIT) + 2)]
        for n in ORDER:
            m = [j['scores'][n][c]['median'] for c in CRIT]
            lines.append(f'| {n} | ' + ' | '.join(fmt(v) for v in m) + f" | {fmt(sum(v for v in m if v is not None))} |")
    lines += ['', f'## Lệch ≥ 2 điểm giữa giám khảo: {len(disagree)} ô']
    lines += [f"- {d['bai']} {d['tieu_chi']}: " + ', '.join(f"{k} {fmt(v)}" for k, v in d.items() if k not in ('bai', 'tieu_chi')) for d in disagree]
    lines += ['', f"## Lần chấm không hợp lệ (ngoài thang 0–4): {len(res['khong_hop_le'])}"]
    lines += [f"- {i['judge']} {i['bai']} {i['tieu_chi']} {i['file']}: {i['gia_tri']}" for i in res['khong_hop_le']]
    (out / 'aggregate.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
