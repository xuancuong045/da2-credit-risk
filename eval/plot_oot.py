"""Biểu đồ Chương 6 từ kết quả chấm OOT 56–91 và Valid 44–51.

    python eval/plot_oot.py            # ghi PNG vào reports/figures/

Đầu vào: eval/out/oot/weekly_gini.csv, eval/out/oot/decision.json, eval/out/<tên>_auto.json (Valid).
Hình:
  ch6_gini_tuan_oot.png   (a) Gini theo tuần của 6 mô hình; (b) chênh lệch từng agent so với H
  ch6_valid_vs_oot.png    thứ hạng stability của 5 Challenger trên Valid và OOT
  ch6_h_vs_agent.png      Δstability (H − agent) trên OOT, CI95 bootstrap khối 4 tuần
Phần (b) và hình 3 là phân tích bổ sung, KHÔNG thuộc quy tắc thay Champion.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OOT = REPO / 'eval' / 'out' / 'oot'
VALID = REPO / 'eval' / 'out'
FIG = REPO / 'reports' / 'figures'

CHALL = ['H', 'A0_1', 'A0_2', 'A1_1', 'A1_2']
# Màu theo thực thể, cố định thứ tự (bảng màu tham chiếu, đã kiểm định CVD cho các cặp kề nhau)
COLOR = {'Champion': '#666666', 'H': '#257de0', 'A0_1': '#f47230', 'A0_2': '#00b894',
         'A1_1': '#f2a600', 'A1_2': '#ee7fac'}
# Mã hóa phụ cho bản in đen trắng: nét liền = A0, nét đứt = A1; marker khác nhau
STYLE = {'Champion': dict(ls=(0, (6, 3)), marker=None, lw=1.6),
         'H': dict(ls='-', marker='o', lw=2.4),
         'A0_1': dict(ls='-', marker='s', lw=1.3), 'A0_2': dict(ls='-', marker='^', lw=1.3),
         'A1_1': dict(ls=(0, (4, 2)), marker='D', lw=1.3), 'A1_2': dict(ls=(0, (4, 2)), marker='v', lw=1.3)}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})


def stability(w: np.ndarray, g: np.ndarray) -> float:
    a, b = np.polyfit(w.astype(float), g, 1)
    r = g - (a * w + b)
    return float(g.mean() + 88.0 * min(0.0, a) - 0.5 * r.std())


def fig_weekly(d: pl.DataFrame) -> None:
    w = d['WEEK_NUM'].to_numpy()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.3, 6.2), sharex=True,
                                   gridspec_kw={'height_ratios': [1.6, 1], 'hspace': 0.12})
    for ax in (ax1, ax2):
        ax.axvspan(55.5, 61.5, color='#f2f2f2', zorder=0, lw=0)
    for n in ['Champion'] + CHALL:
        s = STYLE[n]
        ax1.plot(w, d[n], color=COLOR[n], ls=s['ls'], lw=s['lw'], marker=s['marker'], ms=4,
                 markevery=(0, 5), label=n, zorder=3 if n == 'H' else 2)
    ax1.set_ylabel('Gini theo tuần (gini_w)')
    ax1.text(58.5, 0.51, '56–61\ndr 4.83%', ha='center', va='bottom', fontsize=7.5, color=INK2)
    ax1.legend(ncol=6, loc='lower center', bbox_to_anchor=(0.5, 1.01), fontsize=8, handlelength=2.6)
    ax1.set_title('(a) Gini theo tuần trên OOT 56–91', loc='left', fontsize=9, color=INK, pad=26)

    h = d['H'].to_numpy()
    ax2.axhline(0, color=COLOR['H'], lw=2.0)
    ax2.text(91.6, 0, 'H', color=INK, va='center', fontsize=8)
    for n in CHALL[1:]:
        s = STYLE[n]
        ax2.plot(w, d[n].to_numpy() - h, color=COLOR[n], ls=s['ls'], lw=1.2, marker=s['marker'], ms=3.5,
                 markevery=(0, 5), label=n)
    ax2.set_ylabel('gini_w(agent) − gini_w(H)')
    ax2.set_xlabel('WEEK_NUM')
    ax2.set_title('(b) Chênh lệch từng agent so với H (> 0: agent cao hơn H)', loc='left', fontsize=9, color=INK)
    ax2.set_xlim(55.5, 91.5)
    ax2.set_xticks(range(56, 92, 4))
    fig.savefig(FIG / 'ch6_gini_tuan_oot.png')
    plt.close(fig)


def fig_rank(valid: dict, oot: dict) -> None:
    rv = sorted(CHALL, key=lambda n: -valid[n])
    ro = sorted(CHALL, key=lambda n: -oot[n])
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    for n in CHALL:
        y0, y1 = rv.index(n) + 1, ro.index(n) + 1
        s = STYLE[n]
        ax.plot([0, 1], [y0, y1], color=COLOR[n], ls=s['ls'], lw=2.6 if n == 'H' else 1.6,
                marker=s['marker'], ms=7, mec='white', mew=1.2, zorder=3)
        ax.text(-0.04, y0, f'{n}  {valid[n]:.4f}', ha='right', va='center', fontsize=8.5, color=INK)
        ax.text(1.04, y1, f'{oot[n]:.4f}  {n}', ha='left', va='center', fontsize=8.5, color=INK)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(5.6, 0.4)
    ax.set_xticks([0, 1], ['Valid 44–51', 'OOT 56–91'])
    ax.set_yticks(range(1, 6), [f'hạng {i}' for i in range(1, 6)])
    ax.grid(axis='x', visible=False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title('Thứ hạng stability của 5 Challenger: Valid so với OOT', loc='left', fontsize=9, color=INK)
    fig.savefig(FIG / 'ch6_valid_vs_oot.png')
    plt.close(fig)


def fig_forest(d: pl.DataFrame, n_boot: int = 5000, block: int = 4, seed: int = 0) -> list[dict]:
    w = d['WEEK_NUM'].to_numpy()
    G = {n: d[n].to_numpy() for n in CHALL}
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(w) / block))
    starts = rng.integers(0, len(w) - block + 1, size=(n_boot, nb))
    rows = []
    for n in CHALL[1:]:
        bs = []
        for st in starts:
            idx = np.sort(np.concatenate([np.arange(s, s + block) for s in st]))[:len(w)]
            bs.append(stability(w[idx], G['H'][idx]) - stability(w[idx], G[n][idx]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append({'agent': n, 'delta': stability(w, G['H']) - stability(w, G[n]), 'lo': float(lo),
                     'hi': float(hi), 'wins_H': int((G['H'] > G[n]).sum())})
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    for i, r in enumerate(rows):
        y = len(rows) - i
        ax.plot([r['lo'], r['hi']], [y, y], color=COLOR[r['agent']], lw=2.2, solid_capstyle='round')
        ax.plot(r['delta'], y, marker=STYLE[r['agent']]['marker'], color=COLOR[r['agent']], ms=8,
                mec='white', mew=1.2, zorder=3)
        ax.annotate(f"{r['delta']:+.4f}  [{r['lo']:+.4f}; {r['hi']:+.4f}]\nH thắng {r['wins_H']}/36 tuần",
                    xy=(1.03, y), xycoords=('axes fraction', 'data'), va='center', fontsize=8, color=INK)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(rows), 0, -1), [f'H − {r["agent"]}' for r in rows])
    ax.set_xlim(-0.002, 0.020)
    ax.set_xticks([0, 0.005, 0.010, 0.015, 0.020])
    fig.subplots_adjust(right=0.70)
    ax.set_ylim(0.4, len(rows) + 0.6)
    ax.set_xlabel('Δstability trên OOT (> 0: H ổn định hơn)')
    ax.grid(axis='y', visible=False)
    ax.set_title('Chênh lệch stability H − agent, khoảng tin cậy 95% (bootstrap khối 4 tuần)', loc='left',
                 fontsize=9, color=INK)
    fig.savefig(FIG / 'ch6_h_vs_agent.png')
    plt.close(fig)
    return rows


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    d = pl.read_csv(OOT / 'weekly_gini.csv')
    dec = json.loads((OOT / 'decision.json').read_text(encoding='utf-8'))
    oot = {n: dec['challengers'][n]['stability'] for n in CHALL}
    valid = {n: json.loads((VALID / f'{n}_auto.json').read_text(encoding='utf-8'))['score_preds_valid']['stability']
             for n in CHALL}
    fig_weekly(d)
    fig_rank(valid, oot)
    rows = fig_forest(d)
    (OOT / 'h_vs_agent_ci.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    for r in rows:
        print(f"H − {r['agent']}: {r['delta']:+.4f} [{r['lo']:+.4f}; {r['hi']:+.4f}] | H thắng {r['wins_H']}/36")
    print(f'Ghi 3 hình vào {FIG}')


if __name__ == '__main__':
    main()
