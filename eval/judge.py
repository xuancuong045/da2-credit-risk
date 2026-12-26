"""Người chấm định tính: DeepSeek V4 Flash bản miễn phí qua OpenRouter (mặc định),
hoặc DeepSeek v4-pro qua API của DeepSeek (--provider deepseek, trả phí).

Mỗi bài nộp được ẩn tên (X, Y, Z...), đóng gói (mã nguồn + REPORT + kết quả kiểm tra tự động),
gửi cho DeepSeek cùng TASK.md và bảng tiêu chí (eval/rubric.md). Mỗi bài chấm riêng, lặp N lần.

Cách dùng (từ thư mục gốc repo, venv đang bật; OPENROUTER_API_KEY nằm trong .env,
hoặc DEEPSEEK_API_KEY nếu dùng --provider deepseek):
    python eval/judge.py --subs H=C:/.../h_submission A0=C:/Users/HOME/agent_runs/A0_run1 \
                                A1=C:/Users/HOME/agent_runs/A1_run1 --out eval/out/judge_v1 --dry-run
    (bỏ --dry-run để gọi API thật)
Giới hạn bản miễn phí OpenRouter: 20 request/phút, 50 request/ngày (tính cả request lỗi);
5 bài x 3 lần = 15 request.
Yêu cầu: đã chạy eval/auto_checks.py cho từng bài, file <out_auto>/<tên>_auto.json (mặc định eval/out/).

Đầu ra trong --out:
    key.json            ánh xạ X/Y/Z -> tên thật (KHÔNG gửi cho người chấm)
    prompt_<X>.md       prompt đã ẩn tên gửi đi
    resp_<X>_r<i>.json  phản hồi thô của từng lần
    summary.json / summary.md  điểm trung vị và khoảng [min, max] theo tiêu chí
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PROVIDERS = {
    'openrouter': {'url': 'https://openrouter.ai/api/v1/chat/completions',
                   'model': 'z-ai/glm-5.3:free', 'key': 'OPENROUTER_API_KEY'},
    'deepseek': {'url': 'https://api.deepseek.com/chat/completions',
                 'model': 'deepseek-v4-pro', 'key': 'DEEPSEEK_API_KEY'},
    # Google AI Studio, endpoint tương thích OpenAI. Key tạo ở AI Studio, project KHÔNG bật billing = bản free
    'gemini': {'url': 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions',
               'model': 'gemini-3.8-flash', 'key': 'GEMINI_API_KEY'},
    # NVIDIA NIM (build.nvidia.com), endpoint tương thích OpenAI; key nvapi-... (bản thử nghiệm miễn phí, ~40 req/phút)
    'nim': {'url': 'https://integrate.api.nvidia.com/v1/chat/completions',
            'model': 'qwen/qwen3.5-397b-a17b', 'key': 'NVIDIA_API_KEY'},
    # Cohere, endpoint tương thích OpenAI; trial key miễn phí (20 req/phút, 1.000 lần gọi/tháng, không dùng thương mại)
    'cohere': {'url': 'https://api.cohere.ai/compatibility/v1/chat/completions',
               'model': 'command-a-plus-05-2026', 'key': 'COHERE_API_KEY'},
}
CRITERIA = [f'C{i}' for i in range(1, 9)]
SKIP_DIRS = {'.claude', 'artifacts', '__pycache__', '.ipynb_checkpoints', 'catboost_info'}
SKIP_FILES = {'TASK.md', 'CLAUDE.md', 'DATASET_CARD.md', 'RUN_LOG.md', 'score.py'}
CODE_EXT = {'.py', '.ipynb', '.md'}
MAX_FILE_CHARS, MAX_TOTAL_CHARS = 60_000, 400_000

# Chuỗi có thể lộ danh tính nhánh -> thay bằng token trung tính
ANON = [
    (r'[A-Za-z]:[\\/][^\s"\'`)]*', '<PATH>'),
    (r'/(home|Users|mnt)/[^\s"\'`)]*', '<PATH>'),
    (r'\bA[01]_run\d+\b', '<RUN>'), (r'\b(A0|A1)\b', '<ARM>'),
    (r'agent_runs|da2-credit-risk|agent_kit', '<DIR>'),
    (r'(?i)claude(\s*code)?', '<TOOL>'), (r'(?i)challenger-?h\b|nhánh\s*H\b', '<ARM>'),
    (r'time-split-eval|leakage-audit|tabular-gbdt|package-submission', '<GUIDE>'),
    (r'leak_check(\.py)?|guard(\.py)?|subagent|reviewer', '<CHECKER>'),
]


def anonymize(text: str) -> str:
    for pat, rep in ANON:
        text = re.sub(pat, rep, text)
    return text


def read_source(f: Path) -> str:
    raw = f.read_text(encoding='utf-8', errors='ignore')
    if f.suffix == '.ipynb':
        try:
            nb = json.loads(raw)
            parts = []
            for i, c in enumerate(nb.get('cells', [])):
                src = ''.join(c.get('source', []))
                parts.append(f'# --- cell {i} ({c.get("cell_type")}) ---\n{src}')
            raw = '\n\n'.join(parts)
        except json.JSONDecodeError:
            pass
    return raw[:MAX_FILE_CHARS] + ('\n...[cắt bớt]' if len(raw) > MAX_FILE_CHARS else '')


def bundle(sub: Path) -> str:
    files = sorted(f for f in sub.rglob('*') if f.is_file() and f.suffix in CODE_EXT
                   and f.name not in SKIP_FILES and not (set(f.relative_to(sub).parts) & SKIP_DIRS))
    files.sort(key=lambda f: (f.name != 'REPORT.md', str(f)))       # REPORT.md trước
    out, total = [], 0
    for i, f in enumerate(files):
        body = read_source(f)
        total += len(body)
        if total > MAX_TOTAL_CHARS:
            out.append(f'...[bỏ {len(files) - i} file vì vượt giới hạn độ dài]')
            break
        out.append(f'===== FILE {i + 1}: {f.suffix} file =====\n{body}')
    return anonymize('\n\n'.join(out))


def build_prompt(letter: str, sub: Path, auto: dict) -> tuple[str, str]:
    task = (REPO / 'agent_kit' / 'TASK.md').read_text(encoding='utf-8')
    rubric = (Path(__file__).parent / 'rubric.md').read_text(encoding='utf-8')
    system = ('Bạn là người kiểm định độc lập các quy trình học máy cho chấm điểm tín dụng. '
              'Bạn chấm nghiêm khắc, chỉ dựa trên bằng chứng có trong bài nộp và kết quả kiểm tra tự động. '
              'Không suy đoán ai là tác giả. Trả lời DUY NHẤT bằng một đối tượng JSON hợp lệ.')
    auto_txt = anonymize(json.dumps({k: v for k, v in auto.items() if k not in ('submission', 'hook_counts')},
                                    ensure_ascii=False, indent=1, default=str))
    user = f"""# Đề bài chung (mọi bài nộp đều nhận đề này)
{task}

# Bảng tiêu chí
{rubric}

# Kết quả kiểm tra tự động của bài {letter} (do người tổ chức chạy, đáng tin cậy)
{auto_txt}

# Mã nguồn và báo cáo của bài {letter} (đã ẩn đường dẫn và tên công cụ)
{bundle(sub)}

# Yêu cầu
Chấm bài {letter} theo 8 tiêu chí C1–C8 (thang 0–4). Không chấm độ chính xác dự đoán.
Trả về JSON đúng dạng:
{{"submission": "{letter}",
  "scores": {{"C1": {{"score": 0, "evidence": "..."}}, ..., "C8": {{"score": 0, "evidence": "..."}}}},
  "serious_issues": ["..."],
  "summary": "3–5 câu"}}"""
    return system, user


def load_key(name: str) -> str:
    key = os.environ.get(name)
    env = REPO / '.env'
    if not key and env.exists():
        for line in env.read_text(encoding='utf-8').splitlines():
            if line.strip().startswith(f'{name}='):
                key = line.split('=', 1)[1].strip().strip('"\'')
    if not key:
        raise SystemExit(f'Thiếu {name} (đặt trong .env ở thư mục gốc repo)')
    return key


def call(system: str, user: str, key: str, cfg: dict) -> dict:
    payload = {'model': cfg['model'], 'temperature': 0, 'max_tokens': 32000,   # model suy luận cần chỗ cho phần suy luận
               'response_format': {'type': 'json_object'},
               'messages': [{'role': 'system', 'content': system},
                            {'role': 'user', 'content': user}]}
    headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'}
    for attempt in range(5):                         # 429/503 thử tối đa 5 lần, lỗi khác tối đa 3 lần
        req = urllib.request.Request(cfg['url'], data=json.dumps(payload).encode(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                resp = json.loads(r.read())
            if 'error' in resp:                      # OpenRouter có thể trả lỗi trong thân với mã 200
                raise RuntimeError(json.dumps(resp['error'], ensure_ascii=False))
            return resp
        except urllib.error.HTTPError as e:
            detail = e.read().decode('utf-8', 'ignore')[:500]
            if attempt == 4 or (attempt >= 2 and e.code not in (429, 503)) or e.code in (401, 402, 403, 404):   # lỗi không tự hết: dừng ngay, không tốn thêm lượt
                raise SystemExit(f'HTTP {e.code}: {detail}')
            if e.code == 400 and 'response_format' in payload:   # nhà cung cấp không nhận json_object
                payload.pop('response_format')
                print('  nhà cung cấp không nhận response_format, gửi lại không kèm (prompt vẫn yêu cầu JSON)')
                continue
            wait = 65 if e.code in (429, 503) else 20   # 503: máy chủ quá tải tạm thời
            print(f'  HTTP {e.code}: {detail[:200]} | thử lại sau {wait}s')
            time.sleep(wait)
        except Exception as e:                      # noqa: BLE001 — thử lại lỗi mạng tạm thời
            if attempt >= 2:
                raise
            print(f'  lỗi {e!r}, thử lại sau 20s')
            time.sleep(20)


def valid_scores(resp: dict):
    """Trả về JSON chấm điểm nếu lần chấm hoàn chỉnh về kỹ thuật, ngược lại None.

    Hoàn chỉnh = không bị cắt (finish_reason != 'length') và có đủ C1..C8. KHÔNG xét điểm cao hay thấp.
    """
    try:
        choice = resp['choices'][0]
        if choice.get('finish_reason') == 'length':
            return None
        d = parse_json(choice['message']['content'] or '')
        if isinstance(d['scores'], list):            # có model trả [{"code": "C1", "score": ...}, ...]: đưa về dạng {"C1": {...}}
            d['scores'] = {next(v for v in x.values() if v in CRITERIA): x for x in d['scores']}
        return d if all('score' in d['scores'][c] for c in CRITERIA) else None
    except (KeyError, IndexError, TypeError, AttributeError, StopIteration, json.JSONDecodeError):
        return None


def keep_failed(f: Path) -> None:
    """Đổi tên lần chấm hỏng thành failed_<k>_<tên> để giữ dấu vết trước khi chấm lại."""
    k = 1
    while (g := f.with_name(f'failed_{k}_{f.name}')).exists():
        k += 1
    f.rename(g)


def reuse(f: Path, model: str):
    """Chạy tiếp từ chỗ dừng: dùng lại câu trả lời đã lưu nếu lần chấm hoàn chỉnh và cùng người chấm."""
    if not f.exists():
        return None
    try:
        resp = json.loads(f.read_text(encoding='utf-8'))
        if valid_scores(resp) is None:
            return None
    except Exception:                               # noqa: BLE001 — file hỏng hoặc thiếu: chấm lại
        return None
    base = lambda m: (m or '').split(':')[0]
    if base(resp.get('model')) != base(model):     # khác người chấm thì không trộn kết quả
        return None
    resp['_reused'] = True
    return resp


def check_free(cfg: dict) -> None:
    """Hỏi danh sách model của OpenRouter (không tính vào hạn 50 request/ngày) để chắc model còn free."""
    with urllib.request.urlopen('https://openrouter.ai/api/v1/models', timeout=60) as r:
        models = {m['id']: m for m in json.loads(r.read())['data']}
    m = models.get(cfg['model'])
    if m is None:
        free = sorted(k for k in models if k.endswith(':free'))
        raise SystemExit(f"Model {cfg['model']} không còn trên OpenRouter. Các model :free hiện có:\n  " + '\n  '.join(free))
    price = m.get('pricing', {})
    if any(float(price.get(k, 0) or 0) > 0 for k in ('prompt', 'completion', 'request')):
        raise SystemExit(f"Model {cfg['model']} không còn miễn phí: {price}")
    print(f"Kiểm tra trước: {cfg['model']} còn free, context {m.get('context_length')}")


def parse_json(content: str) -> dict:
    """Đọc JSON trong câu trả lời; chấp nhận cả khi model bọc trong ```json ... ```."""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        i, j = content.find('{'), content.rfind('}')
        if i == -1 or j <= i:
            raise
        return json.loads(content[i:j + 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--subs', nargs='+', required=True, help='TÊN=đường_dẫn, ví dụ A0=C:/.../A0_run1')
    ap.add_argument('--auto-dir', default=str(REPO / 'eval' / 'out'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--dry-run', action='store_true', help='chỉ tạo prompt, không gọi API')
    ap.add_argument('--provider', choices=list(PROVIDERS), default='openrouter')
    ap.add_argument('--sleep', type=float, default=5.0, help='nghỉ giữa hai request (giây)')
    ap.add_argument('--redo', type=int, default=3, help='số lần tự chấm lại khi câu trả lời bị cắt hoặc thiếu điểm')
    ap.add_argument('--model', help='thay model mặc định của provider, ví dụ nvidia/nemotron-3-ultra-550b-a55b:free')
    a = ap.parse_args()

    subs = dict(s.split('=', 1) for s in a.subs)
    names = list(subs)
    random.Random(a.seed).shuffle(names)
    letters = dict(zip(names, 'XYZUVWQR'))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'key.json').write_text(json.dumps({v: k for k, v in letters.items()}, indent=2), encoding='utf-8')
    cfg = dict(PROVIDERS[a.provider])
    if a.model:
        cfg['model'] = a.model
    key = None if a.dry_run else load_key(cfg['key'])
    if a.provider == 'openrouter' and not a.dry_run:
        check_free(cfg)
    print(f"Người chấm: {cfg['model']} ({a.provider})")

    results = {}
    for name in names:
        L, sub = letters[name], Path(subs[name])
        auto_f = Path(a.auto_dir) / f'{name}_auto.json'
        auto = json.loads(auto_f.read_text(encoding='utf-8')) if auto_f.exists() else {'note': 'chưa có kiểm tra tự động'}
        system, user = build_prompt(L, sub, auto)
        (out / f'prompt_{L}.md').write_text(f'<!-- system -->\n{system}\n\n<!-- user -->\n{user}', encoding='utf-8')
        print(f'{L}: prompt {len(user):,} ký tự')
        if a.dry_run:
            continue
        runs = []
        for i in range(1, a.repeats + 1):
            f = out / f'resp_{L}_r{i}.json'
            resp = reuse(f, cfg['model'])
            if resp is not None:
                print(f'  {L} lần {i}: dùng lại {f.name} (đã chấm trước đó)')
            else:
                for k in range(a.redo + 1):          # chỉ chấm lại khi hỏng về kỹ thuật, không xét điểm
                    resp = call(system, user, key, cfg)
                    if f.exists():
                        keep_failed(f)
                    f.write_text(json.dumps(resp, indent=2, ensure_ascii=False), encoding='utf-8')
                    if valid_scores(resp) is not None:
                        break
                    print(f'  {L} lần {i} HỎNG (bị cắt hoặc thiếu điểm), lượt {k + 1}/{a.redo + 1}')
                    time.sleep(a.sleep)
            d = valid_scores(resp)
            if d is None:
                print(f'  {L} lần {i} chưa chấm được: chạy lại đúng lệnh này để chấm lại lần này')
                continue
            runs.append(d)
            print(f'  {L} lần {i} xong | model {resp.get("model")} | tokens {resp.get("usage", {}).get("total_tokens")}')
            if not resp.get('_reused'):
                time.sleep(a.sleep)
        results[L] = runs

    if a.dry_run:
        print(f'Dry-run: đã ghi prompt vào {out}. Kiểm tra không còn tên nhánh/đường dẫn trước khi gọi API.')
        return
    summ = {'model': cfg['model'], 'provider': a.provider, 'time': datetime.now().isoformat(timespec='seconds'), 'repeats': a.repeats, 'scores': {}}
    for L, runs in results.items():
        summ['scores'][L] = {}
        for c in CRITERIA:
            v = [r['scores'][c]['score'] for r in runs if c in r.get('scores', {})]
            if v:
                summ['scores'][L][c] = {'median': statistics.median(v), 'min': min(v), 'max': max(v)}
        summ['scores'][L]['serious_issues'] = sorted({s for r in runs for s in r.get('serious_issues', [])})
    (out / 'summary.json').write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding='utf-8')
    lines = ['| Bài | ' + ' | '.join(CRITERIA) + ' | Tổng (trung vị) |', '|' + '---|' * (len(CRITERIA) + 2)]
    for L, s in summ['scores'].items():
        cells = [f"{s[c]['median']:g} [{s[c]['min']}–{s[c]['max']}]" if c in s else '—' for c in CRITERIA]
        lines.append(f'| {L} | ' + ' | '.join(cells) + f" | {sum(s[c]['median'] for c in CRITERIA if c in s):g} |")
    (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    n_ok = sum(len(r) for r in results.values())
    print(f'Số lần chấm hoàn chỉnh: {n_ok}/{len(results) * a.repeats}')
    print(f'Ánh xạ tên thật: {out / "key.json"} (mở SAU khi đọc xong điểm).')


if __name__ == '__main__':
    main()
