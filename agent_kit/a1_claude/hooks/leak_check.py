"""Hook RIÊNG của nhánh A1 — PostToolUse (Write/Edit), rà soát tĩnh file .py/.ipynb vừa ghi.

Phần ràng buộc cứng (mạng, cài thư viện, đường dẫn ngoài thư mục) đã chuyển sang hook
CHUNG `guard.py` (cả A0 và A1). Hook này chỉ nhắc các lỗi PHƯƠNG PHÁP hay gặp
(fit lẫn Valid, tổng hợp theo target, tham chiếu tuần không có trong dữ liệu).

Không chặn công việc (file đã được ghi): khi phát hiện dấu hiệu đáng ngờ thì trả phản hồi
cho agent (exit 2 + stderr). Đây là nhắc nhở, không phải lời giải; agent tự đánh giá.
Mỗi lần nhắc được ghi vào .claude/hook_log.jsonl.
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

CHECKS = [
    (r'WEEK_NUM[^\n]{0,40}(>=?\s*(5[2-9]|[6-9]\d)|<=?\s*(5[2-9]|[6-9]\d))',
     'Có tham chiếu WEEK_NUM > 51 — features.parquet chỉ có tuần 0–51; kiểm tra lại logic.'),
]

FIT_PAT = re.compile(r'\.(fit|fit_transform|train)\s*\(|lgb\.train|xgb\.train|cv\s*\(')
VALID_PAT = re.compile(r'WEEK_NUM[^\n]{0,40}(4[4-9]|5[01])|split\s*==\s*[\'"]valid')
TARGET_AGG_PAT = re.compile(r'target[^\n]{0,60}(mean|sum|agg|groupby|group_by)|'
                            r'(groupby|group_by)[^\n]{0,80}target')


def code_of(path: Path) -> str:
    text = path.read_text(encoding='utf-8', errors='ignore')
    if path.suffix == '.ipynb':
        try:
            nb = json.loads(text)
            return '\n'.join(''.join(c.get('source', [])) for c in nb.get('cells', [])
                             if c.get('cell_type') == 'code')
        except json.JSONDecodeError:
            return text
    return text


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except json.JSONDecodeError:
        sys.exit(0)
    fp = (data.get('tool_input') or {}).get('file_path') or ''
    path = Path(fp)
    if path.suffix not in {'.py', '.ipynb'} or not path.exists():
        sys.exit(0)
    code = code_of(path)

    msgs = [m for pat, m in CHECKS if re.search(pat, code, flags=re.IGNORECASE)]
    if FIT_PAT.search(code) and VALID_PAT.search(code):
        msgs.append('File vừa fit/huấn luyện vừa nhắc tới tuần Valid (44–51). Xác nhận mọi bước fit '
                    '(mô hình, mã hóa, chọn feature, early stopping) chỉ dùng dòng Train cho mô hình tạo preds_valid.csv.')
    if TARGET_AGG_PAT.search(code):
        msgs.append('Có tổng hợp theo target (vd target encoding / thống kê theo nhóm). Xác nhận phép tổng hợp '
                    'chỉ tính trên dữ liệu huấn luyện và không để mỗi dòng "thấy" nhãn của chính nó.')

    if msgs:
        proj = Path(os.environ.get('CLAUDE_PROJECT_DIR') or data.get('cwd') or '.')
        try:
            with open(proj / '.claude' / 'hook_log.jsonl', 'a', encoding='utf-8') as fh:
                fh.write(json.dumps({'time': datetime.now().isoformat(timespec='seconds'),
                                     'hook': 'leak_check', 'target': str(path)[:300],
                                     'messages': msgs}, ensure_ascii=False) + '\n')
        except OSError:
            pass
        print(f'[leak_check] {path.name}:\n- ' + '\n- '.join(msgs) +
              '\n(Nhắc nhở tự động; nếu đã đúng, ghi lý do vào EXPERIMENTS.md và tiếp tục.)', file=sys.stderr)
        sys.exit(2)
    sys.exit(0)


if __name__ == '__main__':
    main()
