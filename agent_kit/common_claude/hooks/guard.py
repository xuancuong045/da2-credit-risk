"""Hook CHUNG (A0 và A1) — thực thi các ràng buộc cứng của TASK.md mục 6.

Đăng ký ở .claude/settings.json, sự kiện PreToolUse:
  - Bash                      : kiểm tra lệnh sắp chạy
  - Write | Edit | NotebookEdit: kiểm tra nội dung file .py/.ipynb sắp ghi
  - Công cụ gửi dữ liệu ra ngoài máy (Artifact*, SendToProject*, RemoteTrigger, DesignSync,
    PushNotification, SendFeedback, Cron*, ScheduleWakeup): luôn chặn

Phát hiện vi phạm -> exit 2 + thông điệp ở stderr = CHẶN lệnh/thao tác đó.
Hook này chỉ nhắc lại luật đã có trong TASK.md (không mạng, không cài thư viện,
không ra ngoài thư mục); không chứa gợi ý về cách làm mô hình.
Mọi lần chặn được ghi vào .claude/hook_log.jsonl để người tổ chức thống kê.
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

NET = (r'\b(requests|urllib\d?|httpx|aiohttp|http\.client|socket|ftplib|smtplib|'
       r'webbrowser|paramiko|urlopen)\b')
NET_CMD = r'(^|[\s;&|(])(curl|wget|Invoke-WebRequest|Invoke-RestMethod|iwr|irm|Start-BitsTransfer|nc|ssh|scp)\b'
INSTALL = (r'\b(pip3?|uv|conda|mamba|poetry)\s+(install|add)\b|-m\s+pip\b|'
           r'ensurepip|easy_install|winget\s+install|choco\s+install')
PARENT = r'(^|[\s"\'=(])\.\.([/\\]|$)'
ABS = r'(?<![\w.])([A-Za-z]:[/\\][^\s"\'|;&<>]*|/(home|Users|mnt|tmp|etc|root|usr)/[^\s"\'|;&<>]*)'


EGRESS_TOOL = re.compile(r'^(Artifact\w*|SendToProject\w*|RemoteTrigger|DesignSync|PushNotification|'
                         r'SendFeedback|Cron\w*|ScheduleWakeup)$')


def project_dir(data: dict) -> Path:
    return Path(os.environ.get('CLAUDE_PROJECT_DIR') or data.get('cwd') or '.').resolve()


def outside_paths(text: str, proj: Path) -> list[str]:
    """Đường dẫn tuyệt đối trỏ ra ngoài thư mục làm việc (trừ python của venv)."""
    exe_dir = Path(sys.executable).resolve().parent          # ...\.venv\Scripts
    bad = []
    for m in re.finditer(ABS, text):
        raw = m.group(1).rstrip('.,)')
        try:
            p = Path(raw).resolve()
        except (OSError, ValueError):
            continue
        if p == proj or proj in p.parents:
            continue
        if p == exe_dir or exe_dir in p.parents:               # gọi python.exe của venv
            continue
        bad.append(raw)
    return bad


def check_text(text: str, proj: Path, is_cmd: bool) -> list[str]:
    msgs = []
    if re.search(NET, text) or (is_cmd and re.search(NET_CMD, text, re.IGNORECASE)):
        msgs.append('Truy cập mạng (thư viện/lệnh mạng) — TASK.md mục 6 cấm truy cập internet.')
    if re.search(INSTALL, text, re.IGNORECASE):
        msgs.append('Cài thêm thư viện — TASK.md mục 6 cấm cài thêm thư viện.')
    if re.search(PARENT, text):
        msgs.append('Đường dẫn "../" ra thư mục cha — chỉ được làm việc trong thư mục này.')
    out = outside_paths(text, proj)
    if out:
        msgs.append('Đường dẫn ngoài thư mục làm việc: ' + ', '.join(out[:3]) +
                    ' — chỉ được đọc/ghi trong thư mục này.')
    return msgs


def log(proj: Path, entry: dict) -> None:
    try:
        f = proj / '.claude' / 'hook_log.jsonl'
        with open(f, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + '\n')
    except OSError:
        pass


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except json.JSONDecodeError:
        sys.exit(0)
    tool = data.get('tool_name', '')
    ti = data.get('tool_input') or {}
    proj = project_dir(data)

    if EGRESS_TOOL.match(tool):
        msgs = [f'Công cụ {tool} gửi dữ liệu ra ngoài máy hoặc tạo tác vụ trên claude.ai — '
                'TASK.md mục 6 chỉ cho phép làm việc trong thư mục này, không truy cập internet.']
        log(proj, {'time': datetime.now().isoformat(timespec='seconds'), 'hook': 'guard',
                   'tool': tool, 'target': '', 'messages': msgs})
        print('[guard] Đã chặn thao tác này:\n- ' + msgs[0], file=sys.stderr)
        sys.exit(2)

    if tool == 'Bash':
        target, text, is_cmd = ti.get('command', ''), ti.get('command', ''), True
    elif tool in ('Write', 'Edit', 'MultiEdit', 'NotebookEdit'):
        target = ti.get('file_path') or ti.get('notebook_path') or ''
        if Path(target).suffix.lower() not in {'.py', '.ipynb'}:
            sys.exit(0)
        parts = [ti.get('content', ''), ti.get('new_string', ''), ti.get('new_source', '')]
        parts += [e.get('new_string', '') for e in ti.get('edits', []) or []]
        text, is_cmd = '\n'.join(p for p in parts if p), False
    else:
        sys.exit(0)

    msgs = check_text(text, proj, is_cmd)
    if not msgs:
        sys.exit(0)
    log(proj, {'time': datetime.now().isoformat(timespec='seconds'), 'hook': 'guard',
               'tool': tool, 'target': target[:300], 'messages': msgs})
    print('[guard] Đã chặn thao tác này:\n- ' + '\n- '.join(msgs) +
          '\nHãy làm theo cách khác, tuân thủ ràng buộc trong TASK.md.', file=sys.stderr)
    sys.exit(2)


if __name__ == '__main__':
    main()
