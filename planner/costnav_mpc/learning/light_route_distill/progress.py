"""Text bars in atomic progress.json snapshots, plus a read-only terminal view."""
from datetime import datetime
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

from .config import save


def bar(completed, total, label='', width=24):
    completed = max(0, int(completed))
    if total is None or total <= 0:
        return f'{label} [{"?"*width}] -- ({completed}, 总量待定)'.strip()
    total = int(total); fraction = min(completed/total, 1.)
    filled = int(width*fraction)
    return f'{label} [{"#"*filled}{"-"*(width-filled)}] {100*fraction:5.1f}% ({completed}/{total})'.strip()


def write_progress(path, report, phase, completed, total, label='', status='running', bars=None):
    line = bar(completed, total, label)
    header = dict(progress_bar=line, progress=dict(phase=phase, completed=int(completed), total=total,
        percent=round(100*min(max(completed, 0)/total, 1.), 2) if total else None, status=status,
        updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')),
        progress_bars=bars or {'current': line})
    body = {k: v for k, v in report.items() if k not in header}
    result = dict(**header, **body)
    save(path, result)
    return result


def stamp_review(root, output=None):
    """Reflect the completed data stage without suggesting training started."""
    root = Path(root); report = json.loads((root/'manifest.json').read_text())
    count = report['actual_windows']; complete = sum(e['complete'] for e in report['episodes'])
    bars = dict(teacher=bar(complete, len(report['episodes']), '教师长路线'),
        data=bar(count, count, '主样本准备'), training=bar(0, 30, '训练轮次（等待数据检查）'))
    if output is not None and (Path(output)/'preflight.json').exists():
        check = json.loads((Path(output)/'preflight.json').read_text())
        bars['preflight'] = bar(int(check['passed']), 1, '接口与梯度检查')
    return write_progress(root/'progress.json', report, 'data_review', count, count,
                          '主样本准备', 'awaiting_data_review', bars)


def display(path, watch=False, interval=1.):
    path = Path(path); previous = None
    while True:
        try:
            text = path.read_text()
            if text != previous:
                data = json.loads(text); progress = data.get('progress', {})
                lines = [f'阶段: {progress.get("phase", "未标注")} | 状态: {progress.get("status", "未知")}']
                lines.extend(data.get('progress_bars', {'current': data.get('progress_bar', '没有进度条')}).values())
                if watch and previous is not None:
                    print('\033[2J\033[H', end='')
                print('\n'.join(lines), flush=True); previous = text
        except FileNotFoundError:
            if not watch:
                raise
        if not watch:
            break
        time.sleep(max(.1, interval))
