#!/usr/bin/env python3
"""Rebuild the reviewable output examples, using the normal public renderer."""
import json
from pathlib import Path
import string

import hw_write
from studio_server import EXAMPLES

ROOT = Path(__file__).resolve().parent


def main():
    out = ROOT / 'output'
    out.mkdir(exist_ok=True)
    showcase = {'header': {'name': 'Lou Sio Tong', 'course': 'Mathematics and physics'},
                'items': EXAMPLES['math']['items'] + [
                    {**it, 'id': str(i + 4)} for i, it in enumerate(EXAMPLES['graph']['items'])]}
    repeats = {'header': {'course': 'Handwriting variation'}, 'items': []}
    for title, letters in [('Lowercase', string.ascii_lowercase), ('Uppercase', string.ascii_uppercase), ('Numbers', string.digits)]:
        lines = [r'\text{%s}' % title]
        for n in range(0, len(letters), 5):
            lines.append(r'\quad '.join(' '.join(c * 3) for c in letters[n:n+5]))
        repeats['items'].append({'id': '', 'lines': lines})
    repeats['items'].append({'id': '', 'lines': [r'\text{the answer the answer the answer}',
                           r'\text{the result is reliable. the result is reliable.}',
                           r'\text{The quick brown fox jumps over the lazy dog.}']})
    worksheet = {'header': {'name': 'Lou Sio Tong', 'class': 'A1', 'date': '2026-09-28'},
                 'items': [{'id': str(i + 1), 'lines': [value]} for i, value in enumerate(
                     ['27', '63', '12', '8x', '11', '30', 'x=19', '40'])]}
    multipage = {'header': {'course': 'Multi-page layout check'}, 'items': [
        {'id': str(i + 1), 'lines': [r'y_{0}=\frac{x^{2}+%d}{y+1}' % (i + 1),
                                    r'\text{The answer is written on the next available line.}']}
        for i in range(24)]}
    reports = {}
    for name, data, mode in [('Handwrite_Showcase', showcase, 'page'),
                              ('Handwrite_Repetitions', repeats, 'page'),
                              ('Handwrite_Worksheet', worksheet, 'sheet'),
                              ('Handwrite_Multipage', multipage, 'page')]:
        answers = ROOT / 'samples' / (name + '.json')
        answers.write_text(json.dumps(data, indent=2), encoding='utf-8')
        options = dict(answers=str(answers), out=str(out / (name + '.pdf')),
                       preview=str(out / (name + '.png')), seed=28, variation=1.0)
        if mode == 'sheet':
            report = hw_write.write_sheet(str(ROOT / 'samples' / 'worksheet_blank.pdf'), **options)
        else:
            report = hw_write.write_page(**options)
        reports[name] = report
        (out / (name + '.report.json')).write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(name, 'pages=', report['pages'], 'warnings=', report['warnings'], flush=True)
    (ROOT / 'quality' / 'demo-results.json').write_text(json.dumps(reports, indent=2), encoding='utf-8')
    if any(report['warnings'] for report in reports.values()):
        raise SystemExit('Review output warnings before accepting the demos')


if __name__ == '__main__':
    main()
