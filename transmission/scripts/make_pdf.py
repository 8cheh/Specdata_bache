"""Render the analysis report (Markdown) to a print-ready PDF via Edge headless."""
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
MD = ROOT / 'transmission_spectra_analysis.md'
HTML = ROOT / 'report.html'
PDF = ROOT / 'transmission_spectra_analysis.pdf'
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')

CSS = """
@page { size: A4; margin: 18mm 16mm 16mm 16mm; }
body { font-family: 'Microsoft YaHei', 'Segoe UI', sans-serif; font-size: 10.5pt;
       line-height: 1.65; color: #1a1a1a; max-width: 178mm; margin: 0 auto; }
h1 { font-size: 19pt; margin: 0 0 2mm; color: #12395c; letter-spacing: .5px; }
h2 { font-size: 13pt; margin: 8mm 0 2.5mm; padding-bottom: 1.2mm;
     border-bottom: 1.2px solid #12395c; color: #12395c; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 5mm 0 1.5mm; color: #17456e; page-break-after: avoid; }
p, li { orphans: 2; widows: 2; }
table { border-collapse: collapse; width: 100%; font-size: 7.6pt; margin: 3mm 0 4mm;
        page-break-inside: auto; }
th { background: #12395c; color: #fff; font-weight: 600; padding: 1.2mm 1mm; text-align: center; }
thead { display: table-header-group; }
td { border-bottom: .4px solid #c8d2dc; padding: 1mm; text-align: center; }
tr:nth-child(even) td { background: #f4f7fa; }
tr { page-break-inside: avoid; }
img { max-width: 100%; display: block; margin: 2mm auto 4mm; page-break-inside: avoid; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #eef2f6;
       padding: 0 .6mm; border-radius: 2px; }
hr { border: none; border-top: .6px solid #c8d2dc; margin: 6mm 0; }
strong { color: #0d2f4d; }
ul, ol { padding-left: 6mm; }
li { margin: .8mm 0; }
.meta { color: #5b6b7a; font-size: 9pt; border-left: 3px solid #12395c;
        padding: 2mm 3mm; background: #f4f7fa; margin: 0 0 6mm; }
.meta p { margin: .6mm 0; }
"""


def main():
    if not MD.exists():
        sys.exit(f'missing {MD}')
    text = MD.read_text(encoding='utf-8')
    body = markdown.markdown(text, extensions=['tables', 'fenced_code', 'sane_lists'])
    html = (f'<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
            f'<title>薄膜材料透射光谱分析报告</title><style>{CSS}</style></head>'
            f'<body>{body}</body></html>')
    if not EDGE.exists():
        sys.exit(f'Edge not found at {EDGE}')
    # keep the HTML next to the figures so relative image paths resolve
    try:
        HTML.write_text(html, encoding='utf-8')
        page = HTML
    except OSError as exc:
        print('note: cannot write report.html, using temp copy:', exc)
        page = Path(tempfile.mkdtemp()) / 'report.html'
        page.write_text(html, encoding='utf-8')
    cmd = [str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer',
           f'--print-to-pdf={PDF}', page.as_uri()]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0 or not PDF.exists():
        sys.exit(f'Edge failed ({res.returncode}): {res.stderr[-800:]}')
    print(f'wrote {PDF} ({PDF.stat().st_size / 1024:.0f} kB)')


if __name__ == '__main__':
    main()
