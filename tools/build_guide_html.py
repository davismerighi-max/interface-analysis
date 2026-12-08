"""Render docs/HOW_TO_READ_THE_RESULTS.md to a self-contained HTML file.

The pipeline itself never needs this: step 06 copies whichever of the .md and .html
exist in docs/. Run it after editing the guide (needs `pip install markdown`):

    python tools/build_guide_html.py
"""
import os

import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'docs', 'HOW_TO_READ_THE_RESULTS.md')
DST = os.path.join(HERE, '..', 'docs', 'HOW_TO_READ_THE_RESULTS.html')

CSS = """
body { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; color: #24292f;
       max-width: 920px; margin: 2.5em auto; padding: 0 1.5em; line-height: 1.55; font-size: 15px; }
h1 { border-bottom: 2px solid #d0d7de; padding-bottom: .3em; }
h2 { border-bottom: 1px solid #d0d7de; padding-bottom: .25em; margin-top: 2.2em; }
h3 { margin-top: 1.6em; }
table { border-collapse: collapse; margin: 1em 0; font-size: 13.5px; }
th, td { border: 1px solid #d0d7de; padding: 5px 10px; vertical-align: top; text-align: left; }
th { background: #f6f8fa; }
tr:nth-child(even) td { background: #fbfcfd; }
code { background: #f3f4f6; padding: .1em .35em; border-radius: 4px; font-size: 90%; }
a { color: #0969da; text-decoration: none; } a:hover { text-decoration: underline; }
hr { border: 0; border-top: 1px solid #d0d7de; margin: 2em 0; }
"""


def main():
    text = open(SRC, encoding='utf-8').read()
    body = markdown.markdown(text, extensions=['tables', 'toc', 'sane_lists'])
    html = ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>How to read the results</title>'
            f'<style>{CSS}</style></head><body>\n{body}\n</body></html>\n')
    open(DST, 'w', encoding='utf-8').write(html)
    print(f'wrote {os.path.relpath(DST)}')


if __name__ == '__main__':
    main()
