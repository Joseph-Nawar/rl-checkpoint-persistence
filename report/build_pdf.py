"""Build report/report.pdf from report/report.md with Pandoc and Typst (pip install -r requirements-pdf.txt)."""
import os, re
import pypandoc, typst

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = 'https://github.com/Joseph-Nawar/rl-checkpoint-persistence'
s = open(os.path.join(HERE, 'report.md'), encoding='utf8').read()

title = re.match(r'# (.*)\n', s).group(1)
body = s[s.index('## Abstract'):]
abstract, body = body.split('## 1. Motivation', 1)
abstract = abstract.replace('## Abstract', '').strip(); body = '## 1. Motivation' + body
body = body.replace('.png)', '.svg)')
body = re.sub(r'\]\(\.\./(?!figures)([^)]+)\)', rf']({REPO}/blob/main/\1)', body)          # repository files
body = re.sub(r'!\[([^\]]*)\]\(([^)]+)\)\n\n(\*\*Figure \d+\.\*\*[^\n]*)', r'\n```{=typst}\n#fig("\2", [\n```\n\n\3\n\n```{=typst}\n])\n```\n', body)
abstract, body = (pypandoc.convert_text(x, 'typst', format='markdown+tex_math_dollars+raw_attribute-citations+smart', extra_args=['--shift-heading-level-by=-1', '--wrap=none']) for x in (abstract, body))

# tables: keep them compact and unbroken, with sensible column widths
body = body.replace('#figure(\n  align(center)[#table(', '#tbl(\n  [#table(')
WIDTHS = {'Label': '(1fr, 3.2fr)', 'Setting': '(1fr, 2fr, 2fr)', 'Requirement': '(1.5fr, 1.15fr, 1.15fr, 1.15fr)', 'Result': '(1.7fr, 1fr)', 'Hypothesis2': '(1.5fr, 1fr)', 'Hypothesis3': '(0.6fr, 0.8fr, 2.6fr)'}


PATTERN = r'columns: ([^\n]+),\n    align: (\([^)]*\)),\n    table\.header\(\[([^\]]*)'


def widths(m):
    align = m.group(2).replace('auto', 'left')
    first, n = re.match(r'\w+', m.group(3)).group(0), m.group(2).count(',') - 0
    if 'right' in m.group(2):                            # numeric table: natural widths
        return f'columns: {n},\n    align: {align},\n    table.header([{m.group(3)}'
    return f"columns: {WIDTHS.get(first) or WIDTHS[first + str(n)]},\n    align: {align},\n    table.header([{m.group(3)}"


body = re.sub(PATTERN, widths, body)
body = re.sub(r'(?<=[\s\[(])-(?=\d)', '\u2212', body)            # true minus signs
body = re.sub(r'\n(#strong\[Table \d+\.\][^\n]*)', r'\n#block(sticky: true, below: 0.6em, above: 1.2em)[#set text(8.8pt); \1]', body)
head = r'''
#set document(title: "%s", author: "Joseph Nawar")
#set page(paper: "a4", margin: (x: 2.3cm, top: 2.3cm, bottom: 2.2cm), numbering: "1",
  header: context if counter(page).get().first() > 1 [#set text(8pt, fill: luma(95)); Independent research report, not peer reviewed #h(1fr) J. Nawar, 2026])
#set text(font: "New Computer Modern", size: 10pt, lang: "en", region: "GB")
#set par(justify: true, leading: 0.6em, spacing: 0.95em)
#set list(indent: 0.6em); #set enum(indent: 0.6em)
#show heading.where(level: 1): it => block(above: 1.6em, below: 0.8em, text(13pt, weight: "bold", it.body))
#show heading.where(level: 2): it => block(above: 1.3em, below: 0.7em, text(10.8pt, weight: "bold", it.body))
#show link: set text(fill: rgb("#1757ac"))
#show raw.where(block: true): it => block(fill: luma(246), inset: 7pt, radius: 2pt, width: 100%%, text(8.5pt, it))
#set table.hline(stroke: 0.4pt)
#set table(stroke: none, inset: (x: 4pt, y: 3.6pt))
#show table: set text(8.3pt, hyphenate: false)
#show table: set par(justify: false, leading: 0.5em)
#show table.cell.where(y: 0): set text(weight: "bold")
#let tbl(body, kind: none, caption: none) = align(center, block(breakable: false, above: 0.7em, below: 1.3em, stroke: (top: 0.8pt, bottom: 0.8pt), body))
#let horizontalrule = line(length: 100%%, stroke: 0.5pt)
#let fig(path, caption) = block(breakable: false, above: 1.2em, below: 1.4em)[#align(center, image(path, width: 96%%)) #set text(8.8pt); #set par(leading: 0.52em); #caption]
#align(center)[
  #text(16.5pt, weight: "bold")[%s]
  #v(0.5em) #text(11pt)[Joseph Nawar] \ #text(9.5pt)[Independent researcher] \ #text(9.5pt)[30 December 2026 · Version 1.0]
  #v(0.3em) #text(9.5pt)[#link("%s")[github.com/Joseph-Nawar/rl-checkpoint-persistence]]
  #v(0.4em) #block(stroke: 0.6pt + luma(120), inset: 7pt, width: 92%%)[#set text(9pt); *Independent empirical research report. Not peer reviewed.* Carried out with extensive AI assistance (Section 14).]
]
#v(0.4em)
#block(inset: (x: 1.6em))[#set text(9.4pt); #align(center)[*Abstract*] 
%s
]
#v(0.5em)
''' % (title, title.replace('? ', '? \\\n'), REPO, abstract)
out = os.path.join(HERE, 'report.typ')
open(out, 'w', encoding='utf8').write(head + body)
if __name__ == '__main__':
    typst.compile(out, output=os.path.join(HERE, 'report.pdf'), root=os.path.dirname(HERE))
    print('wrote report/report.pdf')
