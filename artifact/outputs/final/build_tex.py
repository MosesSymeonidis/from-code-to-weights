"""Render the manuscript's small Markdown subset to a neutral LaTeX draft."""
from pathlib import Path
import re

root=Path(__file__).resolve().parent
lines=(root/'manuscript.md').read_text().splitlines()
esc={"%":r"\%","&":r"\&","_":r"\_","#":r"\#","²":r"\textsuperscript{2}",
     "³":r"\textsuperscript{3}","·":r"\textperiodcentered{}","×":r"\ensuremath{\times}",
     "–":"--","−":r"\ensuremath{-}"}
def plain(s):
    return ''.join(esc.get(c,c) for c in s)
def inline(s):
    parts=re.split(r'(\[[^\]]+\]\([^)]+\))',s)
    for i in range(1,len(parts),2):
        t,u=re.fullmatch(r'\[([^\]]+)\]\(([^)]+)\)',parts[i]).groups()
        parts[i]=r'\href{'+u+'}{'+plain(t)+'}'
    return ''.join(plain(x) if i%2==0 else x for i,x in enumerate(parts))

buf=[r'\documentclass[11pt]{article}',r'\usepackage[margin=0.9in]{geometry}',
     r'\usepackage[T1]{fontenc}',r'\usepackage{graphicx,tabularx,booktabs}',
     r'\usepackage[hidelinks]{hyperref}',r'\setlength{\parindent}{0pt}',
     r'\setlength{\parskip}{6pt}',r'\emergencystretch=2em',
     r'\title{'+plain(lines[0][2:])+'}',r'\author{}',r'\date{}',
     r'\begin{document}',r'\maketitle']
figures={
  5:('workflow_and_correctness','Circuit workflow and exact Phase 8 decisions by policy.'),
  8:('weighted_performance','Weighted pressure results. Runtime bands resample paired scenarios.'),
  9:('float16_collision','The packed priority collision in binary16.'),
}
abstract=False
i=1
while i<len(lines):
    line=lines[i]
    if line=='## Abstract':
        buf.append(r'\begin{abstract}')
        abstract=True
    elif line.startswith('## '):
        if abstract:
            buf.append(r'\end{abstract}')
            abstract=False
        match=re.match(r'## (\d+)\. (.*)',line)
        if match:
            number=int(match[1])
            if number in figures:
                path,caption=figures[number]
                buf.extend([r'\begin{figure}[htbp]',r'\centering',
                            r'\includegraphics[width=\linewidth]{figures/'+path+'.pdf}',
                            r'\caption{'+caption+'}',r'\end{figure}'])
            buf.append(r'\section{'+plain(match[2])+'}')
    elif line.startswith('|'):
        table=[]
        while i<len(lines) and lines[i].startswith('|'):
            table.append(lines[i].strip('|').split('|'))
            i+=1
        i-=1
        widths=r'@{}p{.26\linewidth}p{.23\linewidth}X@{}' if 'Stored coefficients' in ''.join(table[0]) else r'@{}Xll@{}'
        buf.extend([r'\begin{tabularx}{\linewidth}{'+widths+'}',r'\toprule'])
        buf.append(' & '.join(inline(x.strip()) for x in table[0])+r' \\')
        buf.append(r'\midrule')
        buf.extend(' & '.join(inline(x.strip()) for x in row)+r' \\' for row in table[2:])
        buf.extend([r'\bottomrule',r'\end{tabularx}'])
    else:
        buf.append(inline(line))
    i+=1
buf.append(r'\end{document}')
(root/'manuscript.tex').write_text('\n'.join(buf)+'\n')
