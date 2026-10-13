"""Build src_txt/: plain-text editing copies of the rendered .qmd/.md sources (notebooks are edited directly).

  python3 tools/src_txt/qmd2txt.py            # (re)build all; refuses to overwrite a .txt you edited
  python3 tools/src_txt/qmd2txt.py --force F  # rebuild the named source file(s) only, overwriting

Each .txt starts with a `# Source:` line naming the file it mirrors. src_txt/.baseline/ keeps an untouched
copy of every .txt: Henry's edits = diff(.baseline/X, X); Claude applies them to the source, then rebuilds.
Anchors: slides `=== 03.04 · Title ===`, document sections `=== 2.3 · Title ===`, notebook cells
`=== cell 12 · text|code ===`. Never edit the anchor lines.
"""
import json, re, sys, pathlib, shutil

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / 'src_txt'; BASE = OUT / '.baseline'

def mapping():
    m = {}
    for p in sorted(ROOT.glob('lectures/0*_day-*/*.qmd')):
        d = 'day-' + p.parent.name[1]
        m[p] = f'1_lectures/{d}/' + ('00_day-intro-and-wrapper' if p.stem == 'slides' else p.stem)
    for p in sorted(ROOT.glob('extras/*/index.qmd')):
        m[p] = f'2_extras/{p.parent.name}'
    site = {'index.qmd': 'landing-page', 'SYLLABUS.md': 'syllabus', 'README.md': 'repo-readme',
            'readings/01_day-1/READINGS.md': 'readings-day-1', 'readings/02_day-2/READINGS.md': 'readings-day-2',
            'extras/README.md': 'extras-readme', 'lab-series/README.md': 'lab-series-readme',
            'labs/01_day-1/README.md': 'labs-day-1-readme', 'labs/02_day-2/README.md': 'labs-day-2-readme',
            'solutions/README.md': 'solutions-readme', 'interim/README.md': 'interim-readme'}
    for k, v in site.items():
        if (ROOT / k).exists(): m[ROOT / k] = f'0_site/{v}'
    return {p: OUT / (v + '.txt') for p, v in m.items()}

def clean(s):
    s = re.sub(r'\[(\w+)\]\{\.tier[^}]*\}', lambda m: m.group(1).capitalize() + ':', s)
    s = re.sub(r'\[([^\]]*)\]\{[^}]*\}', r'\1', s)                    # [text]{.emph}
    s = re.sub(r'\*\*(.+?)\*\*', r'\1', s)
    s = re.sub(r'(?<![\w*$\\])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', r'\1', s)
    s = re.sub(r'\[-?@sec-([\w-]+)\]', r'(→\1)', s)                    # cross-refs
    return s

CALLOUT = [('try-it', 'TRY IT'), ('skipped', 'SKIPPED'), ('callout-important', 'KEY POINT'),
           ('callout-warning', 'WARNING'), ('callout-tip', 'TIP'), ('callout-note', 'NOTE')]

def body(lines, prefix, slide_mode, nb=False):
    out, stack, code = [], [], None
    c1 = int(prefix) if prefix.isdigit() else 0; c2 = 0; comment = False
    for ln in lines:
        if code:
            if ln.startswith('```'):
                if code == 'show': out.append('    [end code]')
                code = None
            elif code == 'show': out.append('    ' + ln)
            continue
        if comment:
            out.append('  ' + ln.replace('-->', '').rstrip()); comment = '-->' not in ln
            if not comment: out.append('(end note)')
            continue
        if ln.startswith('```{python}') or ln.startswith('```{r}'):
            code = 'hide'; out.append('[PLOT: generated chart — code stays in the source]'); continue
        if ln.startswith('```'):
            code = 'show'; out.append('    [code]'); continue
        il = re.match(r'^\s*<details>\s*<summary>(.*?)</summary>(.*)</details>\s*$', ln)
        if il: out.append(f'[{re.sub(r"<[^>]+>", "", il.group(1)).upper()} (folded)] ' + clean(il.group(2).strip())); continue
        d = re.match(r'^\s*<details>\s*(<summary>(.*?)</summary>)?\s*$', ln)
        if d: out.append('[SOLUTION (folded)' + (': ' + re.sub(r'<[^>]+>', '', d.group(2)) if d.group(2) else '') + ']'); continue
        sm = re.match(r'^\s*<summary>(.*?)</summary>\s*$', ln)
        if sm and out and out[-1].startswith('[SOLUTION'): out[-1] = '[SOLUTION (folded): ' + re.sub(r'<[^>]+>', '', sm.group(1)) + ']'; continue
        if re.match(r'^\s*</details>\s*$', ln): out.append('[end solution]'); continue
        if ln.startswith('{{< include'):
            out.append('[includes: ' + ln.split()[2] + ']'); continue
        m = re.match(r'^(:{3,})\s*(\{.*\})?\s*$', ln)
        if m:
            a = m.group(2)
            if a is None:
                k = stack.pop() if stack else ('plain', '')
                if k[0] == 'fold': out.append('--- end go deeper ---')
                elif k[0] == 'box': out.append(f'[end {k[1].lower()}]')
                elif k[0] == 'vis': out.append('[end handout only]')
                elif k[0] == 'expl': out.append('--- end explanation ---')
                continue
            t = re.search(r'title="([^"]*)"', a); t = clean(t.group(1)) if t else ''
            if '.explanation' in a: stack.append(('expl', '')); out += ['', '--- EXPLANATION ---']; continue
            if '.notes' in a: stack.append(('notes', '')); out += ['', 'SAY:']; continue
            if '.go-deeper' in a: stack.append(('fold', '')); out += ['', f'--- GO DEEPER: {t} ---']; continue
            if '.map' in a: stack.append(('map', '')); continue
            if 'content-visible' in a: stack.append(('vis', '')); out.append('[handout only]'); continue
            if 'callout' in a:
                lab = next(v for k, v in CALLOUT if k in a)
                if 'collapse="true"' in a: lab += ' (folded)'
                stack.append(('box', lab.split(' (')[0])); out.append(f'[{lab}' + (f': {t}' if t else '') + ']'); continue
            stack.append(('plain', '')); continue
        if stack and stack[-1][0] == 'map': continue
        h = re.match(r'^(#{1,6})\s+(.*?)\s*(\{[^}]*\})?\s*$', ln)
        if h:
            lvl, title = len(h.group(1)), clean(h.group(2))
            if nb: out.append(('■ ' if lvl <= 2 else '▸ ') + title); continue
            if lvl == 1 and slide_mode: out += [title.upper(), '=' * 60]; continue
            if lvl == 1: c1 += 1; c2 = 0; out += ['', f'=== {c1} · {title.upper()} ===']; continue
            if lvl == 2:
                c2 += 1; a = f'{prefix}.{c2:02d}' if slide_mode else (f'{c1}.{c2}' if c1 else f'{c2}')
                out += ['', f'=== {a} · {title} ===']; continue
            out += ['', '▸ ' + title]; continue
        f = re.match(r'^!\[(.*)\]\(([^)]*)\)', ln)
        if f: out += ['', f'[FIGURE {pathlib.Path(f.group(2)).name}: {clean(f.group(1))}]']; continue
        c = re.match(r'^\s*<!--\s*(.*?)\s*(-->)?\s*$', ln)
        if c:
            t = c.group(1)
            if not c.group(2): comment = True; out.append('(note in source: ' + t); continue
            out.append(f'[FIGURE TO MAKE: {t[7:].strip()}]' if t.startswith('FIGURE:') else f'(stage direction: {t})'); continue
        out.append(clean(ln))
    return out

def yaml_split(text):
    if text.startswith('---\n'):
        end = text.index('\n---', 4); y = text[4:end]; rest = text[end + 4:].lstrip('\n')
        meta = {k: v.strip().strip('"') for k, v in re.findall(r'^(title|subtitle):\s*(.*)$', y, re.M)}
        return meta, rest
    return {}, text

def convert(src):
    rel = src.relative_to(ROOT)
    head = [f'# Source: {rel}', '# Edit freely. Keep every === anchor line. Notes for Claude: start a line with >>', '']
    if src.suffix == '.ipynb':
        nb = json.loads(src.read_text()); out = []
        for i, cell in enumerate(nb['cells'], 1):
            s = ''.join(cell['source']); kind = 'code' if cell['cell_type'] == 'code' else 'text'
            out += ['', f'=== cell {i:02d} · {kind} ===']
            out += (['    ' + l for l in s.splitlines()] if kind == 'code' else body(s.splitlines(), '', False, nb=True))
    else:
        meta, rest = yaml_split(src.read_text())
        out = [f'TITLE: {meta["title"]}'] if 'title' in meta else []
        if 'subtitle' in meta: out.append(f'SUBTITLE: {meta["subtitle"]}')
        blk = src.stem.split('_')[0]
        slide = src.parent.parent.name == 'lectures' and blk.isdigit()
        out += body(rest.splitlines(), blk if slide else '', slide)
    txt = '\n'.join(head + out)
    return re.sub(r'\n{3,}', '\n\n', txt).rstrip() + '\n'

if __name__ == '__main__':
    force = '--force' in sys.argv
    only = {(ROOT / a).resolve() for a in sys.argv[1:] if not a.startswith('--')}
    done = skipped = 0
    for src, dst in mapping().items():
        if only and src.resolve() not in only: continue
        b = BASE / dst.relative_to(OUT)
        if dst.exists() and b.exists() and dst.read_text() != b.read_text() and not force:
            print('SKIP (has unpropagated edits):', dst.relative_to(ROOT)); skipped += 1; continue
        dst.parent.mkdir(parents=True, exist_ok=True); b.parent.mkdir(parents=True, exist_ok=True)
        t = convert(src); dst.write_text(t); b.write_text(t); done += 1
    print(f'{done} written, {skipped} skipped')
