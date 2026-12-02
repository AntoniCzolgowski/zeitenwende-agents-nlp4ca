"""Turn the old Wikipedia revisions (raw wikitext) into plain text by section.
Usage: python3 -I build_wikipedia_text.py WIKI_DIR OUT.json"""
import sys, json, re, os
sys.path.insert(0, '/usr/local/lib/python3/dist-packages')
import mwparserfromhell as mw
wdir, outp = sys.argv[1], sys.argv[2]
DROP = re.compile(r'^(einzelnachweise|weblinks|literatur|siehe auch|schriften|veröffentlichungen|publikationen|filme|filmografie|anmerkungen|quellen|werke|auszeichnungen|rezeption in den medien|kabinette|trivia|dokumentarfilme|hörfunk|podcast)', re.I)
YEAR_LATE = re.compile(r'\b(202[3-9]|20[3-9]\d)\b')
idx = json.load(open(os.path.join(wdir, 'index.json'), encoding='utf-8'))
out = []
for rec in idx:
    raw = open(os.path.join(wdir, rec['id'] + '.wikitext'), encoding='utf-8').read()
    code = mw.parse(raw)
    secs = []
    for sec in code.get_sections(levels=[2], include_lead=True, flat=False):
        heads = sec.filter_headings()
        title = heads[0].title.strip_code().strip() if heads and heads[0].level == 2 else 'Einleitung'
        if DROP.match(title): continue
        for tag in sec.ifilter_tags(matches=lambda n: str(n.tag).lower() in ('ref', 'gallery', 'table')):
            try: sec.remove(tag)
            except Exception: pass
        text = sec.strip_code(normalize=True, collapse=True)
        text = re.sub(r'\[\[(Datei|File|Bild|Kategorie):[^\]]*\]\]', '', text)
        lines = [l.strip() for l in text.split('\n')]
        lines = [l for l in lines if l and not l.startswith(('Kategorie:', 'Datei:', 'mini|', 'miniatur|', '|', '!', '{', '}')) and not re.match(r'^(mini|miniatur|hochkant|links|rechts)\|', l)]
        if lines and lines[0].strip('= ') == title: lines = lines[1:]
        body = '\n'.join(lines).strip()
        if len(body.split()) >= 8: secs.append({'title': title, 'text': body, 'words': len(body.split())})
    late = sorted(set(YEAR_LATE.findall(' '.join(s['text'] for s in secs))))
    out.append({'id': rec['id'], 'title': rec['title'], 'revid': rec['revid'], 'timestamp': rec['timestamp'], 'url': rec['url'], 'sections': secs,
                'words': sum(s['words'] for s in secs), 'years_after_2022_in_text': late})
    print(f"{rec['id']} | {rec['title']} | rev {rec['timestamp']} | {sum(s['words'] for s in secs)} words | sections: {[ (s['title'], s['words']) for s in secs][:9]} | later years: {late}")
json.dump(out, open(outp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
