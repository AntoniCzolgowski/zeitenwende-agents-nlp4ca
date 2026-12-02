"""Parse Plenarprotokoll 20/19 (Bundestag open data XML) into one record per speech.
Usage: python3 -I parse_protocol.py IN.xml OUT_DIR"""
import sys, json, re, csv, os
import xml.etree.ElementTree as ET

src, out = sys.argv[1], sys.argv[2]
root = ET.parse(src).getroot()
sv = root.find('sitzungsverlauf')
top = sv.find('tagesordnungspunkt')

def txt(e):
    return re.sub(r'\s+', ' ', ''.join(e.itertext())).strip()

def redner_info(red):
    nm = red.find('name')
    d = {'id': red.attrib.get('id')}
    for tag in ('titel', 'vorname', 'nachname', 'fraktion', 'namenszusatz', 'ortszusatz'):
        el = nm.find(tag)
        if el is not None and (el.text or '').strip():
            d[tag] = el.text.strip().replace('\xa0', ' ')
    rolle = nm.find('rolle')
    if rolle is not None:
        rl = rolle.find('rolle_lang')
        if rl is not None and (rl.text or '').strip():
            d['rolle'] = rl.text.strip()
    return d

PARTIES = ['SPD', 'CDU/CSU', 'BÜNDNIS 90/DIE GRÜNEN', 'FDP', 'AfD', 'DIE LINKE', 'LINKEN']
def reaction_kind(s):
    s2 = s.lower()
    kinds = []
    for k, pat in [('beifall', 'beifall'), ('zuruf', 'zuruf'), ('lachen', 'lachen'), ('widerspruch', 'widerspruch'),
                   ('heiterkeit', 'heiterkeit'), ('unruhe', 'unruhe')]:
        if pat in s2:
            kinds.append(k)
    if not kinds and ']: ' in s:
        kinds.append('zwischenruf')
    return kinds

speeches = []
for n, rede in enumerate(top.findall('rede')):
    main = None
    current = None  # 'main', 'chair', or other redner id
    paras, reactions, others = [], [], []
    for c in rede:
        if c.tag == 'p' and c.attrib.get('klasse') == 'redner':
            red = c.find('redner')
            info = redner_info(red)
            if main is None:
                main = info
            current = 'main' if info['id'] == main['id'] else info['id']
            continue
        if c.tag == 'name':
            current = 'chair'
            continue
        if c.tag == 'p':
            t = txt(c)
            if not t:
                continue
            if current == 'main':
                paras.append(t)
            else:
                others.append({'speaker': current, 'text': t})
        elif c.tag == 'kommentar':
            t = txt(c).replace('\xa0', ' ')
            reactions.append({'after_par': len(paras), 'during': current, 'text': t, 'kinds': reaction_kind(t),
                              'parties': [p for p in PARTIES if p in t]})
    text = '\n'.join(paras)
    speeches.append({'order': n, 'rede_id': rede.attrib.get('id'), 'speaker': main,
                     'n_par': len(paras), 'n_words': len(text.split()), 'text': text,
                     'reactions': reactions, 'other_turns': others})

os.makedirs(out, exist_ok=True)
meta = {k: root.attrib.get(k) for k in ('wahlperiode', 'sitzung-nr', 'sitzung-datum', 'sitzung-start-uhrzeit', 'sitzung-ende-uhrzeit')}
with open(os.path.join(out, 'speeches_20_19.json'), 'w', encoding='utf-8') as f:
    json.dump({'meta': meta, 'source': 'https://dserver.bundestag.de/btp/20/20019.xml', 'speeches': speeches}, f, ensure_ascii=False, indent=1)
with open(os.path.join(out, 'speeches_20_19_table.csv'), 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f)
    w.writerow(['order', 'rede_id', 'speaker_id', 'name', 'fraktion', 'rolle', 'words', 'paragraphs', 'reactions', 'beifall', 'other_turns'])
    for s in speeches:
        sp = s['speaker']
        w.writerow([s['order'], s['rede_id'], sp['id'], (sp.get('vorname', '') + ' ' + sp.get('nachname', '')).strip(),
                    sp.get('fraktion', ''), sp.get('rolle', ''), s['n_words'], s['n_par'], len(s['reactions']),
                    sum('beifall' in r['kinds'] for r in s['reactions']), len(s['other_turns'])])
# top-level text outside speeches (chair, votes)
frame = []
for c in list(sv.find('sitzungsbeginn')) + [c for c in top if c.tag != 'rede'] + list(sv.find('sitzungsende') or []):
    if c.tag in ('p', 'kommentar', 'name'):
        t = txt(c)
        if t:
            frame.append({'tag': c.tag, 'klasse': c.attrib.get('klasse', ''), 'text': t})
with open(os.path.join(out, 'frame_20_19.json'), 'w', encoding='utf-8') as f:
    json.dump(frame, f, ensure_ascii=False, indent=1)
print(meta)
tot = 0
for s in speeches:
    sp = s['speaker']; tot += s['n_words']
    print(f"{s['order']:2d} {sp.get('vorname','')} {sp.get('nachname','')} | {sp.get('fraktion', sp.get('rolle',''))} | {s['n_words']} words | {len(s['reactions'])} reactions | other turns {len(s['other_turns'])}")
print('total words in speeches:', tot, '| frame items:', len(frame))
