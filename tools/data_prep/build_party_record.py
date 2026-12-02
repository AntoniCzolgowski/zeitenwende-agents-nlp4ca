"""Party record before the invasion: Bundestag speeches of the 20th term, sittings 1 to 18
(26 Oct 2021 to 18 Feb 2022), reduced to the passages on Russia and Ukraine.
Usage: python3 -I build_party_record.py WP20_DIR MDB_STAMMDATEN.XML OUT.json"""
import sys, json, re, glob, os, datetime, collections
import xml.etree.ElementTree as ET
wp_dir, stamm, outp = sys.argv[1:4]
CORE = re.compile(r'ukrain|russland|russisch|russe|putin|nord stream|nordstream|krim\b|donbas|kiew|moskau|waffenlieferung|minsk|kreml', re.I)
GROUPS = {'SPD': 'SPD', 'CDU/CSU': 'CDU/CSU', 'BÜNDNIS 90/DIE GRÜNEN': 'BÜNDNIS 90/DIE GRÜNEN', 'FDP': 'FDP', 'AfD': 'AfD', 'DIE LINKE': 'DIE LINKE'}
def txt(e): return re.sub(r'\s+', ' ', ''.join(e.itertext())).strip().replace('\xa0', ' ')
def dd(s):
    s = (s or '').strip()
    if not s: return None
    a, b, c = s.split('.'); return datetime.date(int(c), int(b), int(a))
# group of members of the government on a given day, from the master data
root = ET.parse(stamm).getroot()
frak_of = {}
for m in root.findall('MDB'):
    for wp in m.find('WAHLPERIODEN').findall('WAHLPERIODE'):
        if wp.findtext('WP') != '20': continue
        for ins in wp.find('INSTITUTIONEN').findall('INSTITUTION'):
            if ins.findtext('INSART_LANG') == 'Fraktion/Gruppe' and (dd(ins.findtext('MDBINS_VON')) or datetime.date(2021, 10, 26)) <= datetime.date(2022, 2, 27):
                frak_of.setdefault(m.findtext('ID'), ins.findtext('INS_LANG'))
def norm_group(name):
    n = (name or '').upper()
    if 'SOZIALDEMOKRAT' in n or n == 'SPD': return 'SPD'
    if 'CHRISTLICH' in n or 'CDU' in n: return 'CDU/CSU'
    if 'GRÜNEN' in n: return 'BÜNDNIS 90/DIE GRÜNEN'
    if 'FREIEN DEMOKRAT' in n or n == 'FDP': return 'FDP'
    if 'ALTERNATIVE' in n or n == 'AFD': return 'AfD'
    if 'LINKE' in n: return 'DIE LINKE'
    return None
records = []
for f in sorted(glob.glob(os.path.join(wp_dir, '*.xml'))):
    r = ET.parse(f).getroot()
    date = dd(r.attrib['sitzung-datum']); nr = int(r.attrib['sitzung-nr'])
    assert date < datetime.date(2022, 2, 24), f
    for top in r.find('sitzungsverlauf').findall('tagesordnungspunkt'):
        for rede in top.findall('rede'):
            main, current, paras = None, None, []
            for c in rede:
                if c.tag == 'p' and c.attrib.get('klasse') == 'redner':
                    red = c.find('redner'); nm = red.find('name')
                    info = {'id': red.attrib.get('id'), 'name': ' '.join(x for x in [nm.findtext('vorname'), nm.findtext('nachname')] if x),
                            'fraktion': (nm.findtext('fraktion') or '').replace('\xa0', ' ').strip(), 'rolle': (nm.findtext('rolle/rolle_lang') or '').strip()}
                    if main is None: main = info
                    current = 'main' if info['id'] == main['id'] else 'other'
                elif c.tag == 'name': current = 'chair'
                elif c.tag == 'p' and current == 'main':
                    t = txt(c)
                    if t: paras.append(t)
            if main is None or not paras: continue
            group = norm_group(main['fraktion']) or norm_group(frak_of.get(main['id']))
            hits = [i for i, p in enumerate(paras) if CORE.search(p)]
            n_hits = sum(len(CORE.findall(p)) for p in paras)
            records.append({'sitting': nr, 'date': date.isoformat(), 'top': top.attrib.get('top-id'), 'rede_id': rede.attrib.get('id'),
                            'speaker_id': main['id'], 'speaker': main['name'], 'rolle': main['rolle'], 'group': group,
                            'n_words': sum(len(p.split()) for p in paras), 'n_hits': n_hits, 'hit_pars': [paras[i] for i in hits]})
rel = [x for x in records if x['n_hits'] >= 3 and x['group']]
by = collections.defaultdict(list)
for x in rel: by[x['group']].append(x)
print('speeches parsed:', len(records), '| with a group:', sum(1 for x in records if x['group']), '| on Russia or Ukraine (3+ hits):', len(rel))
for g in ['SPD', 'CDU/CSU', 'BÜNDNIS 90/DIE GRÜNEN', 'FDP', 'AfD', 'DIE LINKE']:
    xs = sorted(by[g], key=lambda x: x['date'], reverse=True)
    w = sum(len(p.split()) for x in xs for p in x['hit_pars'])
    print(f"{g}: {len(xs)} speeches, {w} words in passages, dates {xs[-1]['date'] if xs else '-'} to {xs[0]['date'] if xs else '-'}, speakers {len(set(x['speaker'] for x in xs))}")
dates = collections.Counter(x['date'] for x in rel)
print('by date:', dict(sorted(dates.items())))
json.dump({'source': 'https://dserver.bundestag.de/btp/20/20001.xml to 20018.xml', 'rule': 'speeches with 3 or more keyword hits; passages = paragraphs with a hit',
           'keywords': CORE.pattern, 'speeches': sorted(rel, key=lambda x: (x['date'], x['rede_id']))}, open(outp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
