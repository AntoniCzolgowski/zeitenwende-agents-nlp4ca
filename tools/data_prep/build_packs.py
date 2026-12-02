"""Build one context pack per speaker for the replay of Plenarprotokoll 20/19.
Every piece of text in a pack is dated before 27 Feb 2022, 11:00 (CET).
Usage: python3 -I build_packs.py DATA_DIR OUT.json"""
import sys, json, re, os
d, outp = sys.argv[1], sys.argv[2]
J = lambda n: json.load(open(os.path.join(d, n), encoding='utf-8'))
speeches = J('speeches_20_19.json')['speeches']
bios = {b['id']: b for b in J('bios_20_19.json')}
wiki = {w['id']: w for w in J('wikipedia_20220227.json')}
record = J('party_record_wp20.json')['speeches']
frame = J('frame_20_19.json')
B_BIO, B_WIKI, B_PARTY, B_MORNING = 150, 700, 900, 900
FOREIGN = re.compile(r'Russland|russisch|Ukrain|NATO|Bundeswehr|Verteidigung|Außenpolitik|Nord Stream|Sanktion|Rüstung|Waffen|Putin|Krim|Energie|Gas\b|Sicherheitspolitik|Europa', re.I)
def words(t): return len(t.split())
def cut(t, n):
    """Cut a text to at most n words at a sentence end."""
    w = t.split()
    if len(w) <= n: return t.strip()
    s = ' '.join(w[:n])
    m = max(s.rfind('. '), s.rfind('! '), s.rfind('? '), s.rfind('; '))
    return (s[:m + 1] if m > len(s) * 0.5 else s + ' …').strip()
def take(paras, budget):
    out, left = [], budget
    for p in paras:
        if left < 25: break
        p2 = cut(p, left); out.append(p2); left -= words(p2)
    return out
GROUP_OF = {'Fraktion der Sozialdemokratischen Partei Deutschlands': 'SPD', 'Fraktion BÜNDNIS 90/DIE GRÜNEN': 'BÜNDNIS 90/DIE GRÜNEN',
            'Fraktion der Freien Demokratischen Partei': 'FDP'}
def group_of(sp, bio):
    if sp.get('fraktion'): return 'fraktionslos' if sp['fraktion'] == 'Fraktionslos' else sp['fraktion']
    if bio.get('fraktion_stammdaten') in GROUP_OF: return GROUP_OF[bio['fraktion_stammdaten']]
    if sp['id'] == '999990082': return 'SPD'      # Woidke, not a member of the Bundestag; party from his Wikipedia article of 31 Jan 2022
    raise SystemExit('no group for ' + str(sp))
def wiki_text(w, budget):
    secs = w['sections']
    lead = [s for s in secs if s['title'] == 'Einleitung']
    pos = [s for s in secs if re.search(r'position', s['title'], re.I)]
    rest = [s for s in secs if s not in lead and s not in pos and not re.search(r'kontrovers|kritik|privat|mitglied|auszeichn|rezeption|dokument|wikipedia|sonstig|familie|schriftsteller|millionär', s['title'], re.I)]
    out = take([p for s in lead for p in s['text'].split('\n')], min(140, budget))
    left = budget - sum(map(words, out))
    pos_par = [p for s in pos for p in s['text'].split('\n') if words(p) >= 12]
    pos_par = [p for p in pos_par if FOREIGN.search(p)] + [p for p in pos_par if not FOREIGN.search(p)]
    got = take(pos_par, int(left * (0.6 if rest else 1.0))) if pos_par else []
    left -= sum(map(words, got))
    rest_par = [p for s in rest for p in s['text'].split('\n') if words(p) >= 12]
    got2 = take(rest_par, left)
    return '\n'.join(out + got2 + got)
def party_text(group, own_id, budget):
    xs = sorted([x for x in record if x['group'] == group and x['speaker_id'] != own_id], key=lambda x: (x['date'], x['n_hits']), reverse=True)
    out, left, used = [], budget, []
    for x in xs:
        if left < 60: break
        ps = sorted(x['hit_pars'], key=lambda p: -len(FOREIGN.findall(p)))[:2]
        txt = cut(' '.join(ps), min(130, left))
        dd = x['date'][8:10] + '.' + x['date'][5:7] + '.' + x['date'][0:4]
        out.append(f"{x['speaker']} ({group}) am {dd} im Bundestag: {txt}")
        left -= words(txt) + 8; used.append(x['rede_id'])
    return '\n'.join(out), used
ev = wiki['EVENT']
def morning_text(budget):
    sec = {s['title']: s['text'].split('\n') for s in ev['sections']}
    out = take(sec['Einleitung'], 150)
    ger = [p for t in ('Gegenmaßnahmen', 'Reaktionen') for p in sec[t] if re.search(r'Deutsch|Bundes|SWIFT|Baerbock|Scholz|NATO|EU\b|Sanktion', p) and words(p) >= 8]
    verlauf = [p for p in sec['Verlauf'] if words(p) >= 8]
    out += take(verlauf, 330) + take(ger, budget - 150 - 330)
    return '\n'.join(out)
chair = [x['text'] for x in frame if x['tag'] == 'p']
i0 = chair.index('Meine Damen und Herren! Liebe Kolleginnen und Kollegen! Die Sitzung ist eröffnet. Guten Morgen!')
i1 = [i for i, t in enumerate(chair) if t.startswith('Das Wort zur Abgabe einer Regierungserklärung')][0]
chair_opening = '\n'.join(chair[i0:i1 + 1])
agents = []
for s in speeches:
    sp = s['speaker']; b = bios[sp['id']]; g = group_of(sp, b)
    name = b['name']
    office = sp.get('rolle') or ('Mitglied des Deutschen Bundestages' + ('' if g == 'fraktionslos' else f', Fraktion {g}'))
    pt, used = party_text(g, sp['id'], B_PARTY) if g != 'fraktionslos' else ('', [])
    w = wiki[sp['id']]
    agents.append({'id': sp['id'], 'order': s['order'], 'name': name, 'group': g, 'office': office, 'is_mdb': sp['id'] != '999990082',
                   'real_words': s['n_words'], 'bio': cut(b['bio_de'], B_BIO), 'wiki': wiki_text(w, B_WIKI),
                   'wiki_source': {'title': w['title'], 'revid': w['revid'], 'timestamp': w['timestamp'], 'url': w['url']},
                   'party_record': pt, 'party_record_speeches': used})
pack = {'sitting': {'date': '2022-02-27', 'start': '11:00', 'protocol': 'Plenarprotokoll 20/19', 'source': 'https://dserver.bundestag.de/btp/20/20019.xml'},
        'scene': ('Es ist Sonntag, der 27. Februar 2022, 11.00 Uhr. Der Deutsche Bundestag tritt in Berlin zu einer Sondersitzung zusammen '
                  '(19. Sitzung der 20. Wahlperiode). Einziger Tagesordnungspunkt: Abgabe einer Regierungserklärung durch den Bundeskanzler zur aktuellen Lage, '
                  'danach 150 Minuten Aussprache. Zur Abstimmung liegen mehrere Entschließungsanträge vor.'),
        'chair_opening': chair_opening,
        'morning': morning_text(B_MORNING),
        'morning_source': {'title': ev['title'], 'revid': ev['revid'], 'timestamp': ev['timestamp'], 'url': ev['url']},
        'budgets_words': {'bio': B_BIO, 'wiki': B_WIKI, 'party_record': B_PARTY, 'morning': B_MORNING},
        'agents': agents}
json.dump(pack, open(outp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('chair opening', words(chair_opening), 'words | morning', words(pack['morning']), 'words')
for a in agents:
    print(f"{a['order']:2d} {a['name'][:28]:28s} {a['group'][:12]:12s} real {a['real_words']:5d} | bio {words(a['bio']):3d} wiki {words(a['wiki']):3d} party {words(a['party_record']):3d} ({len(a['party_record_speeches'])} speeches)")
late = re.findall(r'\b(202[3-9])\b', json.dumps(pack, ensure_ascii=False))
print('years 2023+ anywhere in the packs:', sorted(set(late)))
