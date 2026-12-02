"""Build German bios of the speakers of Plenarprotokoll 20/19 from the Bundestag MdB-Stammdaten,
cut at the day of the sitting so nothing later leaks in.
Usage: python3 -I build_bios.py MDB_STAMMDATEN.XML speeches_20_19.json OUT.json"""
import sys, json, re, datetime
import xml.etree.ElementTree as ET
xmlp, speeches_p, outp = sys.argv[1:4]
CUT = datetime.date(2022, 2, 27)
def d(s):
    s = (s or '').strip()
    if not s: return None
    dd, mm, yy = s.split('.')
    return datetime.date(int(yy), int(mm), int(dd))
speeches = json.load(open(speeches_p, encoding='utf-8'))['speeches']
root = ET.parse(xmlp).getroot()
byid = {m.findtext('ID'): m for m in root.findall('MDB')}
YEAR_LATE = re.compile(r'\b(202[2-9]|20[3-9]\d)\b')
def cut_vita(v):
    """Keep only clauses with no year from 2022 on. Returns kept text and the dropped clauses."""
    v = re.sub(r'\s+', ' ', v or '').strip()
    if not v: return '', []
    parts = re.split(r'(?<=[.;])\s+', v)
    keep, drop = [], []
    for p in parts:
        # a clause dated January or February 2022 with no later year is before the sitting
        probe = re.sub(r'(Januar|Februar) 2022', '', p)
        (drop if YEAR_LATE.search(probe) else keep).append(p)
    return ' '.join(keep).strip(), drop
out = []
for s in speeches:
    sp = s['speaker']; m = byid.get(sp['id'])
    rec = {'id': sp['id'], 'order': s['order'], 'name': ' '.join(x for x in [sp.get('titel'), sp.get('vorname'), sp.get('nachname')] if x),
           'on_the_day': sp.get('rolle') or ('Mitglied des Bundestages, ' + sp.get('fraktion', '')),
           'fraktion_protocol': sp.get('fraktion'), 'source': 'MdB-Stammdaten (bundestag.de/services/opendata), cut at 27.02.2022' if m is not None else 'protocol only'}
    if m is None:
        rec['bio_de'] = f"{rec['name']}, {rec['on_the_day']}."
        rec['dropped'] = []; out.append(rec); continue
    b = m.find('BIOGRAFISCHE_ANGABEN')
    born = d(b.findtext('GEBURTSDATUM'))
    vita, dropped = cut_vita(b.findtext('VITA_KURZ'))
    wps = []
    frak, funcs, first = None, [], None
    for wp in m.find('WAHLPERIODEN').findall('WAHLPERIODE'):
        von = d(wp.findtext('MDBWP_VON'))
        if von is None or von > CUT: continue
        first = von if first is None or von < first else first
        n = int(wp.findtext('WP'))
        wps.append(n)
        if n != 20: continue
        rec['mandate'] = {'art': wp.findtext('MANDATSART'), 'wahlkreis': wp.findtext('WKR_NAME'), 'land': wp.findtext('WKR_LAND') or wp.findtext('LISTE')}
        for ins in wp.find('INSTITUTIONEN').findall('INSTITUTION'):
            iv = d(ins.findtext('MDBINS_VON')); ib = d(ins.findtext('MDBINS_BIS'))
            if iv and iv > CUT: continue
            if ib and ib < CUT: continue
            art, name, fkt = ins.findtext('INSART_LANG'), ins.findtext('INS_LANG'), (ins.findtext('FKT_LANG') or '').strip()
            fv, fb = d(ins.findtext('FKTINS_VON')), d(ins.findtext('FKTINS_BIS'))
            if art == 'Fraktion/Gruppe' and frak is None: frak = name
            if fkt and (fv is None or fv <= CUT) and (fb is None or fb >= CUT):
                funcs.append(f"{fkt}, {name}" + (f" (seit {fv.strftime('%d.%m.%Y')})" if fv else ''))
    rec['fraktion_stammdaten'] = frak
    rec['wahlperioden_bis_20'] = wps
    lines = [f"{rec['name']}, geboren {born.year} in {b.findtext('GEBURTSORT')}." if born else rec['name'] + '.']
    if (b.findtext('BERUF') or '').strip(): lines.append(f"Beruf: {b.findtext('BERUF').strip()}.")
    lines.append(f"Am 27. Februar 2022: {rec['on_the_day']}." + (f" {frak}." if frak and not sp.get('fraktion') else ''))
    if first: lines.append(f"Mitglied des Bundestages seit {first.year}" + (f" (Wahlperioden {', '.join(map(str, wps))})" if len(wps) > 1 else '') + '.')
    if rec.get('mandate') and rec['mandate']['art']:
        mm = rec['mandate']
        lines.append(f"Mandat in der 20. Wahlperiode: {mm['art']}" + (f", Wahlkreis {mm['wahlkreis']}" if mm['wahlkreis'] else '') + (f" ({mm['land']})" if mm['land'] else '') + '.')
    if funcs: lines.append('Funktionen am 27. Februar 2022: ' + '; '.join(dict.fromkeys(funcs)) + '.')
    if vita: lines.append('Werdegang: ' + vita)
    rec['bio_de'] = ' '.join(lines)
    rec['dropped'] = dropped
    out.append(rec)
json.dump(out, open(outp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
for r in out:
    leak = YEAR_LATE.findall(re.sub(r'27\. Februar 2022|\d\d\.0[12]\.2022', '', r['bio_de']))
    print(f"--- {r['order']} {r['name']} | words {len(r['bio_de'].split())} | dropped {len(r['dropped'])} | late years left: {leak}")
    print(r['bio_de'][:900])
    for x in r['dropped']: print('   DROPPED:', x[:200])
