"""Fetch the German Wikipedia article of each speaker as it stood just before the sitting
(27 Feb 2022, 11:00 CET = 10:00 UTC), as raw wikitext of that revision.
Usage: python3 fetch_wikipedia.py speeches_20_19.json OUT_DIR"""
import sys, json, time, urllib.parse, os, subprocess
speeches_p, out = sys.argv[1], sys.argv[2]
API = 'https://de.wikipedia.org/w/api.php'
CUT = '2022-02-27T10:00:00Z'
def api(**p):
    """One request through curl. Wikimedia limits anonymous traffic hard: wait as long as it asks."""
    p['format'] = 'json'; p['formatversion'] = '2'
    url = API + '?' + urllib.parse.urlencode(p)
    for attempt in range(12):
        r = subprocess.run(['curl', '-s', '-m', '90', '-D', '/tmp/wp_headers.txt', url], capture_output=True)
        try:
            return json.loads(r.stdout.decode('utf-8'))
        except Exception:
            wait = 60
            try:
                for line in open('/tmp/wp_headers.txt', encoding='latin-1'):
                    if line.lower().startswith('retry-after:'):
                        wait = int(line.split(':')[1].strip()) + 5
            except Exception:
                pass
            print('  waiting', wait, 's', flush=True)
            time.sleep(wait)
    raise RuntimeError('api failed ' + str(p))
TITLES = {'11004764': 'Johannes Huber (Politiker, 1987)'}
EXTRA = [('EVENT', 'Russischer Überfall auf die Ukraine 2022')]
speeches = json.load(open(speeches_p, encoding='utf-8'))['speeches']
os.makedirs(out, exist_ok=True)
todo = [(s['speaker']['id'], TITLES.get(s['speaker']['id'], s['speaker'].get('vorname', '') + ' ' + s['speaker'].get('nachname', ''))) for s in speeches] + EXTRA
index = []
for sid, title in todo:
    if os.path.exists(os.path.join(out, f'{sid}.meta.json')):
        index.append(json.load(open(os.path.join(out, f'{sid}.meta.json'), encoding='utf-8'))); continue
    r = api(action='query', prop='revisions|pageprops', titles=title, redirects='1', rvstart=CUT, rvdir='older', rvlimit='1',
            rvprop='ids|timestamp|size|content', rvslots='main', ppprop='disambiguation')
    page = r['query']['pages'][0]
    rec = {'id': sid, 'asked': title, 'title': page.get('title'), 'missing': page.get('missing', False),
           'disambiguation': 'disambiguation' in (page.get('pageprops') or {}), 'redirects': r['query'].get('redirects')}
    revs = page.get('revisions') or []
    if revs:
        rv = revs[0]
        rec.update(revid=rv['revid'], timestamp=rv['timestamp'], size=rv['size'],
                   url=f"https://de.wikipedia.org/w/index.php?oldid={rv['revid']}")
        with open(os.path.join(out, f"{sid}.wikitext"), 'w', encoding='utf-8') as f:
            f.write(rv['slots']['main']['content'])
    index.append(rec)
    json.dump(rec, open(os.path.join(out, f'{sid}.meta.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    print(sid, '|', rec['title'], '|', rec.get('revid'), rec.get('timestamp'), rec.get('size'), '| disamb' if rec['disambiguation'] else '', '| MISSING' if rec['missing'] else '', rec['redirects'] or '', flush=True)
    time.sleep(1.5)
json.dump(index, open(os.path.join(out, 'index.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
