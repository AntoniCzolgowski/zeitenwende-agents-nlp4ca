"""Second pass of the coder: 17 positions with their direction (for or against), one standard for real and
agent speeches. The first pass (code_ideas.py) listed proposals and missed positions said in passing
('Das lehnen wir ebenso wie die Lieferung von Waffen in Kriegsgebiete ab'). Definitions are the ones in
results_recheck/themes.txt, the same an independent Claude coder used on 66 speeches (results_recheck/recode.tsv),
so this pass can be checked against it. Appends to results/<tag>_stance.jsonl.
"""
import argparse, json, re, time
from pathlib import Path
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen3.6-35B-A3B'); ap.add_argument('--tag', default='run')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    ROOT = Path(__file__).resolve().parent.parent
    RES, DATA = ROOT / 'results', ROOT / 'data'
    OUT = RES / f'{args.tag}_stance.jsonl'
    THEMES = [l.strip().split(' | ') for l in open(ROOT / 'results_recheck' / 'themes.txt', encoding='utf-8') if l.strip()]
    NAMES = [t[0] for t in THEMES]
    units = []
    for s in json.load(open(DATA / 'speeches_20_19.json', encoding='utf-8'))['speeches']:
        units.append({'cond': 'REAL', 'run': 0, 'slot': s['order'], 'text': s['text']})
    for line in open(RES / f'{args.tag}_speeches.jsonl', encoding='utf-8'):
        r = json.loads(line); units.append({k: r[k] for k in ('cond', 'run', 'slot', 'text')})
    seen = set()
    if OUT.exists():  # keep parsed lines, recode the ones whose answer could not be read
        keep = []
        for line in open(OUT, encoding='utf-8'):
            r = json.loads(line)
            if r.get('parsed'):
                seen.add((r['cond'], r['run'], r['slot'])); keep.append(line)
        open(OUT, 'w', encoding='utf-8').writelines(keep)
    units = [u for u in units if (u['cond'], u['run'], u['slot']) not in seen]
    if args.limit: units = units[:args.limit]
    print('units to code:', len(units), flush=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype='bfloat16', max_model_len=16384, gpu_memory_utilization=0.92,
              enable_prefix_caching=True, seed=0, max_num_seqs=512)
    SYS = 'You are a careful annotator of German parliamentary speeches. You answer only with JSON.'
    PROMPT = ('Below is a speech from a debate in the German Bundestag on 27 February 2022, three days after Russia invaded '
              'Ukraine. For each position in the list, decide whether the speaker takes that position anywhere in the speech, '
              'even in a single clause. Describing what others do or what the government announced, without endorsing or '
              'rejecting it, does not count: the speaker must express the position as their own or their party\'s. '
              'Questioning only the financing or the procedure of a measure is neither support nor rejection.\n\nPositions:\n'
              + '\n'.join(f'- {n}: {d}' for n, d in THEMES) +
              '\n\nAnswer as a JSON list with one object for every position that is PRESENT: {"theme": the position name '
              'exactly as written before the colon, "quote": 5 to 30 German words copied character for character from the '
              'speech that show it}. Leave out positions that are absent. Answer [] if none is present.\n\nSPEECH:\n')
    def parse(t):
        t = re.sub(r'<think>.*?</think>', '', t, flags=re.S).strip()
        m = re.search(r'\[.*\]', t, re.S)
        if m:
            try: return json.loads(m.group(0))
            except Exception: pass
        # tolerant reading: the answer often comes without the outer brackets, or the quote holds unescaped
        # quotation marks (speakers citing a word), and either breaks JSON
        out = [{'theme': a.strip(), 'quote': b.strip()} for a, b in
               re.findall(r'"theme"\s*:\s*"([^"]+)"\s*,\s*"quote"\s*:\s*"(.*?)"\s*\}', t, re.S)]
        return out or None
    def norm(s): return re.sub(r'\W+', ' ', s.lower()).strip()
    B = 400
    for i in range(0, len(units), B):
        batch = units[i:i + B]
        msgs = [[{'role': 'system', 'content': SYS}, {'role': 'user', 'content': PROMPT + u['text']}] for u in batch]
        t = time.time()
        p = SamplingParams(temperature=0.0, max_tokens=1500)
        try: outs = llm.chat(msgs, sampling_params=p, use_tqdm=False, chat_template_kwargs={'enable_thinking': False})
        except TypeError: outs = llm.chat(msgs, sampling_params=p, use_tqdm=False)
        with open(OUT, 'a', encoding='utf-8') as f:
            for u, o in zip(batch, outs):
                items = parse(o.outputs[0].text); nt = norm(u['text']); good = []
                for x in (items or []):
                    if isinstance(x, dict) and x.get('theme') in NAMES:
                        x['quote_found'] = bool(x.get('quote')) and norm(str(x['quote'])) in nt
                        good.append(x)
                rec = {'cond': u['cond'], 'run': u['run'], 'slot': u['slot'], 'stance': good,
                       'parsed': items is not None, 'coder': args.model}
                if items is None: rec['raw'] = o.outputs[0].text[:800]
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(f'coded {i + len(batch)}/{len(units)} in {time.time() - t:.0f}s', flush=True)
    print('STANCE DONE', flush=True)
