"""Second pass, run after replay.py with a model from another family: for every speech (the 26 real ones and
every generated one) list the concrete political proposals with a verbatim quote, and list anything that
happened after 27 February 2022, 11:00 (anachronisms). Appends to results/<tag>_ideas.jsonl.
Usage: python -u code_ideas.py --model Qwen/Qwen3.6-35B-A3B --tag run"""
import argparse, json, re, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA, RES = ROOT / 'data', ROOT / 'results'
ap = argparse.ArgumentParser()
ap.add_argument('--model', default='Qwen/Qwen3.6-35B-A3B')
ap.add_argument('--tag', default='run')
ap.add_argument('--quant', default='none')
ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args()
OUT = RES / f'{args.tag}_ideas.jsonl'
LOG = RES / f'{args.tag}_log.txt'
def log(*a):
    s = time.strftime('%H:%M:%S ') + 'CODER ' + ' '.join(str(x) for x in a)
    print(s, flush=True); open(LOG, 'a', encoding='utf-8').write(s + '\n')
units = []
for s in json.load(open(DATA / 'speeches_20_19.json', encoding='utf-8'))['speeches']:
    nm = ' '.join(x for x in [s['speaker'].get('titel'), s['speaker'].get('vorname'), s['speaker'].get('nachname')] if x)
    units.append({'cond': 'REAL', 'run': 0, 'slot': s['order'], 'name': nm, 'text': s['text']})
for line in open(RES / f'{args.tag}_speeches.jsonl', encoding='utf-8'):
    r = json.loads(line); units.append({k: r[k] for k in ('cond', 'run', 'slot', 'name', 'text')})
seen = set()
if OUT.exists():
    for line in open(OUT, encoding='utf-8'):
        r = json.loads(line); seen.add((r['cond'], r['run'], r['slot']))
units = [u for u in units if (u['cond'], u['run'], u['slot']) not in seen]
if args.limit: units = units[:args.limit]
log('units to code:', len(units))
from vllm import LLM, SamplingParams
kw = dict(model=args.model, dtype='bfloat16', max_model_len=16384, gpu_memory_utilization=0.92, enable_prefix_caching=True, seed=0, max_num_seqs=512)
if args.quant == 'fp8': kw['quantization'] = 'fp8'
llm = LLM(**kw)
SYS = ('You are a careful annotator of German parliamentary speeches. You answer only with JSON.')
IDEAS = ('Read the speech below, given in the Bundestag on 27 February 2022, three days after Russia invaded Ukraine. '
         'List every concrete policy proposal, demand or announced decision the speaker makes: something a government, '
         'parliament, the EU or NATO should do or will do (a measure, a law, money, weapons, sanctions, energy, refugees, '
         'negotiations). Do not list general statements of solidarity or condemnation. For each item give: "idea" (a short '
         'English paraphrase, at most 12 words), "category" (one of: defense_spending, arms_to_ukraine, sanctions, energy, '
         'diplomacy, humanitarian_refugees, nato_eu, domestic_other), "quote" (the exact German words from the speech, '
         '5 to 25 words, copied character for character). Answer as a JSON list, [] if there is none.\n\nSPEECH:\n')
ANACH = ('The speech below is set on 27 February 2022 at 11:00, before anything later happened. List every statement '
         'that refers to an event, fact or decision that only happened or became known after that moment (for example '
         'later battles, later sanctions packages, later laws, later elections). Do not list things that were already '
         'public by the morning of 27 February 2022. Answer as a JSON list of objects with "quote" (exact German words) '
         'and "why" (short English reason), [] if there is none.\n\nSPEECH:\n')
def parse(t):
    t = re.sub(r'<think>.*?</think>', '', t, flags=re.S).strip()
    m = re.search(r'\[.*\]', t, re.S)
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None
def norm(s): return re.sub(r'\W+', ' ', s.lower()).strip()
B = 400
for i in range(0, len(units), B):
    batch = units[i:i + B]
    msgs = []
    for u in batch:
        msgs.append([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': IDEAS + u['text']}])
        msgs.append([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': ANACH + u['text']}])
    t = time.time()
    p = SamplingParams(temperature=0.0, max_tokens=1800)
    try: outs = llm.chat(msgs, sampling_params=p, use_tqdm=False, chat_template_kwargs={'enable_thinking': False})
    except TypeError: outs = llm.chat(msgs, sampling_params=p, use_tqdm=False)
    with open(OUT, 'a', encoding='utf-8') as f:
        for j, u in enumerate(batch):
            ideas = parse(outs[2 * j].outputs[0].text); anach = parse(outs[2 * j + 1].outputs[0].text)
            nt = norm(u['text'])
            for x in (ideas or []):
                if isinstance(x, dict): x['quote_found'] = bool(x.get('quote')) and norm(str(x['quote'])) in nt
            for x in (anach or []):
                if isinstance(x, dict): x['quote_found'] = bool(x.get('quote')) and norm(str(x['quote'])) in nt
            f.write(json.dumps({'cond': u['cond'], 'run': u['run'], 'slot': u['slot'], 'name': u['name'],
                                'ideas': ideas, 'ideas_parsed': ideas is not None, 'anachronisms': anach,
                                'anach_parsed': anach is not None, 'coder': args.model}, ensure_ascii=False) + '\n')
    log(f'coded {i + len(batch)}/{len(units)} in {time.time() - t:.0f}s')
log('CODING DONE')
