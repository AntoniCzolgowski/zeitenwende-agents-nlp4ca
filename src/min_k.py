"""Memorization check with Min-K% Prob (Shi et al., ICLR 2024; https://github.com/swj0419/detect-pretrain-code).

Question: has the agent model seen the debate of 27 February 2022 in training?
Min-K% Prob: for a fixed-length passage, average the log-probabilities of the k% least likely tokens.
Text seen in training tends to have fewer very unlikely tokens, so a higher score.

Three sets of passages, all German Bundestag speech, all cut to the same number of tokens (as the authors advise):
  DEBATE  the 26 speeches of 27 Feb 2022 (Plenarprotokoll 20/19), the text the agents replay
  ERA     speeches of 16 to 18 Feb 2022 (20/16 to 20/18), same weeks, less famous
  AFTER   speeches from the newest Bundestag sittings available today, after the model's release (non-members)
If DEBATE and ERA score clearly above AFTER (AUC well above 0.5), the model has likely seen that text.

Usage: python -u min_k.py --model google/gemma-4-31B-it --tag run
"""
import argparse, json, os, random, re, subprocess, time
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
ap = argparse.ArgumentParser()
ap.add_argument('--model', default='google/gemma-4-31B-it')
ap.add_argument('--quant', default='fp8')
ap.add_argument('--tag', default='run')
ap.add_argument('--ntok', type=int, default=128)
ap.add_argument('--per_set', type=int, default=150)
args = ap.parse_args()
LOG = RES / f'{args.tag}_log.txt'
CACHE = Path('/projects/ancz7294/replay_logs/mink_protocols')
CACHE.mkdir(parents=True, exist_ok=True)


def log(*a):
    s = time.strftime('%H:%M:%S ') + 'MINK ' + ' '.join(str(x) for x in a)
    print(s, flush=True)
    open(LOG, 'a', encoding='utf-8').write(s + '\n')


def fetch(wp, nr):
    f = CACHE / f'{wp}{nr:03d}.xml'
    if not f.exists():
        url = f'https://dserver.bundestag.de/btp/{wp}/{wp}{nr:03d}.xml'
        r = subprocess.run(['curl', '-s', '-f', '-m', '60', '-o', str(f), url])
        if r.returncode != 0 or not f.exists() or f.stat().st_size < 5000:
            f.unlink(missing_ok=True)
            return None
    try:
        return ET.parse(f).getroot()
    except Exception:
        return None


def speeches(root):
    out = []
    for rede in root.iter('rede'):
        main, cur, paras = None, None, []
        for c in rede:
            if c.tag == 'p' and c.attrib.get('klasse') == 'redner':
                rid = c.find('redner').attrib.get('id')
                main = main or rid
                cur = 'main' if rid == main else 'other'
            elif c.tag == 'name':
                cur = 'chair'
            elif c.tag == 'p' and cur == 'main':
                t = re.sub(r'\s+', ' ', ''.join(c.itertext())).strip()
                if t:
                    paras.append(t)
        if paras:
            out.append(' '.join(paras))
    return out


# ---------------- passages
debate = [s['text'].replace('\n', ' ') for s in json.load(open(ROOT / 'data' / 'speeches_20_19.json', encoding='utf-8'))['speeches']]
era = []
for nr in (16, 17, 18):
    r = fetch(20, nr)
    if r is not None:
        era += speeches(r)
# newest sittings of the 21st term: find the highest number that exists
newest, after, dates = None, [], []
lo, hi = 1, 400
while lo < hi:  # binary search for the last existing protocol
    mid = (lo + hi + 1) // 2
    if fetch(21, mid) is not None:
        lo = mid
    else:
        hi = mid - 1
newest = lo
for nr in range(newest, max(newest - 12, 0), -1):
    r = fetch(21, nr)
    if r is None:
        continue
    dates.append(r.attrib.get('sitzung-datum'))
    after += speeches(r)
    if len(after) > 300:
        break
log('speeches: debate', len(debate), '| era', len(era), '| after', len(after), '| newest 21st-term sitting', newest, 'dates', dates[:1], 'to', dates[-1:])

from vllm import LLM, SamplingParams  # noqa: E402
kw = dict(model=args.model, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=0.9, seed=0)
if args.quant == 'fp8':
    kw['quantization'] = 'fp8'
llm = LLM(**kw)
tok = llm.get_tokenizer()


def windows(texts, n, seed):
    """Fixed-length token windows, at most 3 per speech, then a random sample of n."""
    rnd = random.Random(seed)
    w = []
    for t in texts:
        ids = tok(t, add_special_tokens=False)['input_ids']
        starts = list(range(0, max(len(ids) - args.ntok, 0) + 1, args.ntok))[:3] if len(ids) >= args.ntok else []
        w += [ids[s:s + args.ntok] for s in starts]
    rnd.shuffle(w)
    return w[:n]


sets = {'DEBATE': windows(debate, args.per_set, 1), 'ERA': windows(era, args.per_set, 2), 'AFTER': windows(after, args.per_set, 3)}
bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
prompts, meta = [], []
for name, ws in sets.items():
    for i, w in enumerate(ws):
        prompts.append({'prompt_token_ids': bos + w})
        meta.append((name, i))
log('windows', {k: len(v) for k, v in sets.items()}, 'of', args.ntok, 'tokens')
outs = llm.generate(prompts, SamplingParams(max_tokens=1, prompt_logprobs=1, temperature=0), use_tqdm=False)
rows = []
for (name, i), o, p in zip(meta, outs, prompts):
    ids = p['prompt_token_ids']
    lps = []
    for j, d in enumerate(o.prompt_logprobs):
        if d is None or j < len(bos):
            continue
        lp = d.get(ids[j])
        lps.append(lp.logprob if lp is not None else min(x.logprob for x in d.values()))
    lps = np.array(lps)
    row = {'set': name, 'i': i, 'n': len(lps), 'mean_logprob': float(lps.mean())}
    for k in (10, 20, 30):
        m = max(1, int(len(lps) * k / 100))
        row[f'mink{k}'] = float(np.sort(lps)[:m].mean())
    rows.append(row)
with open(RES / f'{args.tag}_mink.jsonl', 'w', encoding='utf-8') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')


def auc(pos, neg):
    pos, neg = np.array(pos), np.array(neg)
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


summary = {'model': args.model, 'ntok': args.ntok, 'newest_21st_term_sitting': newest, 'after_dates': [dates[0], dates[-1]] if dates else None,
           'n': {k: len(v) for k, v in sets.items()}}
for k in ('mink10', 'mink20', 'mink30', 'mean_logprob'):
    g = {s: [r[k] for r in rows if r['set'] == s] for s in sets}
    summary[k] = {'mean': {s: float(np.mean(v)) for s, v in g.items()},
                  'auc_debate_vs_after': auc(g['DEBATE'], g['AFTER']), 'auc_era_vs_after': auc(g['ERA'], g['AFTER']),
                  'auc_debate_vs_era': auc(g['DEBATE'], g['ERA'])}
json.dump(summary, open(RES / f'{args.tag}_mink_summary.json', 'w'), indent=1)
log('summary', json.dumps(summary['mink20']))
log('MINK DONE')
