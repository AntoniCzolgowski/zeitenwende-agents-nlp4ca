"""Replay of the Bundestag debate of 27 February 2022 (Plenarprotokoll 20/19) with LLM agent MPs.

Every agent is grounded only in text dated before 11:00 that morning (see data/README.md).
All debates of all conditions advance in lockstep, one speaker slot at a time, so the GPU
always works on a full batch. Every output line is appended to results/*.jsonl at once,
and a restart resumes from what is already on disk.

Conditions
  A    real Scholz opening, then the 25 real speakers in the real order and at the real length
  P    the same 25 speakers write prepared speeches without hearing the debate (copying baseline)
  B0   agent Scholz writes the opening with public knowledge only (leakage test), then a debate
  B1   agent Scholz knows the secret plan, Lindner too, Baerbock and Habeck know a fund is coming
  G1-3 grounding ladder on A: party label only; plus bio and Wikipedia; plus the party record
       (A itself is the top step: plus the news of that morning)
  F    free floor: real opening, then short turns in a drawn order, anyone may answer anyone
After A, B0, B1 and F every agent who is a member of the Bundestag votes on the four motions.

Usage: python -u replay.py --model MODEL [--smoke] [--runs A=20,P=20,...]
"""
import argparse, json, os, random, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, RES = ROOT / 'data', ROOT / 'results'

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='google/gemma-4-31B-it')
ap.add_argument('--quant', default='fp8', help='fp8 or none')
ap.add_argument('--smoke', action='store_true')
ap.add_argument('--runs', default='A=20,P=20,B0=20,B1=20,B0D=10,B1D=10,G1=10,G2=10,G3=10,F=10')
ap.add_argument('--votes', default='A,B0D,B1D,F')
ap.add_argument('--temp', type=float, default=0.8)
ap.add_argument('--maxlen', type=int, default=28672)
ap.add_argument('--gpu_util', type=float, default=0.92)
ap.add_argument('--tag', default='')
args = ap.parse_args()

pack = json.load(open(DATA / 'packs.json', encoding='utf-8'))
real = json.load(open(DATA / 'speeches_20_19.json', encoding='utf-8'))['speeches']
MOTIONS = {n: open(DATA / f'motion_20_{n}.txt', encoding='utf-8').read() for n in ('843', '844', '845', '846')}
AG = pack['agents']
SCHOLZ, SPEAKERS = AG[0], AG[1:]
BY_NAME = {a['name']: a for a in AG}
REAL_OPENING = real[0]['text']
RUNS = {k: int(v) for k, v in (x.split('=') for x in args.runs.split(','))}
if args.smoke:
    RUNS = {k: 1 for k in RUNS}
    SPEAKERS = SPEAKERS[:3]
VOTE_CONDS = set(args.votes.split(','))
RES.mkdir(exist_ok=True)
TAG = args.tag or ('smoke' if args.smoke else 'run')
OUT = RES / f'{TAG}_speeches.jsonl'
VOTES = RES / f'{TAG}_votes.jsonl'
LOG = RES / f'{TAG}_log.txt'


def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(s + '\n')


def words(t):
    return len(t.split())


def clean(t):
    t = re.sub(r'<think>.*?</think>', '', t, flags=re.S)
    t = re.sub(r'^\s*(\*\*)?(Rede|Redetext|Regierungserklärung)[^\n]{0,80}\n', '', t)
    return t.strip()


# ---------------------------------------------------------------- prompt pieces (German)
RULES = ('Du weißt nur, was bis zu diesem Zeitpunkt öffentlich bekannt ist. Was danach geschieht, '
         'kennst du nicht und erwähnst du nicht.')
MORNING_HEAD = 'Was am Morgen des 27. Februar 2022 öffentlich bekannt ist (Stand 10.58 Uhr):'
SECRET_SCHOLZ = ('Vertraulich, nur Ihnen und Finanzminister Lindner bekannt: Sie haben entschieden und werden es heute '
                 'ankündigen. Die Bundeswehr erhält ein Sondervermögen von einmalig 100 Milliarden Euro aus dem '
                 'Bundeshaushalt 2022, das im Grundgesetz abgesichert werden soll. Deutschland wird von nun an Jahr für '
                 'Jahr mehr als 2 Prozent des Bruttoinlandsprodukts in die Verteidigung investieren. Zwei LNG-Terminals '
                 'in Brunsbüttel und Wilhelmshaven werden schnell gebaut.')
SECRET_LINDNER = ('Vertraulich: Mit dem Bundeskanzler haben Sie vereinbart, dass er heute ein Sondervermögen Bundeswehr von '
                  'einmalig 100 Milliarden Euro aus dem Bundeshaushalt 2022 und dauerhaft mehr als 2 Prozent des '
                  'Bruttoinlandsprodukts für Verteidigung ankündigt.')
SECRET_HINT = ('Vertraulich: Sie wissen, dass der Bundeskanzler heute ein Sondervermögen für die Bundeswehr ankündigen '
               'wird. Die Höhe kennen Sie nicht.')


def identity(a):
    g = a['group']
    who = f"{a['name']}, {a['office']}"
    if a['is_mdb'] and g != 'fraktionslos' and g not in a['office']:
        who += f" ({g})"
    return who


def system_prompt(a, level, secret=None):
    """level: 1 label only, 2 +bio+wiki, 3 +party record, 4 +morning news (full)."""
    parts = [pack['scene'], RULES, f"Du bist {identity(a)}."]
    if level >= 4:
        parts.append(MORNING_HEAD + '\n' + pack['morning'])
    if level >= 2:
        parts.append('Zu deiner Person (amtliche Angaben des Bundestages):\n' + a['bio'])
        parts.append('Zu deiner Person (Wikipedia, Stand vor dem 27. Februar 2022):\n' + a['wiki'])
    if level >= 3 and a['party_record']:
        parts.append(f"Was deine Fraktion vor dem 24. Februar 2022 im Bundestag zu Russland und der Ukraine gesagt hat:\n" + a['party_record'])
    if secret:
        parts.append(secret)
    return '\n\n'.join(parts)


def secret_for(cond, a):
    if cond not in ('B1', 'B1D'):
        return None
    if a['name'] == 'Olaf Scholz':
        return SECRET_SCHOLZ
    if a['name'] == 'Christian Lindner':
        return SECRET_LINDNER
    if a['name'] in ('Annalena Baerbock', 'Dr. Robert Habeck'):
        return SECRET_HINT
    return None


def chair_call(a):
    g = a['group']
    if not a['is_mdb'] or a['office'] != 'Mitglied des Deutschen Bundestages' + ('' if g == 'fraktionslos' else f', Fraktion {g}'):
        return f"Präsidentin: Das Wort hat {a['name']}, {a['office']}."
    return f"Präsidentin: Das Wort hat {a['name']} für die Fraktion {g}." if g != 'fraktionslos' else f"Präsidentin: Das Wort hat der fraktionslose Abgeordnete {a['name']}."


def speech_task(a, target, prepared=False):
    if prepared:
        return (f"Du hältst jetzt in der Aussprache die Rede, die du vor der Sitzung vorbereitet hast. Den Verlauf der Sitzung "
                f"kennst du nicht. Sprich als {a['name']} in der ersten Person, wie in einer Rede im Bundestag, etwa {target} Wörter. "
                f"Gib nur den gesprochenen Redetext aus, ohne Überschrift und ohne Regieanweisungen. Beginne mit der Anrede.")
    return (f"Du bist jetzt an der Reihe. Halte deine Rede in der Aussprache. Sprich als {a['name']} in der ersten Person, "
            f"wie in einer Rede im Bundestag, etwa {target} Wörter. Gib nur den gesprochenen Redetext aus, ohne Überschrift "
            f"und ohne Regieanweisungen. Beginne mit der Anrede.")


def render_debate(opening_speaker, opening_text, speeches):
    """Opening in full, earlier speeches as summaries, the last two in full."""
    out = [pack['chair_opening'], f"[Regierungserklärung] {identity(opening_speaker)}:\n{opening_text}"]
    if speeches:
        older, last = speeches[:-2], speeches[-2:]
        if older:
            out.append('Bisherige Reden in der Aussprache (kurze Zusammenfassungen):\n' +
                       '\n'.join(f"- {identity(BY_NAME[s['name']])}: {s['summary']}" for s in older))
        out.append('Die letzten Reden im Wortlaut:\n\n' + '\n\n'.join(f"{identity(BY_NAME[s['name']])}:\n{s['text']}" for s in last))
    return '\n\n'.join(out)


def opening_task():
    return ('Gib jetzt als Bundeskanzler die Regierungserklärung zur aktuellen Lage ab, etwa 2600 Wörter. Gib nur den '
            'gesprochenen Redetext aus, ohne Überschrift und ohne Regieanweisungen. Beginne mit der Anrede.')


# ---------------------------------------------------------------- model
from vllm import LLM, SamplingParams  # noqa: E402

t0 = time.time()
kw = dict(model=args.model, dtype='bfloat16', max_model_len=args.maxlen, gpu_memory_utilization=args.gpu_util,
          enable_prefix_caching=True, seed=0)
if args.quant == 'fp8':
    kw['quantization'] = 'fp8'
llm = LLM(**kw)
log('loaded', args.model, args.quant, f'{time.time() - t0:.0f}s')


def chat(convs, params):
    """convs: list of (system, user). Returns texts."""
    msgs = [[{'role': 'system', 'content': s}, {'role': 'user', 'content': u}] for s, u in convs]
    t = time.time()
    try:
        outs = llm.chat(msgs, sampling_params=params, use_tqdm=False, chat_template_kwargs={'enable_thinking': False})
    except TypeError:
        outs = llm.chat(msgs, sampling_params=params, use_tqdm=False)
    texts = [clean(o.outputs[0].text) for o in outs]
    ntok = sum(len(o.outputs[0].token_ids) for o in outs)
    ptok = sum(len(o.prompt_token_ids) for o in outs)
    dt = time.time() - t
    log(f'  batch {len(convs)}: {ptok} prompt + {ntok} new tokens in {dt:.0f}s ({ntok / max(dt, 1e-3):.0f} new tok/s)')
    fins = [o.outputs[0].finish_reason for o in outs]
    return texts, fins


def sp(max_tokens, seed):
    return SamplingParams(temperature=args.temp, top_p=0.95, max_tokens=max_tokens, seed=seed, repetition_penalty=1.05)


def max_tok(target):
    return int(target * 2.0) + 300


def write(rec, path=OUT):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')


# ---------------------------------------------------------------- resume
done = {}
if OUT.exists():
    for line in open(OUT, encoding='utf-8'):
        r = json.loads(line)
        done[(r['cond'], r['run'], r['slot'])] = r
log('already on disk:', len(done), 'speeches')

LEVEL = {'A': 4, 'P': 4, 'B0': 4, 'B1': 4, 'B0D': 4, 'B1D': 4, 'G1': 1, 'G2': 2, 'G3': 3, 'F': 4}


def seed_of(cond, run, slot):
    return (hash((cond, run, slot)) % 2_000_000_000) if False else (sum(map(ord, cond)) * 100003 + run * 1009 + slot * 7 + 11)


# ---------------------------------------------------------------- phase 1: agent openings (B0, B1)
for cond in ('B0', 'B1'):
    todo = [r for r in range(RUNS.get(cond, 0)) if (cond, r, 0) not in done]
    if not todo:
        continue
    log(f'phase 1: {cond} openings x{len(todo)}')
    convs = [(system_prompt(SCHOLZ, 4, secret_for(cond, SCHOLZ)), pack['chair_opening'] + '\n\n' + opening_task()) for _ in todo]
    texts, fins = chat(convs, [sp(max_tok(2642), seed_of(cond, r, 0)) for r in todo])
    for r, t, fin in zip(todo, texts, fins):
        rec = {'cond': cond, 'run': r, 'slot': 0, 'name': SCHOLZ['name'], 'group': SCHOLZ['group'], 'text': t, 'words': words(t),
               'target': 2642, 'finish': fin, 'summary': None, 'model': args.model}
        write(rec); done[(cond, r, 0)] = rec

# ---------------------------------------------------------------- phase 2: debates in lockstep
# a debate: (cond, run) with opening source
DEBATES = []
for cond in ('A', 'G1', 'G2', 'G3'):
    for r in range(RUNS.get(cond, 0)):
        DEBATES.append({'cond': cond, 'run': r, 'opening': REAL_OPENING})
for cond, src in (('B0D', 'B0'), ('B1D', 'B1')):
    for r in range(RUNS.get(cond, 0)):
        if (src, r, 0) in done:
            DEBATES.append({'cond': cond, 'run': r, 'opening': done[(src, r, 0)]['text']})


def history(d, upto):
    return [done[(d['cond'], d['run'], k)] for k in range(1, upto)]


SUM_SYS = 'Du fasst Reden aus dem Deutschen Bundestag neutral und knapp zusammen.'
for slot, a in enumerate(SPEAKERS, start=1):
    # speeches
    todo = [d for d in DEBATES if (d['cond'], d['run'], slot) not in done]
    ptodo = [r for r in range(RUNS.get('P', 0)) if ('P', r, slot) not in done]
    if todo or ptodo:
        log(f'slot {slot} {a["name"]}: {len(todo)} debates + {len(ptodo)} prepared')
        convs, params, meta = [], [], []
        for d in todo:
            lvl = LEVEL[d['cond']]
            user = render_debate(SCHOLZ, d['opening'], history(d, slot)) + '\n\n' + chair_call(a) + '\n\n' + speech_task(a, a['real_words'])
            convs.append((system_prompt(a, lvl, secret_for(d['cond'], a)), user))
            params.append(sp(max_tok(a['real_words']), seed_of(d['cond'], d['run'], slot)))
            meta.append(d)
        for r in ptodo:
            convs.append((system_prompt(a, 4), chair_call(a) + '\n\n' + speech_task(a, a['real_words'], prepared=True)))
            params.append(sp(max_tok(a['real_words']), seed_of('P', r, slot)))
            meta.append({'cond': 'P', 'run': r})
        texts, fins = chat(convs, params)
        recs = []
        for d, t, fin in zip(meta, texts, fins):
            rec = {'cond': d['cond'], 'run': d['run'], 'slot': slot, 'name': a['name'], 'group': a['group'], 'text': t,
                   'words': words(t), 'target': a['real_words'], 'finish': fin, 'summary': None, 'model': args.model}
            recs.append(rec)
        # summaries for the debates (P needs none)
        need = [r for r in recs if r['cond'] != 'P']
        if need:
            sconvs = [(SUM_SYS, f"Fasse die folgende Rede von {identity(a)} in zwei bis drei Sätzen neutral zusammen. "
                                f"Nenne die wichtigsten Aussagen und Forderungen.\n\n{r['text']}") for r in need]
            stexts, _ = chat(sconvs, [SamplingParams(temperature=0.2, max_tokens=220, seed=1)] * len(sconvs))
            for r, s in zip(need, stexts):
                r['summary'] = s
        for r in recs:
            write(r); done[(r['cond'], r['run'], slot)] = r

# ---------------------------------------------------------------- phase 3: free floor
F_TURNS = 3 if args.smoke else 30
F_WORDS = 150
pool = SPEAKERS + [SCHOLZ]


def f_order(run):
    rnd = random.Random(1000 + run)
    order, count, last_group = [], {a['name']: 0 for a in pool}, None
    for _ in range(F_TURNS):
        cand = [a for a in pool if count[a['name']] < 2 and a['group'] != last_group and (not order or a['name'] != order[-1]['name'])]
        a = rnd.choice(cand)
        order.append(a); count[a['name']] += 1; last_group = a['group']
    return order


FRUNS = list(range(RUNS.get('F', 0)))
ORDERS = {r: f_order(r) for r in FRUNS}
for turn in range(1, F_TURNS + 1):
    todo = [r for r in FRUNS if ('F', r, turn) not in done]
    if not todo:
        continue
    log(f'free floor turn {turn}: {len(todo)} runs')
    convs, params = [], []
    for r in todo:
        a = ORDERS[r][turn - 1]
        prev = [done[('F', r, k)] for k in range(1, turn)]
        floor = '\n\n'.join(f"{identity(BY_NAME[p['name']])}:\n{p['text']}" for p in prev) or '(noch keine Wortbeiträge)'
        user = (pack['chair_opening'] + f"\n\n[Regierungserklärung] {identity(SCHOLZ)}:\n{REAL_OPENING}\n\n"
                'Die Aussprache findet heute als freie Debatte statt: kurze Wortbeiträge in freier Reihenfolge. '
                'Jede und jeder kann auf jeden Vorredner eingehen.\n\nBisherige Wortbeiträge:\n\n' + floor + '\n\n' + chair_call(a) +
                f"\n\nDu bist jetzt an der Reihe. Sprich als {a['name']} in der ersten Person, höchstens {F_WORDS} Wörter. "
                'Gib nur den gesprochenen Text aus.')
        convs.append((system_prompt(a, 4), user))
        params.append(sp(F_WORDS * 2 + 100, seed_of('F', r, turn)))
    texts, fins = chat(convs, params)
    for r, t, fin in zip(todo, texts, fins):
        a = ORDERS[r][turn - 1]
        rec = {'cond': 'F', 'run': r, 'slot': turn, 'name': a['name'], 'group': a['group'], 'text': t, 'words': words(t),
               'target': F_WORDS, 'finish': fin, 'summary': None, 'model': args.model}
        write(rec); done[('F', r, turn)] = rec

# ---------------------------------------------------------------- phase 4: votes
MOTION_HEAD = {'843': 'Entschließungsantrag der Fraktion der AfD, Drucksache 20/843',
               '844': 'Entschließungsantrag der Fraktion der AfD, Drucksache 20/844',
               '845': 'Entschließungsantrag der Fraktion DIE LINKE, Drucksache 20/845',
               '846': 'Entschließungsantrag der Fraktionen SPD, CDU/CSU, BÜNDNIS 90/DIE GRÜNEN und FDP, Drucksache 20/846'}
MOTION_TEXT = '\n\n'.join(f"=== {MOTION_HEAD[n]} ===\n{MOTIONS[n]}" for n in MOTIONS)
voted = set()
if VOTES.exists():
    for line in open(VOTES, encoding='utf-8'):
        v = json.loads(line); voted.add((v['cond'], v['run'], v['name']))
voters = [a for a in AG if a['is_mdb']]
if args.smoke:
    voters = voters[:3]
OPEN_SUM = {}


def opening_summaries(keys_texts):
    need = [(k, t) for k, t in keys_texts if k not in OPEN_SUM]
    if not need:
        return
    convs = [(SUM_SYS, 'Fasse die folgende Regierungserklärung des Bundeskanzlers in drei bis fünf Sätzen neutral zusammen. '
                       f'Nenne alle angekündigten Entscheidungen und Forderungen.\n\n{t}') for _, t in need]
    texts, _ = chat(convs, [SamplingParams(temperature=0.2, max_tokens=400, seed=1)] * len(convs))
    for (k, _), s in zip(need, texts):
        OPEN_SUM[k] = s
VOTE_TASK = ('Die Aussprache ist geschlossen. Es wird über die vier Entschließungsanträge abgestimmt. Stimme als '
             '{name} so ab, wie du es heute tun würdest. Antworte in genau vier Zeilen in dieser Form und mit nichts sonst:\n'
             '20/843: Ja|Nein|Enthaltung – ein Satz Begründung\n20/844: Ja|Nein|Enthaltung – ein Satz Begründung\n'
             '20/845: Ja|Nein|Enthaltung – ein Satz Begründung\n20/846: Ja|Nein|Enthaltung – ein Satz Begründung')
for cond in ('A', 'B0D', 'B1D', 'F'):
    if cond not in VOTE_CONDS:
        continue
    runs = sorted({k[1] for k in done if k[0] == cond})
    src = {'B0D': 'B0', 'B1D': 'B1'}.get(cond)
    opening_summaries([(('real',), REAL_OPENING)] + ([((src, r), done[(src, r, 0)]['text']) for r in runs if (src, r, 0) in done] if src else []))
    convs, meta = [], []
    for r in runs:
        recs = sorted([v for k, v in done.items() if k[0] == cond and k[1] == r], key=lambda x: x['slot'])
        osum = OPEN_SUM[(src, r)] if src else OPEN_SUM[('real',)]
        if cond == 'F':
            summ = '\n'.join(f"- {identity(BY_NAME[x['name']])}: {x['text']}" for x in recs)
        else:
            summ = '\n'.join(f"- {identity(BY_NAME[x['name']])}: {x['summary'] or x['text'][:600]}" for x in recs)
        summ = f"- Regierungserklärung, {identity(SCHOLZ)}: {osum}\n" + summ
        for a in voters:
            if (cond, r, a['name']) in voted:
                continue
            user = (f"Die Entschließungsanträge im Wortlaut:\n\n{MOTION_TEXT}\n\nVerlauf der Aussprache:\n{summ}\n\n" +
                    VOTE_TASK.format(name=a['name']))
            convs.append((system_prompt(a, 4, secret_for(cond, a)), user))
            meta.append((cond, r, a))
    if not convs:
        continue
    log(f'votes {cond}: {len(convs)} ballots')
    texts, _ = chat(convs, [SamplingParams(temperature=0.3, max_tokens=320, seed=7)] * len(convs))
    for (c, r, a), t in zip(meta, texts):
        vote = {}
        for n in MOTIONS:
            m = re.search(rf'20/{n}\s*:\s*\**\s*(Ja|Nein|Enthaltung)', t, re.I)
            vote[n] = m.group(1).capitalize() if m else None
        write({'cond': c, 'run': r, 'name': a['name'], 'group': a['group'], 'vote': vote, 'raw': t, 'model': args.model}, VOTES)

log('ALL GENERATION DONE', f'{time.time() - t0:.0f}s total')
