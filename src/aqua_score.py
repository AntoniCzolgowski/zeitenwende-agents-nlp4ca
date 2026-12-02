"""AQuA deliberative quality scores (Behrendt, Wagner, Ziegele, Wilms, Stoll, Heinbach, Harmeling,
DELITE 2024; code and German adapters: github.com/mabehrendt/AQuA, Apache 2.0).

Same model, adapters, weights and normalisation as their inference_parallel_de.py: 20 adapters on
bert-base-multilingual-cased run in parallel, each gives a 0/1 prediction for one deliberation aspect,
the score is the weighted sum of the 20 predictions mapped to [0, 5] with their min and max.
Only change: batches are padded per batch (sorted by length) instead of to the longest text in the
whole file, which leaves predictions unchanged because padding is masked; truncation at 512 tokens
as in their code. Run in the 'aqua' env (adapter-transformers 3.2.1).

Usage: python aqua_score.py input.tsv text_col output.tsv [--validate]
--validate reruns their own Europolis example and reports agreement with their released output.
"""
import sys, time
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
try:  # 'aqua' env: adapter-transformers 3.2.1, the library AQuA was released with (CPU only here)
    from transformers import AutoAdapterModel
    from transformers.adapters.composition import Parallel
    LIB = 'adapter-transformers'
except ImportError:  # 'dq' env: its successor, the adapters library, for the Blackwell GPU
    from adapters import AutoAdapterModel
    from adapters.composition import Parallel
    LIB = 'adapters'

AQUA = '/projects/ancz7294/ext/AQuA'
TASKS = ["relevance", "fact", "opinion", "justification", "solproposal", "addknowledge", "question",
         "refusers", "refmedium", "refcontents", "refpersonal", "refformat", "address", "respect",
         "screaming", "vulgar", "insult", "sarcasm", "discrimination", "storytelling"]
WEIGHTS = np.array([0.20908452, 0.18285757, -0.11069402, 0.29000763, 0.39535126, 0.14655912, -0.07331445,
                    -0.03768367, 0.07019062, -0.02847408, 0.21126469, -0.02674237, 0.01482095, 0.00732909,
                    -0.01900971, -0.04995486, -0.05884586, -0.15170863, 0.02934227, 0.10628146])
MAXV, MINV = 4.989267539999999, -1.66928295


def load():
    tok = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
    model = AutoAdapterModel.from_pretrained("bert-base-multilingual-cased")
    for i, t in enumerate(TASKS):
        model.load_adapter(f"{AQUA}/trained adapters/{t}", load_as=f"adapter{i}", with_head=True,
                           set_active=True, source="hf")
    model.active_adapters = Parallel(*[f"adapter{i}" for i in range(len(TASKS))])
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return tok, model


def predict(texts, tok, model, bs=int(__import__('os').environ.get('BS', '32'))):
    dev = next(model.parameters()).device
    lens = [len(t) for t in texts]
    order = np.argsort(lens)
    preds = np.zeros((len(texts), len(TASKS)), dtype=int)
    t0 = time.time()
    for b in range(0, len(texts), bs):
        idx = order[b:b + bs]
        enc = tok([texts[i] for i in idx], return_tensors='pt', padding=True, truncation=True)
        with torch.no_grad():
            out = model(input_ids=enc['input_ids'].to(dev), attention_mask=enc['attention_mask'].to(dev))
        for j in range(len(TASKS)):
            preds[idx, j] = out[j].logits.argmax(1).cpu().numpy()
        if (b // bs) % 50 == 0:
            print(f'{b}/{len(texts)} {time.time()-t0:.0f}s', flush=True)
    return preds


def score(preds):
    return (preds @ WEIGHTS - MINV) / (MAXV - MINV) * 5


def main():
    torch.set_num_threads(int(__import__('os').environ.get('NTHREADS', '30')))
    tok, model = load()
    if '--validate' in sys.argv:
        ref = pd.read_csv(f'{AQUA}/output/europolis/europolis_inference.csv', sep='\t')
        ref = ref[ref['comment_de'].notna()].reset_index(drop=True)
        p = predict(ref['comment_de'].tolist(), tok, model)
        agree = {t: float((p[:, j] == ref[t + '_ad'].values).mean()) for j, t in enumerate(TASKS)}
        corr = float(np.corrcoef(score(p), ref['score'].values)[0, 1])
        print('LIB', LIB, 'DEVICE', next(model.parameters()).device, flush=True)
        print('AGREEMENT', agree, flush=True)
        pd.DataFrame(p, columns=TASKS).to_csv(f'aqua_val_preds_{LIB}.tsv', sep='\t', index=False)
        print('SCORE_CORR', corr, 'MEAN_ABS_DIFF', float(np.abs(score(p) - ref['score'].values).mean()), flush=True)
        return
    inp, col, outp = sys.argv[1:4]
    df = pd.read_csv(inp, sep='\t')
    df = df[df[col].notna()].reset_index(drop=True)
    p = predict(df[col].astype(str).tolist(), tok, model)
    for j, t in enumerate(TASKS):
        df[t + '_ad'] = p[:, j]
    df['aqua'] = score(p)
    if __import__('os').environ.get('DROP_TEXT'):
        df = df.drop(columns=[col])
    df.to_csv(outp, sep='\t', index=False)
    print('AQUADONE', len(df), flush=True)


if __name__ == '__main__':
    main()
