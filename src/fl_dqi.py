"""Discourse Quality Index classifiers after Falk and Lapesa (2022, 'Scaling up Discourse Quality
Annotation for Political Science', LREC; code github.com/blubberli/empiricaldqi).

They fine-tune a transformer (roberta-base) on Europolis comments labelled with the DQI (Steenbergen
et al. 2003; Europolis coding by Gerber et al.) and evaluate with 5-fold cross-validation, macro-F1.
CHANGES here, because our speeches are German: the German translation of the same Europolis comments
released with AQuA (data/europolis/europolis_de_translated.csv, 910 comments), a German encoder
(deepset/gbert-base) instead of roberta-base, and our own stratified 5 folds (seed 42), because their
split files hold comment IDs whose texts are only available from the authors on request.
Training settings: lr 2e-5, 4 epochs, batch 16, max length 256, weight decay 0.01, seed 42 (standard
fine-tuning values, not taken from their paper). Dimensions: justification level (4 levels),
content of justification / common good (3 levels), respect toward groups (3 levels), storytelling (0/1),
interactivity (4 levels, run second), on the label scales of the Europolis coding as released with AQuA.

Usage:
  python fl_dqi.py cv                    -> 5-fold CV report (macro-F1 vs majority baseline) per dimension
  python fl_dqi.py fit                   -> train on all 910 comments, save one model per dimension
  python fl_dqi.py predict in.tsv col out.tsv
"""
import json, os, sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments,
                          set_seed, DataCollatorWithPadding)


class Enc(torch.utils.data.Dataset):
    def __init__(self, df, tok):
        self.enc = tok(df['text'].tolist(), truncation=True, max_length=256)
        self.y = df['label'].tolist()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item['labels'] = self.y[i]
        return item

DATA = '/projects/ancz7294/ext/AQuA/data/europolis/europolis_de_translated.csv'
OUT = '/projects/ancz7294/er/fl_models'
MODEL = 'deepset/gbert-base'
ALL_DIMS = {'justification': 4, 'cGood': 3, 'respect': 3, 'storytelling': 2, 'interactivity': 4}
DIMS = {k: ALL_DIMS[k] for k in os.environ.get('FL_DIMS', 'justification,cGood,respect,storytelling').split(',')}


def load(dim):
    d = pd.read_csv(DATA, sep='\t')
    d = d[d['comment_de'].notna() & d[dim].notna()].reset_index(drop=True)
    d['label'] = d[dim].astype(int)
    return d[['comment_de', 'label']].rename(columns={'comment_de': 'text'})


def train(df, n, outdir, tok):
    set_seed(42)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=n)
    ds = Enc(df, tok)
    args = TrainingArguments(output_dir=outdir, learning_rate=2e-5, num_train_epochs=4,
                             per_device_train_batch_size=16, weight_decay=0.01, seed=42,
                             save_strategy='no', logging_steps=50, report_to=[])
    tr = Trainer(model=model, args=args, train_dataset=ds, data_collator=DataCollatorWithPadding(tok))
    tr.train()
    return tr


def predict_texts(model, tok, texts, bs=64):
    dev = next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], truncation=True, max_length=256, padding=True, return_tensors='pt').to(dev)
        with torch.no_grad():
            out.append(model(**enc).logits.argmax(1).cpu().numpy())
    return np.concatenate(out)


def cv():
    tok = AutoTokenizer.from_pretrained(MODEL)
    rep = {}
    for dim, n in DIMS.items():
        df = load(dim)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        f1s, base = [], []
        for k, (tr_i, te_i) in enumerate(skf.split(df, df['label'])):
            tr = train(df.iloc[tr_i].reset_index(drop=True), n, f'{OUT}/tmp', tok)
            p = predict_texts(tr.model, tok, df.iloc[te_i]['text'].tolist())
            y = df.iloc[te_i]['label'].values
            f1s.append(f1_score(y, p, average='macro'))
            maj = np.bincount(df.iloc[tr_i]['label']).argmax()
            base.append(f1_score(y, np.full_like(y, maj), average='macro'))
            print(dim, k, round(f1s[-1], 3), flush=True)
        rep[dim] = {'macro_f1_mean': float(np.mean(f1s)), 'macro_f1_sd': float(np.std(f1s)),
                    'majority_macro_f1': float(np.mean(base)), 'folds': [float(x) for x in f1s], 'n': len(df)}
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(f"{OUT}/cv_report_{'_'.join(DIMS)}.json", 'w'), indent=1)
    print('FLCV', json.dumps(rep), flush=True)


def fit():
    tok = AutoTokenizer.from_pretrained(MODEL)
    for dim, n in DIMS.items():
        tr = train(load(dim), n, f'{OUT}/tmp', tok)
        tr.model.save_pretrained(f'{OUT}/{dim}')
        tok.save_pretrained(f'{OUT}/{dim}')
    print('FLFIT', flush=True)


def predict(inp, col, outp):
    df = pd.read_csv(inp, sep='\t')
    texts = df[col].astype(str).tolist()
    for dim in [d for d in ALL_DIMS if os.path.isdir(f'{OUT}/{d}')]:
        tok = AutoTokenizer.from_pretrained(f'{OUT}/{dim}')
        model = AutoModelForSequenceClassification.from_pretrained(f'{OUT}/{dim}')
        if torch.cuda.is_available():
            model = model.cuda()
        df['fl_' + dim] = predict_texts(model, tok, texts)
    if os.environ.get('DROP_TEXT'):
        df = df.drop(columns=[col])
    df.to_csv(outp, sep='\t', index=False)
    print('FLPRED', len(df), flush=True)


if __name__ == '__main__':
    {'cv': lambda: cv(), 'fit': lambda: fit(), 'predict': lambda: predict(*sys.argv[2:5])}[sys.argv[1]]()
