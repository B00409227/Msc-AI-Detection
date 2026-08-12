"""
Generate confusion matrices for all five individual AI-text detection models
on the clean HC3 test set (11,820 samples).

Models:
  1. RoBERTa-base       — from cached predictions_original.csv (sanity check)
  2. BERT-base          — from models/checkpoints/bert-hc3-best/
  3. DistilBERT         — from models/checkpoints/distilbert-hc3-best/
  4. Hello-SimpleAI     — Hello-SimpleAI/chatgpt-detector-roberta (HuggingFace Hub)
  5. Logistic Regression — models/logistic_regression/lr_model.pkl

CM format matches cm_original_test.csv exactly:
  ,Pred Human,Pred AI
  Actual Human,TN,FP
  Actual AI,FN,TP

Sanity check: RoBERTa must give TN=7821 FP=67 FN=2 TP=3930.

Run: python src/generate_confusion_matrices.py
"""

import os, sys, json, pickle, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import confusion_matrix

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_CSV      = os.path.join(PROJECT_ROOT, 'data', 'processed', 'test.csv')
PRED_ORIG_CSV = os.path.join(PROJECT_ROOT, 'results', 'metrics', 'predictions_original.csv')
ROBERTA_PATH  = os.path.join(PROJECT_ROOT, 'models', 'checkpoints', 'roberta-hc3-best')
BERT_PATH     = os.path.join(PROJECT_ROOT, 'models', 'checkpoints', 'bert-hc3-best')
DISTILBERT_PATH = os.path.join(PROJECT_ROOT, 'models', 'checkpoints', 'distilbert-hc3-best')
LR_PATH       = os.path.join(PROJECT_ROOT, 'models', 'logistic_regression', 'lr_model.pkl')
CM_DIR        = os.path.join(PROJECT_ROOT, 'results', 'confusion_matrices')
os.makedirs(CM_DIR, exist_ok=True)

DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_LENGTH = 512
BATCH_SIZE = 32
REFERENCE_CM = {'TN': 7821, 'FP': 67, 'FN': 2, 'TP': 3930}

print(f'Device      : {DEVICE}')
if torch.cuda.is_available():
    print(f'GPU         : {torch.cuda.get_device_name(0)}')
print(f'Project root: {PROJECT_ROOT}\n')


# ── Helpers ────────────────────────────────────────────────────────────────────
class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=MAX_LENGTH):
        self.enc = tokenizer(
            texts, max_length=max_length,
            padding='max_length', truncation=True
        )
    def __len__(self):
        return len(self.enc['input_ids'])
    def __getitem__(self, i):
        return {k: torch.tensor(v[i], dtype=torch.long) for k, v in self.enc.items()}


def run_transformer_inference(model_path_or_name, texts, label_col_is_ai=None):
    """
    Load a HuggingFace classification model and return integer predictions
    aligned so that 1 = AI-generated, 0 = Human.

    label_col_is_ai: override which output index means AI.
                     None = auto-detect from config.id2label.
    """
    print(f'  Loading: {model_path_or_name}')
    tokenizer = AutoTokenizer.from_pretrained(model_path_or_name)
    model     = AutoModelForSequenceClassification.from_pretrained(model_path_or_name)
    model     = model.to(DEVICE)
    model.eval()

    # Detect label mapping
    id2label = model.config.id2label
    print(f'  id2label: {id2label}')

    # Find which output index corresponds to AI/ChatGPT
    ai_idx = None
    for idx, lbl in id2label.items():
        lbl_lower = lbl.lower()
        if any(k in lbl_lower for k in ('ai', 'chatgpt', 'machine', 'generated', 'gpt', '1')):
            ai_idx = int(idx)
            break
    if ai_idx is None:
        # Fallback: assume index 1 = AI (standard binary convention)
        ai_idx = 1
        print(f'  WARNING: could not auto-detect AI label — assuming index 1 = AI')
    print(f'  AI output index: {ai_idx}  (label: {id2label[ai_idx]})')

    dataset = TextDataset(texts, tokenizer)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    raw_preds = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            inputs = {k: v.to(DEVICE) for k, v in batch.items()}
            logits = model(**inputs).logits
            preds  = torch.argmax(logits, dim=-1).cpu().numpy()
            raw_preds.extend(preds.tolist())
            if (i + 1) % 10 == 0 or (i + 1) == len(loader):
                print(f'    Batch {i+1}/{len(loader)}', end='\r')

    print()
    del model
    torch.cuda.empty_cache()

    # Remap so that 1 = AI throughout (consistent with test.csv labels)
    if ai_idx == 1:
        return raw_preds                          # already correct
    else:
        return [1 - p for p in raw_preds]        # flip 0↔1


def save_cm(cm_array, filename, label):
    """Save 2x2 CM to CSV in reference format, print, and return DataFrame."""
    df = pd.DataFrame(
        cm_array,
        index=['Actual Human', 'Actual AI'],
        columns=['Pred Human', 'Pred AI']
    )
    path = os.path.join(CM_DIR, filename)
    df.to_csv(path)
    tn, fp, fn, tp = cm_array[0, 0], cm_array[0, 1], cm_array[1, 0], cm_array[1, 1]
    acc = (tn + tp) / (tn + fp + fn + tp)
    print(f'\n  {label}')
    print(f'  TN={tn}  FP={fp}  FN={fn}  TP={tp}  Acc={acc:.4f}')
    print(f'  Saved: {path}')
    return df


results = {}


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 1 — RoBERTa-base  (cached predictions)
# ══════════════════════════════════════════════════════════════════════════════
print('=' * 62)
print('MODEL 1 — RoBERTa-base  (using predictions_original.csv)')
print('=' * 62)

pred_df = pd.read_csv(PRED_ORIG_CSV)
test_df = pd.read_csv(TEST_CSV)

assert len(pred_df) == 11820, f'predictions_original.csv has {len(pred_df)} rows, expected 11820'
assert len(test_df) == 11820, f'test.csv has {len(test_df)} rows, expected 11820'

# Verify labels match (same order)
if not (pred_df['label'] == test_df['label']).all():
    # Labels differ — recalculate from pred_df alone
    print('  NOTE: test.csv label order differs; using pred_df labels as ground truth')
    y_true = pred_df['label'].tolist()
else:
    y_true = test_df['label'].tolist()

y_pred_rob = pred_df['predicted_label'].tolist()
cm_rob = confusion_matrix(y_true, y_pred_rob, labels=[0, 1])

# Sanity check
tn, fp, fn, tp = cm_rob[0,0], cm_rob[0,1], cm_rob[1,0], cm_rob[1,1]
expected = REFERENCE_CM
if tn == expected['TN'] and fp == expected['FP'] and fn == expected['FN'] and tp == expected['TP']:
    print(f'  SANITY CHECK PASSED: TN={tn} FP={fp} FN={fn} TP={tp} — matches cm_original_test.csv exactly')
else:
    print(f'  SANITY CHECK FAILED!')
    print(f'  Got     : TN={tn} FP={fp} FN={fn} TP={tp}')
    print(f'  Expected: TN={expected["TN"]} FP={expected["FP"]} FN={expected["FN"]} TP={expected["TP"]}')
    sys.exit('Stopping — RoBERTa CM does not match reference. Check test set or predictions.')

results['RoBERTa'] = save_cm(cm_rob, 'cm_roberta_test.csv', 'cm_roberta_test.csv')
texts   = test_df['text'].astype(str).tolist()
y_true  = test_df['label'].tolist()


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 2 — BERT-base
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '=' * 62)
print('MODEL 2 — BERT-base')
print('=' * 62)

try:
    y_pred_bert = run_transformer_inference(BERT_PATH, texts)
except Exception as e:
    print(f'  Local tokenizer failed ({e}), falling back to bert-base-uncased hub tokenizer')
    from transformers import BertTokenizerFast, BertForSequenceClassification
    tok   = BertTokenizerFast.from_pretrained('bert-base-uncased')
    model = BertForSequenceClassification.from_pretrained(BERT_PATH).to(DEVICE)
    model.eval()
    dataset = TextDataset(texts, tok)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    y_pred_bert = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            inputs = {k: v.to(DEVICE) for k, v in batch.items()}
            preds  = torch.argmax(model(**inputs).logits, dim=-1).cpu().numpy()
            y_pred_bert.extend(preds.tolist())
            if (i+1) % 10 == 0 or (i+1) == len(loader):
                print(f'    Batch {i+1}/{len(loader)}', end='\r')
    print()
    del model; torch.cuda.empty_cache()

cm_bert = confusion_matrix(y_true, y_pred_bert, labels=[0, 1])
results['BERT'] = save_cm(cm_bert, 'cm_bert_test.csv', 'cm_bert_test.csv')


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 3 — DistilBERT
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '=' * 62)
print('MODEL 3 — DistilBERT')
print('=' * 62)

try:
    y_pred_dbt = run_transformer_inference(DISTILBERT_PATH, texts)
except Exception as e:
    print(f'  Local tokenizer failed ({e}), falling back to distilbert-base-uncased hub tokenizer')
    from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
    tok   = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')
    model = DistilBertForSequenceClassification.from_pretrained(DISTILBERT_PATH).to(DEVICE)
    model.eval()
    dataset = TextDataset(texts, tok)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    y_pred_dbt = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            inputs = {k: v.to(DEVICE) for k, v in batch.items()}
            preds  = torch.argmax(model(**inputs).logits, dim=-1).cpu().numpy()
            y_pred_dbt.extend(preds.tolist())
            if (i+1) % 10 == 0 or (i+1) == len(loader):
                print(f'    Batch {i+1}/{len(loader)}', end='\r')
    print()
    del model; torch.cuda.empty_cache()

cm_dbt = confusion_matrix(y_true, y_pred_dbt, labels=[0, 1])
results['DistilBERT'] = save_cm(cm_dbt, 'cm_distilbert_test.csv', 'cm_distilbert_test.csv')


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 4 — Hello-SimpleAI/chatgpt-detector-roberta
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '=' * 62)
print('MODEL 4 — Hello-SimpleAI/chatgpt-detector-roberta')
print('=' * 62)

y_pred_hsa = run_transformer_inference('Hello-SimpleAI/chatgpt-detector-roberta', texts)
cm_hsa = confusion_matrix(y_true, y_pred_hsa, labels=[0, 1])
results['HelloSimpleAI'] = save_cm(cm_hsa, 'cm_hellosimpleai_test.csv', 'cm_hellosimpleai_test.csv')


# ══════════════════════════════════════════════════════════════════════════════
# MODEL 5 — Logistic Regression + TF-IDF
# ══════════════════════════════════════════════════════════════════════════════
print('\n' + '=' * 62)
print('MODEL 5 — Logistic Regression + TF-IDF')
print('=' * 62)

print(f'  Loading: {LR_PATH}')
with open(LR_PATH, 'rb') as f:
    lr_obj = pickle.load(f)

print(f'  Object type: {type(lr_obj).__name__}')

# Handle Pipeline (TF-IDF bundled) vs bare classifier + separate vectorizer
if hasattr(lr_obj, 'steps'):
    print(f'  Pipeline steps: {[s[0] for s in lr_obj.steps]}')
    y_pred_lr = lr_obj.predict(texts)
elif hasattr(lr_obj, 'predict') and hasattr(lr_obj, 'coef_'):
    # Bare LR classifier — need TF-IDF. Check for h4_tfidf as fallback.
    print('  Bare LR classifier detected — looking for TF-IDF vectorizer...')
    tfidf_path = os.path.join(PROJECT_ROOT, 'models', 'logistic_regression', 'lr_tfidf.pkl')
    if not os.path.exists(tfidf_path):
        # H4 uses a different TF-IDF (500 features); standalone LR uses 50,000 features.
        # Try the notebook that trained the LR to find where it was saved.
        sys.exit(
            f'LR classifier is bare (no TF-IDF bundled) and no lr_tfidf.pkl found at {tfidf_path}.\n'
            'Please check which notebook trained the LR and where the TF-IDF was saved.'
        )
    with open(tfidf_path, 'rb') as f:
        tfidf = pickle.load(f)
    X = tfidf.transform(texts)
    y_pred_lr = lr_obj.predict(X)
else:
    sys.exit(f'Unrecognised LR object type: {type(lr_obj)}')

y_pred_lr = list(y_pred_lr)
cm_lr = confusion_matrix(y_true, y_pred_lr, labels=[0, 1])
results['LR'] = save_cm(cm_lr, 'cm_logisticregression_test.csv', 'cm_logisticregression_test.csv')


# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY — print all five CSVs
# ══════════════════════════════════════════════════════════════════════════════
print('\n\n' + '=' * 62)
print('ALL FIVE CONFUSION MATRICES')
print('=' * 62)

filenames = [
    ('cm_roberta_test.csv',           'RoBERTa-base'),
    ('cm_bert_test.csv',              'BERT-base'),
    ('cm_distilbert_test.csv',        'DistilBERT'),
    ('cm_hellosimpleai_test.csv',     'Hello-SimpleAI'),
    ('cm_logisticregression_test.csv','Logistic Regression'),
]

for fname, label in filenames:
    path = os.path.join(CM_DIR, fname)
    df   = pd.read_csv(path, index_col=0)
    print(f'\n── {label}  ({fname}) ──')
    print(df.to_string())

print('\nAll files saved to:', CM_DIR)
print('Done.')
