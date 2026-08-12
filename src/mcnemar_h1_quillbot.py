"""
McNemar's test: RoBERTa-base vs H1-RoBERTa+BiLSTM on QuillBot attack (500 samples).

Method matches notebooks/15_hybrid_ensemble_local.ipynb (Cell 13):
  - statsmodels.stats.contingency_tables.mcnemar(exact=False, correction=True)
  - b = cases where RoBERTa correct, H1 wrong
  - c = cases where RoBERTa wrong, H1 correct
  - chi2 = (|b-c| - 1)^2 / (b+c)   [McNemar with continuity correction]

Sanity check: must reproduce RoBERTa vs H4 result: chi2=7.5789, p=0.0059 (b=3, c=16)

Run: python src/mcnemar_h1_quillbot.py
Requires: models/checkpoints/roberta_bilstm/best_model.pt  (download from Google Drive)
"""

import os, sys, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    RobertaTokenizerFast,
    RobertaForSequenceClassification,
    RobertaModel,
)
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUILLBOT_CSV  = os.path.join(PROJECT_ROOT, 'data', 'adversarial', 'quillbot', 'quillbot_samples.csv')
ROBERTA_PATH  = os.path.join(PROJECT_ROOT, 'models', 'checkpoints', 'roberta-hc3-best')
H1_CKPT_PATH  = os.path.join(PROJECT_ROOT, 'models', 'checkpoints', 'roberta_bilstm', 'best_model.pt')
RESULTS_CSV   = os.path.join(PROJECT_ROOT, 'results', 'metrics', 'mcnemar_test_results.csv')
PRED_CACHE    = os.path.join(PROJECT_ROOT, 'results', 'metrics', 'mcnemar_roberta_quillbot_preds_cache.json')

DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 16

print(f'Device: {DEVICE}')
print(f'Project root: {PROJECT_ROOT}\n')


# ── STEP 0: Sanity-check — verify McNemar formula matches nb15 ─────────────────
print('=' * 60)
print('STEP 0  Sanity check — reproduce known H4 result')
print('=' * 60)
b_h4, c_h4 = 3, 16
table_h4 = np.array([[0, b_h4], [c_h4, 0]])  # [[a,b],[c,d]] — only off-diag matters
res_h4 = sm_mcnemar(table_h4, exact=False, correction=True)
print(f'  Expected : chi2=7.5789, p=0.0059  (b={b_h4}, c={c_h4})')
print(f'  Got      : chi2={res_h4.statistic:.4f}, p={res_h4.pvalue:.4f}')
assert abs(res_h4.statistic - 7.5789) < 0.001, (
    f'FORMULA MISMATCH! Got chi2={res_h4.statistic:.4f}, expected 7.5789. '
    'Ensure statsmodels >= 0.13 with exact=False, correction=True.'
)
print('  PASS — formula and package match nb15 exactly\n')


# ── STEP 1: Load QuillBot samples ─────────────────────────────────────────────
print('=' * 60)
print('STEP 1  Load QuillBot attack dataset')
print('=' * 60)
df = pd.read_csv(QUILLBOT_CSV)
if 'success' in df.columns:
    df = df[df['success'] == True].reset_index(drop=True)
texts = df['rewritten_text'].astype(str).tolist()
print(f'  Loaded {len(texts)} successfully rewritten QuillBot samples')
print(f'  All true labels = 1 (AI-origin samples)\n')


# ── Shared tokenisation dataset class ─────────────────────────────────────────
class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length):
        self.enc = tokenizer(
            texts, max_length=max_length,
            padding='max_length', truncation=True
        )
    def __len__(self):
        return len(self.enc['input_ids'])
    def __getitem__(self, i):
        return {k: torch.tensor(v[i], dtype=torch.long) for k, v in self.enc.items()}


# ── STEP 2: RoBERTa predictions ───────────────────────────────────────────────
print('=' * 60)
print('STEP 2  RoBERTa-base inference on 500 QuillBot samples')
print('        (max_length=512, matching nb10/nb15 individual-model config)')
print('=' * 60)

if os.path.exists(PRED_CACHE):
    print(f'  Loading cached RoBERTa predictions from: {PRED_CACHE}')
    with open(PRED_CACHE) as f:
        cache = json.load(f)
    roberta_preds = cache['roberta_preds']
else:
    print(f'  Loading RoBERTa checkpoint from: {ROBERTA_PATH}')
    rob_tok   = RobertaTokenizerFast.from_pretrained(ROBERTA_PATH)
    rob_model = RobertaForSequenceClassification.from_pretrained(ROBERTA_PATH).to(DEVICE)
    rob_model.eval()

    loader = DataLoader(TextDataset(texts, rob_tok, 512), batch_size=BATCH_SIZE, shuffle=False)
    roberta_preds = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            inputs = {k: v.to(DEVICE) for k, v in batch.items()}
            logits = rob_model(**inputs).logits
            preds  = torch.argmax(logits, dim=-1)
            roberta_preds.extend(preds.cpu().numpy().tolist())
            if (i + 1) % 5 == 0:
                print(f'    Batch {i+1}/{len(loader)}')

    del rob_model
    torch.cuda.empty_cache()

    with open(PRED_CACHE, 'w') as f:
        json.dump({'roberta_preds': roberta_preds}, f)
    print(f'  Cached to: {PRED_CACHE}')

roberta_correct = sum(p == 1 for p in roberta_preds)
roberta_recall  = roberta_correct / len(roberta_preds)
print(f'  RoBERTa correct : {roberta_correct}/{len(roberta_preds)}  '
      f'recall={roberta_recall:.4f}  (expected ~0.866)\n')


# ── STEP 3: H1 (RoBERTa + BiLSTM) predictions ────────────────────────────────
print('=' * 60)
print('STEP 3  H1 RoBERTa+BiLSTM inference on 500 QuillBot samples')
print('        (max_length=128, matching nb14 H1 training config)')
print('=' * 60)

if not os.path.exists(H1_CKPT_PATH):
    print(f'\n  ERROR: H1 checkpoint not found.')
    print(f'  Expected at: {H1_CKPT_PATH}')
    print()
    print('  HOW TO FIX:')
    print('  1. Open Google Drive in a browser')
    print('  2. Navigate to: My Drive / MSc-AI-Detection / models / checkpoints / roberta_bilstm /')
    print('  3. Download: best_model.pt')
    print(f'  4. Place it at: {H1_CKPT_PATH}')
    print('     (create the roberta_bilstm folder if needed)')
    print('  5. Re-run this script: python src/mcnemar_h1_quillbot.py')
    print()
    print('  RoBERTa predictions have been cached to:')
    print(f'  {PRED_CACHE}')
    print('  The script will NOT re-run RoBERTa inference on the next run.')
    sys.exit(1)


class RoBERTaBiLSTM(nn.Module):
    """
    H1 architecture — must exactly match nb14 Cell 9 definition.
    Frozen RoBERTa-base + Bidirectional LSTM head.
    lstm_hidden=256, lstm_layers=2, dropout=0.3
    """
    def __init__(self, lstm_hidden=256, lstm_layers=2, dropout=0.3):
        super().__init__()
        self.roberta = RobertaModel.from_pretrained('roberta-base')
        for p in self.roberta.parameters():
            p.requires_grad = False
        hidden = self.roberta.config.hidden_size  # 768
        self.bilstm = nn.LSTM(
            input_size=hidden, hidden_size=lstm_hidden,
            num_layers=lstm_layers, batch_first=True, bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
        )

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            out = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        _, (h_n, _) = self.bilstm(out.last_hidden_state)
        fwd = h_n[-2]; bwd = h_n[-1]
        return self.classifier(torch.cat([fwd, bwd], dim=-1))


print(f'  Building H1 and loading checkpoint from: {H1_CKPT_PATH}')
h1_model = RoBERTaBiLSTM().to(DEVICE)
h1_model.load_state_dict(torch.load(H1_CKPT_PATH, map_location=DEVICE))
h1_model.eval()
print('  H1 checkpoint loaded.\n')

h1_tok = RobertaTokenizerFast.from_pretrained('roberta-base')
loader  = DataLoader(TextDataset(texts, h1_tok, 128), batch_size=BATCH_SIZE, shuffle=False)

h1_preds = []
with torch.no_grad():
    for i, batch in enumerate(loader):
        input_ids      = batch['input_ids'].to(DEVICE)
        attention_mask = batch['attention_mask'].to(DEVICE)
        logits = h1_model(input_ids, attention_mask)
        preds  = torch.argmax(logits, dim=-1)
        h1_preds.extend(preds.cpu().numpy().tolist())
        if (i + 1) % 5 == 0:
            print(f'    Batch {i+1}/{len(loader)}')

del h1_model
torch.cuda.empty_cache()

h1_correct = sum(p == 1 for p in h1_preds)
h1_recall  = h1_correct / len(h1_preds)
print(f'  H1 correct : {h1_correct}/{len(h1_preds)}  '
      f'recall={h1_recall:.4f}  (expected ~0.952)\n')


# ── STEP 4: Build 2x2 contingency table and run McNemar's test ────────────────
print('=' * 60)
print('STEP 4  McNemar contingency table and test')
print('        All true labels = 1; correct = predicted 1')
print('=' * 60)

# For these 500 AI-only samples, "correct" = predicts 1
a = sum(1 for r, h in zip(roberta_preds, h1_preds) if r == 1 and h == 1)  # both correct
b = sum(1 for r, h in zip(roberta_preds, h1_preds) if r == 1 and h == 0)  # RoBERTa✓ H1✗
c = sum(1 for r, h in zip(roberta_preds, h1_preds) if r == 0 and h == 1)  # RoBERTa✗ H1✓
d = sum(1 for r, h in zip(roberta_preds, h1_preds) if r == 0 and h == 0)  # both wrong

print(f'  Contingency table (true label = 1 throughout):')
print(f'              H1 correct   H1 wrong')
print(f'  Rob✓            {a:>4}         {b:>4}    (RoBERTa correct)')
print(f'  Rob✗            {c:>4}         {d:>4}    (RoBERTa wrong)')
print(f'  b={b}  c={c}  (b+c={b+c})')
print()

# sanity: check recalls add up
assert a + b == roberta_correct,  f'a+b={a+b} != roberta_correct={roberta_correct}'
assert a + c == h1_correct,       f'a+c={a+c} != h1_correct={h1_correct}'
assert a + b + c + d == len(texts), 'contingency table does not sum to 500'

# McNemar's test — same package/flags as nb15
table = np.array([[a, b], [c, d]])
result = sm_mcnemar(table, exact=False, correction=True)
chi2_stat = round(result.statistic, 4)
p_value   = round(result.pvalue, 4)
significant = p_value < 0.05

# Manual check against formula
manual_chi2 = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) > 0 else 0.0
assert abs(manual_chi2 - chi2_stat) < 0.001, 'statsmodels result disagrees with manual formula'


# ── STEP 5: Report ────────────────────────────────────────────────────────────
print('=' * 60)
print('STEP 5  Results')
print('=' * 60)
print(f'  Comparison   : RoBERTa-base vs H1-RoBERTa+BiLSTM (QuillBot attack, n=500)')
print(f'  b            : {b}  (RoBERTa correct, H1 wrong)')
print(f'  c            : {c}  (RoBERTa wrong, H1 correct)')
print(f'  chi2         : {chi2_stat}')
print(f'  p-value      : {p_value}')
print(f'  Significant  : {"YES (p < 0.05)" if significant else "No (p >= 0.05)"}')
print()
if significant:
    winner = 'H1 corrects more RoBERTa errors than vice versa' if c > b else 'RoBERTa corrects more H1 errors'
    print(f'  Interpretation: Significant difference. {winner}.')
else:
    print('  Interpretation: No significant difference in error rate (H0 not rejected).')


# ── STEP 6: Append to mcnemar_test_results.csv ────────────────────────────────
print('=' * 60)
print('STEP 6  Append to mcnemar_test_results.csv')
print('=' * 60)
mcn_df = pd.read_csv(RESULTS_CSV)
new_row = {
    'comparison': 'RoBERTa vs H1-RoBERTa+BiLSTM',
    'chi2_stat':  chi2_stat,
    'p_value':    p_value,
    'b':          b,
    'c':          c,
    'significant': significant,
}
# Avoid duplicate rows
if 'RoBERTa vs H1-RoBERTa+BiLSTM' in mcn_df['comparison'].values:
    mcn_df = mcn_df[mcn_df['comparison'] != 'RoBERTa vs H1-RoBERTa+BiLSTM']
mcn_df = pd.concat([mcn_df, pd.DataFrame([new_row])], ignore_index=True)
mcn_df.to_csv(RESULTS_CSV, index=False)

print(f'  Saved to: {RESULTS_CSV}')
print()
print('  Final mcnemar_test_results.csv:')
print(mcn_df.to_string(index=False))
print()
print('Done.')
