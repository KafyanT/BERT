# Colab script — запускать в Google Colab (Runtime → Change runtime type → T4 GPU):
# положить файл в корень Google Drive и выполнить в ячейке
#   from google.colab import drive; drive.mount('/content/drive')
#   %run /content/drive/MyDrive/bert_finetune_colab.py
# Пакеты не ставим: всё нужное (polars, torch, transformers, sklearn) уже есть в Colab, а свой torch ломает предустановленный torchvision.
#
# Fine-tune BERT (cross-encoder) на парах «запрос — заголовок» с таргетом item_contact.
# Схема: обучение на фолдах != VALID_FOLD, оценка NDCG@10 на VALID_FOLD (те же фолды,
# что в TF-IDF и Word2Vec/FastText экспериментах), сабмит на test, веса — на Google Drive.

import gc
import json
import math
import os
import random

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from google.colab import drive
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

import sklearn, transformers
print(', '.join(f'{m.__name__} {m.__version__}' for m in (pl, torch, transformers, np, sklearn)),
      '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'нет')

drive.mount('/content/drive')

DRIVE      = '/content/drive/MyDrive'
SEED       = 42
N_FOLDS    = 5
VALID_FOLD = 0
TARGET     = 'item_contact'

BERT_MODEL = 'cointegrated/rubert-tiny2'  # русскоязычный BERT, 29M параметров; крупнее — 'DeepPavlov/rubert-base-cased' (в ~10 раз медленнее)
MAX_LEN    = 48          # запрос (~3 слова) + заголовок (~5 слов) с запасом
TRAIN_ROWS = 2_000_000   # строк на обучение (случайная подвыборка обучающих фолдов)
EPOCHS     = 1
BATCH      = 256
LR         = 5e-5
WARMUP     = 0.06

SAVE_DIR = f'{DRIVE}/bert_ad_ranking'  # веса + токенизатор + метаданные

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
assert DEVICE == 'cuda', 'нужен GPU: Runtime → Change runtime type → T4 GPU'

random.seed(SEED)
np.random.seed(SEED)
set_seed(SEED)  # torch, cuda, инициализация головы, dropout
torch.backends.cudnn.benchmark = False


# scan_parquet читает только нужные колонки без загрузки item_description
train_cols = ['query_id', 'item_id', 'query_text', 'item_title', TARGET]
test_cols  = ['query_id', 'item_id', 'query_text', 'item_title']

train = pl.scan_parquet(f'{DRIVE}/train-dset.parquet').select(train_cols).collect()
test  = pl.scan_parquet(f'{DRIVE}/test-dset-small.parquet').select(test_cols).collect()
train = train.with_columns(pl.col('query_text', 'item_title').fill_null(''))
test  = test.with_columns(pl.col('query_text', 'item_title').fill_null(''))

print(f'train: {train.shape},  positive rate: {train[TARGET].mean():.4f}')
print(f'test:  {test.shape}')


def compute_ndcg(df: pl.DataFrame, pred_col: str = 'pred',
                 label_col: str = TARGET, k: int = 10) -> float:
    """Средний NDCG@k по запросам с хотя бы одним позитивом.

    Та же функция, что в tfidf_logreg_colab.py и word2vec_fasttext_colab.py:
    один tie-вектор rng.random(df.height) для всего df до группировки.
    """
    tie = np.random.default_rng(SEED).random(df.height)
    df  = df.with_columns(pl.Series('_tie', tie))
    scores = []
    for _, grp in df.group_by('query_id'):
        labels = grp[label_col].to_numpy()
        if labels.sum() == 0:
            continue
        preds = grp[pred_col].to_numpy()
        ties  = grp['_tie'].to_numpy()
        idx   = np.lexsort((ties, -preds))[:k]
        gains = labels[idx].astype(float)
        disc  = np.log2(np.arange(2, len(gains) + 2))
        dcg   = (gains / disc).sum()
        ideal = np.sort(labels)[::-1][:k].astype(float)
        idcg  = (ideal / np.log2(np.arange(2, len(ideal) + 2))).sum()
        if idcg > 0:
            scores.append(dcg / idcg)
    assert scores, 'нет запросов с позитивами в переданной выборке'
    return float(np.mean(scores))


# Fold assignment — то же, что в TF-IDF и W2V/FT экспериментах:
# только запросы с хотя бы одним позитивом, тот же SEED
pos_query_ids = (train
    .group_by('query_id')
    .agg(pl.col(TARGET).sum().alias('n_pos'))
    .filter(pl.col('n_pos') > 0)
    .select('query_id')
    .sort('query_id'))

unique_q = pos_query_ids['query_id'].to_numpy()
fold_arr = np.random.default_rng(SEED).integers(0, N_FOLDS, len(unique_q))

fold_df = pl.DataFrame({'query_id': unique_q, 'fold': fold_arr.astype(np.int8)})
train = train.join(fold_df, on='query_id', how='left')
# Запросы без позитивов получают fold=null → всегда в train, никогда в val

tr_pool = train.filter(pl.col('fold').is_null() | (pl.col('fold') != VALID_FOLD))
val     = train.filter(pl.col('fold') == VALID_FOLD)
assert set(tr_pool['query_id'].unique()).isdisjoint(set(val['query_id'].unique())), 'запрос попал и в train, и в val'

fit = tr_pool.sample(n=min(TRAIN_ROWS, tr_pool.height), seed=SEED)
del tr_pool, train; gc.collect()
print(f'обучение: {fit.height:,} строк (pos rate {fit[TARGET].mean():.4f}),  валидация (фолд {VALID_FOLD}): {val.height:,} строк')


tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL)


def batches(q: list[str], t: list[str], labels: np.ndarray | None = None,
            batch: int = BATCH, shuffle: bool = False, seed: int = SEED):
    order = np.random.default_rng(seed).permutation(len(q)) if shuffle else np.arange(len(q))
    for s in range(0, len(order), batch):
        b = order[s:s + batch]
        enc = tokenizer([q[i] for i in b], [t[i] for i in b],
                        truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt')
        y = torch.tensor(labels[b], dtype=torch.float32) if labels is not None else None
        yield enc, y


@torch.no_grad()
def predict(model, df: pl.DataFrame) -> np.ndarray:
    model.eval()
    out = []
    for enc, _ in batches(df['query_text'].to_list(), df['item_title'].to_list(), batch=BATCH * 4):
        with torch.autocast(device_type=DEVICE, dtype=torch.float16):
            out.append(model(**enc.to(DEVICE)).logits.squeeze(-1).float().cpu().numpy())
    return np.concatenate(out)


# ── Fine-tuning ─────────────────────────────────────────────────────────────
# BERT + линейная голова (num_labels=1) → логит вероятности контакта, loss — BCE.
model = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL, num_labels=1).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
n_steps = EPOCHS * math.ceil(fit.height / BATCH)
sched = get_linear_schedule_with_warmup(opt, int(WARMUP * n_steps), n_steps)
scaler = torch.amp.GradScaler()

q_fit, t_fit = fit['query_text'].to_list(), fit['item_title'].to_list()
y_fit = fit[TARGET].to_numpy().astype(np.float32)
del fit; gc.collect()

step, running = 0, 0.0
for epoch in range(EPOCHS):
    model.train()
    for enc, y in batches(q_fit, t_fit, y_fit, shuffle=True, seed=SEED + epoch):
        with torch.autocast(device_type=DEVICE, dtype=torch.float16):
            logits = model(**enc.to(DEVICE)).logits.squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits.float(), y.to(DEVICE))
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        running += loss.item()
        if step % 500 == 0:
            print(f'  epoch {epoch}  step {step}/{n_steps}  loss {running / 500:.4f}')
            running = 0.0

del q_fit, t_fit, y_fit; gc.collect()


# ── Валидация на фолде VALID_FOLD ──────────────────────────────────────────
val_pred = predict(model, val)
val_score = compute_ndcg(val.with_columns(pl.Series('pred', val_pred)))
print(f'\nBERT cross-encoder: NDCG@10 (фолд {VALID_FOLD}) = {val_score:.4f}')


# ── Сохранение весов ────────────────────────────────────────────────────────
os.makedirs(SAVE_DIR, exist_ok=True)
model.save_pretrained(SAVE_DIR)      # model.safetensors + config.json
tokenizer.save_pretrained(SAVE_DIR)
with open(f'{SAVE_DIR}/train_meta.json', 'w', encoding='utf-8') as f:
    json.dump({
        'base_model': BERT_MODEL, 'max_len': MAX_LEN, 'train_rows': TRAIN_ROWS, 'epochs': EPOCHS,
        'batch': BATCH, 'lr': LR, 'warmup': WARMUP, 'seed': SEED, 'n_folds': N_FOLDS,
        'train_folds': f'all except {VALID_FOLD} (+ queries without positives)',
        'valid_fold': VALID_FOLD, 'ndcg10_valid_fold': val_score,
        'input': '[CLS] query_text [SEP] item_title [SEP]', 'output': 'logit of item_contact',
    }, f, ensure_ascii=False, indent=2)
print(f'Веса сохранены: {SAVE_DIR}  ({sorted(os.listdir(SAVE_DIR))})')

# проверка: загруженная с Drive модель даёт те же оценки
reloaded = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR).to(DEVICE)
check = val.head(2048)
assert np.allclose(predict(reloaded, check), val_pred[:check.height], atol=1e-2), 'перезагруженная модель даёт другие оценки'
del reloaded; torch.cuda.empty_cache()


# ── Сабмит ──────────────────────────────────────────────────────────────────
test_pred = predict(model, test)
solution = (test
    .select(['query_id', 'item_id'])
    .with_columns(pl.Series('score', test_pred))
    .sort(['query_id', 'score'], descending=[False, True], maintain_order=True)
    .select(['query_id', 'item_id'])
)
assert solution.height == test.height, 'часть строк test потеряна в solution'
assert solution.is_duplicated().sum() == 0, 'дублирующиеся пары в solution'

out = f'{DRIVE}/solution_bert.csv'
solution.write_csv(out)
print(f'Сабмит: {out}  ({solution.height:,} строк)')
