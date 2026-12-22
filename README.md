# Fine-tuning BERT (cross-encoder) для ранжирования объявлений

Часть проекта [Classic-ML-Ranking-Project](https://github.com/KafyanT/Classic-ML-Ranking-Project): там основной ноутбук (LightGBM lambdarank). Числа TF-IDF + LogReg и Word2Vec/FastText + LogReg в таблице ниже — из отдельных экспериментов того же проекта на тех же фолдах.

**Запуск.** Положить `train-dset.parquet` и `test-dset-small.parquet` в корень Google Drive, туда же положить `bert_finetune_colab.py`. В Colab: Runtime → Change runtime type → **T4 GPU**, затем в ячейке:

```python
from google.colab import drive; drive.mount('/content/drive')
%run /content/drive/MyDrive/bert_finetune_colab.py
```

Пакеты не устанавливаются — используются предустановленные в Colab. Данные и веса в репозитории не хранятся.

Код: [`bert_finetune_colab.py`](bert_finetune_colab.py).

## Задача

Ранжирование объявлений внутри поискового запроса (`query_id`) по вероятности контакта с продавцом (`item_contact`). Метрика — NDCG@10, усреднённая по запросам с хотя бы одним положительным примером.

## Метод

**Модель:** `cointegrated/rubert-tiny2` — компактный русскоязычный BERT (29M параметров) + линейная голова с одним выходом. Модель читает пару целиком — `[CLS] query_text [SEP] item_title [SEP]` — и выдаёт логит вероятности контакта. В отличие от TF-IDF и Word2Vec/FastText, где запрос и заголовок превращаются в признаки по отдельности, attention напрямую связывает слова запроса со словами заголовка, а сама модель дообучается на `item_contact`, а не на «похожести текстов».

**Обучение:** loss — бинарная кросс-энтропия, все веса BERT дообучаются.

| Параметр | Значение |
|----------|---------|
| `max_length` | 48 токенов (запрос ~3 слова + заголовок ~5 слов с запасом) |
| строк на обучение | 2 000 000 (случайная подвыборка обучающих фолдов) |
| `epochs` | 1 |
| `batch_size` | 256 |
| оптимизатор | AdamW, `lr=5e-5`, `weight_decay=0.01` |
| расписание | linear, warmup 6% шагов |
| прочее | fp16 (autocast + GradScaler), clip grad norm 1.0 |
| `seed` | 42 (выборка, перемешивание, инициализация головы, dropout) |

**Ранжирование:** объявления внутри запроса сортируются по убыванию логита.

## Валидация

Фолды назначены так же, как в TF-IDF и Word2Vec/FastText экспериментах: запросы с хотя бы одним позитивом случайно распределяются по 5 фолдам (`np.random.default_rng(42).integers(0, 5, n_pos_queries)` по отсортированным `query_id`), все строки запроса в одном фолде. Запросы без позитивов всегда идут в обучение.

Модель обучается на фолдах 1–4 (+ запросы без позитивов) и оценивается на **фолде 0** той же функцией `compute_ndcg`, что и текстовые baseline'ы. Полный 5-фолдовый CV не проводился: 5 дообучений BERT — несколько часов на T4. Поэтому сравнение ниже — по фолду 0.

## Результаты

> Число получено запуском этого кода в Google Colab (Tesla T4). Версии: polars 1.35.2, torch 2.14.1+cu130, transformers 5.24.1, numpy 2.4.6, scikit-learn 1.6.1 (предустановленные в Colab).

| Модель | NDCG@10, фолд 0 |
|--------|-----------------|
| Word2Vec + LogReg | 0.4451 |
| FastText + LogReg | 0.4446 |
| TF-IDF + LogReg | 0.4495 |
| **BERT cross-encoder (fine-tuned)** | **0.4629** |

Для сравнения: в основном ноутбуке сортировка по `click_conv` даёт 0.4535 на фолде 0, LightGBM на всех признаках — 0.5244 ± 0.0007 на 5 фолдах. Но там фолды назначаются по всем запросам, а не только по запросам с позитивами, поэтому эти числа сравнимы с таблицей выше лишь приблизительно.

## Сохранённая модель

В Google Drive, папка `bert_ad_ranking/`:

- `model.safetensors`, `config.json` — веса и конфигурация дообученной модели;
- `tokenizer.json`, `tokenizer_config.json` — токенизатор;
- `train_meta.json` — параметры обучения, фолды, полученный NDCG@10.

После сохранения скрипт загружает модель с Drive и проверяет, что она даёт те же оценки. Загрузка для дальнейшего использования:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(f'{DRIVE}/bert_ad_ranking')
model = AutoModelForSequenceClassification.from_pretrained(f'{DRIVE}/bert_ad_ranking').eval()
enc = tokenizer(['детские ботинки'], ['Ботинки зимние для мальчика'], return_tensors='pt')
score = model(**enc).logits.squeeze(-1)  # логит вероятности контакта
```

Сабмит на test: [`solution_bert.csv`](solution_bert.csv) (`query_id`, `item_id`, внутри запроса — по убыванию оценки модели).

## Выводы

- Дообученный BERT — лучший из чисто текстовых методов: 0.4629 против 0.4495 у TF-IDF + LogReg на том же фолде (+0.013). Cross-encoder улавливает связи «запрос — заголовок», которых нет у bag-of-words и mean-pooled эмбеддингов: синонимы, порядок слов, какие слова запроса совпали с какими словами заголовка.
- Это первый текстовый метод, который обгоняет baseline без обучения — сортировку по `click_conv` (0.4535, с оговоркой про другую схему фолдов).
- До LightGBM на всех признаках (0.52) далеко: один текст не заменяет историю контактов (target encoding) и табличные признаки. В основном ноутбуке оценка cross-encoder'а, добавленная в LightGBM, прироста не дала — её сигнал уже покрыт TF-IDF, BM25 и target encoding.

**Возможные улучшения:**
- Обучать на всей обучающей части (~80% из 7.8M строк train), а не на подвыборке, или несколько эпох (сейчас 2M строк, 1 эпоха).
- Взять крупнее модель (`DeepPavlov/rubert-base-cased`, multilingual-e5) — точнее, но в разы медленнее.
- Использовать pairwise/listwise loss внутри запроса вместо pointwise BCE — это ближе к NDCG.
- Добавить в текст категорию и регион объявления.
