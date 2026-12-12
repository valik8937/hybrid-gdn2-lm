# Hybrid GDN LM — тренування LLM з нуля на 2×T4 (Kaggle)

Навчальна мовна модель (~121M параметрів), яку тренуємо з нуля на Kaggle
з двома Nvidia T4. Код запускається як є: клонуєш репо на Kaggle, готуєш
дані, запускаєш `torchrun`.

## Структура репозиторію (модульна)

```
hybridlm/               пакет із усією логікою — кожна частина окремим файлом
  config.py             GPTConfig (єдине джерело форми моделі)
  norms.py              RMSNorm
  rope.py               RoPE-хелпери
  linear_attention.py   ядра delta-rule: scalar GDN + GDN-2/KDA+ (chunkwise+recurrent)
  attention.py          міксери: SoftmaxAttention (GQA), GatedDeltaAttention
  feedforward.py        SwiGLU MLP
  model.py              Block + GPT (збирання)
  data.py               токенізація стрімів + семплінг батчів із .bin
  checkpoint.py         атомарні save/load чекпоінтів
  optim.py              Muon (2D-матриці) + AdamW (решта), фолбек на AdamW
  training.py           цикл тренування (DDP/FP16/LR-шедул)
train.py                тонкий CLI: python train.py ...
prepare_data.py         тонкий CLI: SmolLM-Corpus -> data/*.bin
generate.py             тонкий CLI: семплування з чекпоінта
tests/                  тести по модулях (без pytest): python tests/smoke_test.py
```

Щоб додати щось нове (наприклад, Triton-бекенд ядра чи новий міксер), достатньо
реалізувати той самий інтерфейс у своєму файлі й підключити в `attention.py` /
`linear_attention.py` — решта коду не чіпається.

## Архітектура

- LLaMA-каркас: RMSNorm, SwiGLU MLP, tied embeddings, без dropout і bias.
- **Гібрид міксерів 3:1**: три шари — лінійна увага з delta-правилом, кожен
  четвертий — звичайна softmax GQA-увага з RoPE. Така пропорція — консенсус
  продакшн-моделей 2025–2026 (Qwen3.5 тощо): лінійні шари тримають стан,
  softmax-шари добирають точне пригадування.
- Лінійний шар за замовчуванням — **KDA+** (arXiv:2611.34051): наступник
  Gated DeltaNet-2 (arXiv:2605.22791) із канальним decay, розчепленими
  erase/write гейтами, але **симетричним стиранням** (u = √b·k і для читання,
  і для модифікації) плюс decay-регульованим резидуальним записом. Причина
  саме стабілізованого варіанта: у чистого GDN-2 асиметричне стирання —
  не-нормальний оператор, який на довгих контекстах роздуває рекурентний стан
  аж до NaN (документ. у KDA+). Опції: `--linear-variant gdn2` (чистий GDN-2),
  `--linear-variant gdn` (оригінальний scalar GDN, arXiv:2412.06464).
- Ядро — **чистий PyTorch, WY-нормалізована чанкова форма**
  (`linear_attention.delta_chunkwise_wy`): кумулятивний decay поглинається
  масштабуванням ключів із референсом у середині чанка, далі — лише GEMM;
  трикутна система розвʼязується матмульною Neumann-подвійністю замість
  `solve_triangular`. Жодних кастомних CUDA-ядр і потреби в Blackwell:
  працює на T4 (sm75), де cuDNN-ядра для GDN-2 (Blackwell-only,
  arXiv:2611.36424) не існують. Форма доведено еквівалентна рекурентній
  у тестах (forward + state + grads), чанки перераховуються у backward
  (`gdn_checkpoint_chunks`), щоб тримати памʼять.
- **Mixed precision ядра**: GEMM-и йдуть у FP16 (тензорні ядра T4) під
  autocast, cumlog і рекурентний стан лишаються FP32. Стабілізація FP16-шляху:
  per-step log-decay клампиться знизу (α ≥ e^-1), чанк падає до 16, scaled-фактори
  тримаються референсом у середині чанка — похибка проти FP32-референсу <0,1% RMS
  у тестах. Хочеш строго FP32 — `--core-dtype fp32`; солвер на вибір
  `--gdn-solver triangular|neumann`.
- **Triton-бекенд (FLA)**: для варіанта `gdn2` за наявності пакета
  `flash-linear-attention` ядро йде через fused Triton-кернели FLA
  (`fla.ops.gdn2.chunk_gdn2`, включно з backward). Установка на Kaggle:
  `pip install --no-deps fla-core` (беремо тільки кернели, torch/triton лишаємо
  образові). Якщо FLA нема або кернел не завівся на залізі — автоматичний
  фолбек на batched PyTorch WY (`--core-impl pytorch` форсить його вручну;
  для `kda_plus` фолбек і є основним шляхом, бо FLA KDA+ не реалізує).
- Гейти erase/write/decay генеруються низькоранговим trunk-ом
  (d_model → 64 → heads), за аргументом Muir (arXiv:2611.08376) про меншу
  чутливість erase-гейта; decay — у логарифмічній параметризації GDN-2.
  На виході шару — gated RMSNorm (як у блоці GDN-2).
- Контекст навчання 2048 токенів; корпус ріжеться суцільним потоком з EOS
  між документами (без паддінгу).
- Дефолтний конфіг: 28 шарів, d=512, 8 голів, intermediate 1408,
  vocab 49152 (токенізатор SmolLM2-135M) ≈ **121M параметрів**.

## Оптимізатор: Muon + AdamW

Дефолт — **Muon** (`torch.optim.Muon`, є в сучасному PyTorch) для всіх 2D-матриць
форм (крім tied-ембедінга), **AdamW** — для ембедінга, bias/norm/conv і
спецпараметрів гейтів (A_log, dt_bias). З `adjust_lr_fn="match_rms_adamw"`
Muon перевикористовує той самий cosine-розклад LR, що й AdamW. Обґрунтування:
дослідження малих моделей 2025–2026 (BabyLM arXiv:2511.05560, факторне
arXiv:2611.24540) ставлять Muon серед найбільших виграшів за фіксований бюджет
токенів. Якщо в образі Kaggle Muon відсутній — автоматичний фолбек на чистий
AdamW (`--optimizer adamw` форсить це вручну).

## Дані

`prepare_data.py` стрімить з Hugging Face **SmolLM-Corpus** і бере тільки
потрібну кількість токенів (повні вивантаження — сотні ГБ, не треба):

- `cosmopedia-v2` — синтетичні освітні тексти (Mixtral), чисті й однотемні;
- `fineweb-edu-dedup` — реальні освітні веб-сторінки після дедуплікації.

Мікс 50/50 за токенами. Результат: `data/train.bin`, `data/val.bin` (uint16).

## Запуск на Kaggle (GPU T4 ×2, Internet = On)

```bash
git clone <ТВІЙ_URL_РЕПО>.git
cd <репо>

python tests/smoke_test.py            # тести ядер/моделі/оптимізатора, ~10-20 с

python prepare_data.py --tokens 700000000   # стрімінг + токенізація, CPU-час

torchrun --nproc_per_node=2 train.py \
    --tokens 600000000 \
    --batch-size 2 --grad-accum 8 \
    --time-budget-minutes 300
```

- Одна GPU (Colab): `python train.py ... --grad-accum 16`.
- Продовжити після обриву сесії Kaggle: скачай `checkpoints/last.pt` зі
  збереженої сесії й запусти з `--resume checkpoints/last.pt`.
- Мікробатч 4 на T4 дає OOM (перевірено на Kaggle): дефолт тут 2.
  Якщо й 2 не влазить — додай `--grad-checkpoint` або падай до 1.
- Перші логи показують реальні tok/s — став чесну цифру `--tokens` під свій час.
- Порівняння варіантів: той самий запуск із `--linear-variant gdn2`, `--optimizer adamw`
  тощо. Міняти конфіг на льоту в resume не можна (конфіг лежить у чекпоінті).

Генерація:

```bash
python generate.py --checkpoint checkpoints/last.pt \
    --prompt "Photosynthesis is the process by which plants"
```

## Що чекати

Модель із ~0,6B токенів — недонавчений бейз: звʼязні абзаци статей,
базові визначення наук, але факти вигадує, теми дрейфують, чат-формату нема.
Це base-модель на продовження тексту; далі — лише довше тренування
(чекпоінти resumes, можна міняти сесії Kaggle). Перші 50 кроків покажуть
tok/s на T4 — від них і рахуй бюджет токенів.

## Тести

`python tests/smoke_test.py` — без pytest, окремі файли під кожен модуль:
`test_linear_attention.py` (еквівалентність chunkwise/recurrent для GDN,
GDN-2, KDA+, включно з градієнтами та checkpoint-шляхом),
`test_model.py` (усі варіанти міксера + кількість параметрів),
`test_data.py`, `test_optim.py` (Muon-групи параметрів).

## Посилання

Gated DeltaNet (arXiv:2412.06464); DeltaNet (arXiv:2406.06484);
Kimi Linear/KDA (arXiv:2510.26692); Gated DeltaNet-2 (arXiv:2605.22791);
KDA+ — стабілізація GDN-2 (arXiv:2611.34051); Muir (arXiv:2611.08376);
MobileLLM (arXiv:2402.14905) — deep-thin + GQA для малих моделей;
Chinchilla (arXiv:2203.15556) — ~20 токенів/параметр оптимуму.
