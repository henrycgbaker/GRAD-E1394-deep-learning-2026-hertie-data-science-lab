# nbtest: offline smoke test for the course notebooks

`tools/nbtest` runs every notebook top to bottom in a fresh kernel **without network access**, so we can catch code errors before students do: syntax errors, shape mismatches, API misuse, renamed library functions, and cells that rely on state an earlier cell never created.

It is **not** a check of results. Every dataset, pretrained model, tokenizer and metric is replaced by a small synthetic stand-in, so accuracies, losses, generated text and plots are meaningless. A PASS means the code paths run. It does not mean the notebook teaches the right thing, or that it finishes in the time it claims on real data.

## Running it

From the repo root:

```bash
python tools/nbtest/run.py labs/labs-workshop-proposed/03_*.ipynb labs/lab-02*.ipynb
python tools/nbtest/run.py --all            # labs/*.ipynb and labs/labs-workshop-proposed/*.ipynb
python tools/nbtest/run.py --all -j 3       # three notebooks in parallel
python tools/nbtest/run.py --all -v         # also list the fakes each notebook used
python tools/nbtest/run.py X.ipynb --save-executed /tmp/nbout   # keep executed copies with outputs
```

What the runner does:

- copies the repo (without `.git`, `_site`, `data/` and similar) to a temporary directory and runs each notebook there, with the notebook's own folder as the working directory. Outputs and "downloads" never reach the source tree. The copy is deleted afterwards unless you pass `--keep`;
- starts a fresh `python3` kernel per notebook with `DLW_OFFLINE=1`, `MPLBACKEND=Agg`, and the shim on `PYTHONPATH`. The per-cell timeout is 600 s (`--timeout` changes it);
- rewrites `QUICK = False` to `QUICK = True` if it finds it, and prints a note. The style guide makes `True` the committed default, so the note points to a bug;
- prints `PASS`/`FAIL` and wall time for each notebook. For a failure it also prints the failing cell's index, the first lines of its source, the error, and a short traceback: the frame in the notebook cell, then the last frames;
- exits with status 1 if any notebook failed, so it can run in CI.

Notebooks outside the repo work too: the runner copies their folder alongside the repo copy.

Requirements: the packages in `requirements.txt` plus `nbclient`, `nbformat` and `ipykernel`. These come with `jupyter`.

## What is faked

The faking is done by `offline_shim/sitecustomize.py`. Python imports that file automatically at start-up when its folder is on `PYTHONPATH`. The fakes switch on only when `DLW_OFFLINE=1`; without that variable the file does nothing. The patches are applied through post-import hooks, so nothing heavy is imported until the notebook imports it.

| Notebook calls | Gets |
|---|---|
| `torchvision.datasets.MNIST / FashionMNIST / KMNIST / QMNIST / EMNIST` | 512 train / 256 test images (`DLW_OFFLINE_N_TRAIN/N_TEST`). `.data` is a uint8 tensor `(N,28,28)` and `.targets` an int64 tensor. `.classes` and `.class_to_idx` are present, and `transform`/`target_transform` are honoured |
| `CIFAR10 / CIFAR100` | `.data` is a uint8 numpy array `(N,32,32,3)` and `.targets` a list. Real class names |
| `SVHN`, `STL10`, `Flowers102`, `OxfordIIITPet`, `Food101`, `DTD`, `GTSRB`, `EuroSAT`, `Caltech101`, `StanfordCars`, … | Same API, small image sets |
| `torchvision.models.*(weights=… / pretrained=True)`, including detection models and `weights_backbone` | The real architecture with random weights. `weights.transforms()` and `weights.meta` work normally |
| `torch.hub.load_state_dict_from_url` | An empty state dict that `load_state_dict` accepts as a no-op |
| `from_pretrained("<hub id>")` on `AutoModel*`, `AutoTokenizer`, `AutoConfig`, concrete classes (`BertModel`, `T5ForConditionalGeneration`, `GPT2LMHeadModel`, …), image processors, and so `pipeline(...)` | A tiny random model of the family the name implies (bert, distilbert, roberta, deberta-v2, electra, t5, bart, marian, gpt2, llama-like, vit), cached on disk. Kwargs such as `num_labels` and `id2label` pass through. Checkpoint names containing `mnli`, `sst-2` or `ner` get matching label sets |
| Tokenizers | A real fast tokenizer trained offline on a built-in corpus, with the family's special tokens. BERT-likes get `[CLS] [SEP] [PAD] [MASK]`, T5 gets `</s> <pad> <extra_id_*>`, and GPT-2 gets `<|endoftext|>` with no pad token, as in the real one. Concrete classes such as `T5Tokenizer` come back as the generic fast tokenizer |
| `huggingface_hub.login / notebook_login / create_repo / upload_*`, `push_to_hub`, `Trainer.push_to_hub` | No-ops that print a message |
| `datasets.load_dataset(name, config, split=…)` | A `DatasetDict` with 64 rows per split and columns that match the real dataset: imdb, glue/*, sst2, ag_news, tweet_eval, emotion, multi_nli, snli, anli, billsum, cnn_dailymail, xsum, samsum, squad, conll2003, wnut_17, wikitext, opus_books, wmt16, mnist, cifar10, beans, and others. Text is weakly label-dependent, so training can move a little. `split=` slicing (`"train[:1%]"`, `"train+test"`, lists) and `streaming=True` work. `.select(range(n))` beyond 64 rows wraps around. Unknown names get `text,label`. The `csv`/`json`/`text`/`parquet` builders and local paths use the real loader |
| `evaluate.load(...)`: accuracy, f1, precision, recall, matthews_correlation, mse, mae, exact_match, rouge, bleu, sacrebleu, meteor, bertscore, perplexity, squad, seqeval, glue; also `evaluate.combine` | Lightweight local implementations that return the real dict keys |
| `urllib.request.urlretrieve / urlopen`, `requests.get`, `torch.hub.download_url_to_file`, `torchvision.datasets.utils.download_url / download_and_extract_archive` | A synthetic file of the kind the URL implies: a text corpus for `.txt`, a names list for `names.txt`, tab-separated pairs inside a zip for manythings.org `xxx-eng.zip`, CSV files (with a guessed header, otherwise `src,tgt`), JSON, or zip/tar.gz archives. Each one prints `[DLW_OFFLINE] faked download of …` |
| `sklearn.datasets.fetch_california_housing` (any `return_X_y` / `as_frame`) | 2,000 synthetic rows (`DLW_OFFLINE_N_CAL`; 20640 times the real size) with the real column names, realistic feature scales and a target capped at 5.0. In `offline_shim/dlw_offline/_sklearn.py` |
| **Anything else** | Fails loudly. URL-level calls raise `DLWOfflineNetworkError` naming the URL. Any socket connection to a non-loopback host raises the same error naming the address. The HF `*_OFFLINE` flags are set and proxy variables are dropped, so nothing can slip through quietly |

Fakes print `[DLW_OFFLINE] …` lines to stderr. `-v` lists them per notebook. If a notebook passes even though one of its refused network calls was caught by a `try`, the runner adds a note.

## Extending the fakes

Most extensions take one line in `offline_shim/dlw_offline/registry.py`:

- **New HF dataset**: add an entry to `DATASET_SCHEMAS`, either `"name"` or `"name/config"`, giving column kinds: `text`, `long_text`, `short_text`, `summary`, `title`, `id`, `int_id`, `float`, `label:<a,b,c>` or `label:<n>`, `tokens`, `tags:<names>`, `image:HxWxC`, `answers`, `translation:<src>-<tgt>`. You can also give custom `splits`.
- **New file URL**: add a `(regex, kind)` pair to `URL_RULES`, for example `(r"my_corpus\.csv$", "csv:review,rating")`. The kinds are listed above the table.
- **New model family or checkpoint name**: add a rule to `FAMILY_RULES`, or to `LABEL_RULES` for a fine-tuned label set. A genuinely new architecture also needs a tiny config in `_config()` and a tokenizer branch in `_build_tokenizer()` in `_hf.py`.
- **New torchvision dataset**: add it to the `classes` dict in `_vision._make_dataset_classes()`. `folder_style(name, n_classes)` covers most datasets that return PIL images.
- **New metric**: add a function to `METRICS` in `_evaluate.py`. It takes `(predictions, references, **kwargs)` and returns the real metric's dict keys.

Fake HF checkpoints are cached in `$DLW_OFFLINE_CACHE`. The runner points this at its temporary directory. Bump `SHIM_VERSION` in `_hf.py` whenever you change how checkpoints are built.

## Known limits

- The numbers are meaningless. Never copy an output from this harness into a notebook's "What to notice".
- Timing is not representative. Fake data is tiny, so a notebook that passes in 30 s here may still exceed its stated time on real data.
- Behaviour that depends on the data is not tested: real image sizes in folder datasets, class imbalance, text lengths, rare labels, and anything that reads specific rows.
- Behaviour that depends on pretrained weights is not tested, for example "the pretrained model already gets about 90 %", or generations that should make sense.
- Tokenizers are generic fast tokenizers. Code that relies on the exact vocabulary or token ids of a real checkpoint, or on a concrete tokenizer class (`isinstance(tok, T5Tokenizer)`), will behave differently.
- Not faked, so these fail loudly: `torch.hub.load` from GitHub, `hf_hub_download`/`snapshot_download` of arbitrary files, `PeftModel.from_pretrained` of a hub adapter, Google Drive, and any unknown API endpoint.
- Optional packages are not installed by the harness. If a notebook needs one, for example `sentencepiece` for `MarianTokenizer`, it fails here as it would for a student without that package. Fix the notebook or `requirements.txt`, not the harness.

## Real-data run (`--online`)

On a machine with network access, run the same notebooks for real — no fakes, real downloads and pretrained models, your usual Hugging Face / torch caches — and keep the executed copies to read the outputs:

```bash
uv run python tools/nbtest/run.py --all --online --save-executed _executed/
```

Then open `_executed/…/*.ipynb` and check every "What to notice" cell against what actually came out. `_executed/` is git-ignored.

Downloads from an online run are kept in each notebook folder's `data/` (git-ignored), so a second run doesn't fetch them again. The per-cell timeout is 30 minutes online, because the first download of a dataset (CIFAR-10 is 170 MB) can be slow. Ctrl-C stops cleanly and prints what finished; `--failed` (or `make test-resume`) reruns only what failed or didn't run.
