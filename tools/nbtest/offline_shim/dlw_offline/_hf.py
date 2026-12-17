"""Fake Hugging Face checkpoints.

Every `from_pretrained("<hub id>")` (Auto* classes, concrete classes such as
BertModel / T5ForConditionalGeneration / GPT2LMHeadModel, tokenizers,
configs, generation configs, image processors, and therefore `pipeline()`)
is redirected to a *local* directory holding a tiny random model of the
right family plus a real fast tokenizer trained offline on a built-in
corpus. The real loading code then runs unchanged on that directory, so
kwargs such as num_labels / id2label / torch_dtype behave as usual.

Directories are cached in $DLW_OFFLINE_CACHE (default: a temp dir).
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading

from . import log
from . import _synth as S
from . import registry as R

SHIM_VERSION = "2"   # 2: fake llama-family tokenizers carry a ChatML chat template
_CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)
CACHE_DIR = os.environ.get("DLW_OFFLINE_CACHE") or os.path.join(
    tempfile.gettempdir(), f"dlw_offline_hf_cache_v{SHIM_VERSION}")
DEFAULT_FAMILY = "bert"
VOCAB_SIZE = 1000
_LOCK = threading.RLock()
_LOGGED: set[str] = set()


# --------------------------------------------------------------------------
# Tokenizers
# --------------------------------------------------------------------------
def _build_tokenizer(family: str):
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    corpus = S.tokenizer_corpus()
    if family in ("bert", "distilbert", "electra", "deberta-v2"):
        specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
        tok.normalizer = normalizers.BertNormalizer(lowercase=True)
        tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        tok.train_from_iterator(corpus, trainers.WordPieceTrainer(vocab_size=VOCAB_SIZE, special_tokens=specials))
        cls_id, sep_id = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
        tok.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
            special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)])
        tok.decoder = decoders.WordPiece()
        input_names = (["input_ids", "attention_mask"] if family == "distilbert"
                       else ["input_ids", "token_type_ids", "attention_mask"])
        return PreTrainedTokenizerFast(
            tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
            sep_token="[SEP]", mask_token="[MASK]", model_max_length=512,
            model_input_names=input_names, padding_side="right")

    if family in ("roberta", "bart", "gpt2", "llama"):
        if family in ("roberta", "bart"):
            specials = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
        elif family == "gpt2":
            specials = ["<|endoftext|>"]
        else:
            specials = ["<unk>", "<s>", "</s>"]
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator(corpus, trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE, special_tokens=specials,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        if family in ("roberta", "bart"):
            tok.post_processor = processors.RobertaProcessing(
                ("</s>", tok.token_to_id("</s>")), ("<s>", tok.token_to_id("<s>")),
                trim_offsets=True, add_prefix_space=False)
            return PreTrainedTokenizerFast(
                tokenizer_object=tok, bos_token="<s>", eos_token="</s>", sep_token="</s>",
                cls_token="<s>", unk_token="<unk>", pad_token="<pad>", mask_token="<mask>",
                model_max_length=512, model_input_names=["input_ids", "attention_mask"])
        if family == "gpt2":
            return PreTrainedTokenizerFast(
                tokenizer_object=tok, bos_token="<|endoftext|>", eos_token="<|endoftext|>",
                unk_token="<|endoftext|>", model_max_length=1024,
                model_input_names=["input_ids", "attention_mask"])
        tok.post_processor = processors.TemplateProcessing(
            single="<s> $A", pair="<s> $A <s> $B:1", special_tokens=[("<s>", tok.token_to_id("<s>"))])
        fast = PreTrainedTokenizerFast(
            tokenizer_object=tok, bos_token="<s>", eos_token="</s>", unk_token="<unk>",
            model_max_length=2048, model_input_names=["input_ids", "attention_mask"])
        # Instruct/chat checkpoints (SmolLM2-*-Instruct, Qwen*-Instruct, ...) ship a chat
        # template; give the fake one a ChatML-style template so apply_chat_template works.
        # (Added for labs/labs-workshop-proposed/08_llms-in-practice.ipynb; additive, harmless for base models.)
        fast.chat_template = _CHATML_TEMPLATE
        return fast

    if family in ("t5", "marian"):
        if family == "t5":
            extra = [f"<extra_id_{i}>" for i in range(100)]
            specials = ["<pad>", "</s>", "<unk>"]
        else:
            extra = []
            specials = ["</s>", "<unk>", "<pad>"]
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        tok.normalizer = normalizers.NFKC()
        tok.pre_tokenizer = pre_tokenizers.Metaspace()
        tok.decoder = decoders.Metaspace()
        tok.train_from_iterator(corpus, trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE, special_tokens=specials + extra))
        tok.post_processor = processors.TemplateProcessing(
            single="$A </s>", pair="$A </s> $B:1 </s>:1", special_tokens=[("</s>", tok.token_to_id("</s>"))])
        kwargs = dict(tokenizer_object=tok, eos_token="</s>", unk_token="<unk>", pad_token="<pad>",
                      model_max_length=512, model_input_names=["input_ids", "attention_mask"])
        if extra:
            kwargs["additional_special_tokens"] = extra
        return PreTrainedTokenizerFast(**kwargs)

    return None  # vision families


# --------------------------------------------------------------------------
# Configs and models
# --------------------------------------------------------------------------
def _config(family: str, tok, labels):
    import transformers as T

    V = len(tok) if tok is not None else None
    small = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64)
    if family == "bert":
        cfg = T.BertConfig(vocab_size=V, max_position_embeddings=512, pad_token_id=tok.pad_token_id, **small)
    elif family == "distilbert":
        cfg = T.DistilBertConfig(vocab_size=V, dim=32, n_layers=2, n_heads=2, hidden_dim=64,
                                 max_position_embeddings=512, pad_token_id=tok.pad_token_id)
    elif family == "electra":
        cfg = T.ElectraConfig(vocab_size=V, embedding_size=32, max_position_embeddings=512,
                              pad_token_id=tok.pad_token_id, **small)
    elif family == "deberta-v2":
        cfg = T.DebertaV2Config(vocab_size=V, max_position_embeddings=512, relative_attention=True,
                                position_buckets=64, pos_att_type=["p2c", "c2p"],
                                pad_token_id=tok.pad_token_id, **small)
    elif family == "roberta":
        cfg = T.RobertaConfig(vocab_size=V, max_position_embeddings=514, type_vocab_size=1,
                              pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id,
                              eos_token_id=tok.eos_token_id, **small)
    elif family == "bart":
        cfg = T.BartConfig(vocab_size=V, d_model=32, encoder_layers=2, decoder_layers=2,
                           encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64,
                           decoder_ffn_dim=64, max_position_embeddings=512, pad_token_id=tok.pad_token_id,
                           bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                           decoder_start_token_id=tok.eos_token_id, forced_bos_token_id=tok.bos_token_id,
                           forced_eos_token_id=tok.eos_token_id)
    elif family == "marian":
        cfg = T.MarianConfig(vocab_size=V, decoder_vocab_size=V, d_model=32, encoder_layers=2,
                             decoder_layers=2, encoder_attention_heads=2, decoder_attention_heads=2,
                             encoder_ffn_dim=64, decoder_ffn_dim=64, max_position_embeddings=512,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                             decoder_start_token_id=tok.pad_token_id, forced_eos_token_id=tok.eos_token_id)
    elif family == "t5":
        cfg = T.T5Config(vocab_size=V, d_model=32, d_kv=16, d_ff=64, num_layers=2, num_decoder_layers=2,
                         num_heads=2, relative_attention_num_buckets=8, pad_token_id=tok.pad_token_id,
                         eos_token_id=tok.eos_token_id, decoder_start_token_id=tok.pad_token_id)
    elif family == "gpt2":
        cfg = T.GPT2Config(vocab_size=V, n_positions=1024, n_embd=32, n_layer=2, n_head=2,
                           bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    elif family == "llama":
        cfg = T.LlamaConfig(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=2048,
                            bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    elif family == "vit":
        cfg = T.ViTConfig(image_size=224, patch_size=16, num_channels=3, **small)
    else:
        raise ValueError(f"no tiny config for family {family!r}")
    if labels:
        cfg.id2label = dict(enumerate(labels))
        cfg.label2id = {l: i for i, l in enumerate(labels)}
    return cfg


def _model_for_save(family: str, cfg):
    import transformers as T

    if family in ("t5", "bart", "marian"):
        return T.AutoModelForSeq2SeqLM.from_config(cfg)
    if family in ("gpt2", "llama"):
        return T.AutoModelForCausalLM.from_config(cfg)
    if family == "vit":
        return T.AutoModel.from_config(cfg)
    return T.AutoModelForMaskedLM.from_config(cfg)


def _build_checkpoint(family: str, labels, target: str) -> None:
    import torch

    tmp = tempfile.mkdtemp(prefix=".building-", dir=os.path.dirname(target))
    try:
        torch.manual_seed(0)
        tok = _build_tokenizer(family)
        cfg = _config(family, tok, labels)
        model = _model_for_save(family, cfg)
        model.save_pretrained(tmp)
        if tok is not None:
            tok.save_pretrained(tmp)
        if family == "vit":
            from transformers import ViTImageProcessor

            ViTImageProcessor(size={"height": 224, "width": 224}).save_pretrained(tmp)
        with open(os.path.join(tmp, "DLW_OFFLINE_FAKE"), "w") as fh:
            fh.write(f"tiny random {family} checkpoint generated by tools/nbtest offline shim\n")
        try:
            os.replace(tmp, target)
        except OSError:  # another process won the race
            shutil.rmtree(tmp, ignore_errors=True)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def fake_checkpoint(name: str, family: str | None = None) -> str:
    fam = family or R.family_for(name)
    if fam is None:
        fam = DEFAULT_FAMILY
        log(f"WARNING: cannot infer model family of {name!r}; using a tiny {fam}. "
            f"Add a rule to FAMILY_RULES in registry.py.")
    labels = R.labels_for(name)
    key = fam + ("__" + "_".join(re.sub(r"\W", "", l) for l in labels) if labels else "")
    target = os.path.join(CACHE_DIR, key)
    with _LOCK:
        if not os.path.isfile(os.path.join(target, "DLW_OFFLINE_FAKE")):
            os.makedirs(CACHE_DIR, exist_ok=True)
            _build_checkpoint(fam, labels, target)
    if name not in _LOGGED:
        _LOGGED.add(name)
        log(f"faked HF checkpoint {name!r} -> tiny random {fam}"
            + (f" with labels {labels}" if labels else "") + f" ({target})")
    return target


# --------------------------------------------------------------------------
# from_pretrained redirection
# --------------------------------------------------------------------------
_HUB_ID = re.compile(r"^[A-Za-z0-9][\w.\-]*(/[\w.\-]+)?$")


def _is_remote(name) -> bool:
    if isinstance(name, os.PathLike):
        name = os.fspath(name)
    if not isinstance(name, str) or not name or os.path.exists(name):
        return False
    if not _HUB_ID.match(name):
        return False
    first = name.split("/", 1)[0]
    if "/" in name and os.path.isdir(first):
        return False  # "outputs/checkpoint-10": a local path that does not exist -> real error
    return True


def _family_from_class(klass) -> str | None:
    mt = getattr(klass, "model_type", None) or getattr(getattr(klass, "config_class", None), "model_type", None)
    if isinstance(mt, str) and mt in R.MODEL_TYPE_TO_FAMILY:
        return R.MODEL_TYPE_TO_FAMILY[mt]
    n = klass.__name__
    if n.startswith(("Auto", "PreTrained", "Pretrained", "TokenizersBackend", "_Base")):
        return None
    return R.family_for(n)


def _redirect(klass, args, kwargs, use_class_family=True):
    if args:
        name, rest = args[0], args[1:]
    else:
        name, rest = kwargs.pop("pretrained_model_name_or_path", None), ()
    if _is_remote(name):
        fam = (_family_from_class(klass) if use_class_family else None)
        name = fake_checkpoint(str(name), fam)
        for k in ("subfolder", "revision", "cache_dir", "force_download", "local_files_only"):
            kwargs.pop(k, None)
    return (name, *rest), kwargs


def _wrap(cls, attr="from_pretrained", use_class_family=True):
    raw = cls.__dict__.get(attr)
    if raw is None or getattr(raw, "_dlw", False):
        return
    if isinstance(raw, classmethod):
        func = raw.__func__

        def wrapper(klass, *args, **kwargs):
            args, kwargs = _redirect(klass, args, kwargs, use_class_family)
            return func(klass, *args, **kwargs)

        new = classmethod(wrapper)
    elif isinstance(raw, staticmethod):
        func = raw.__func__

        def wrapper(*args, **kwargs):
            args, kwargs = _redirect(cls, args, kwargs, False)
            return func(*args, **kwargs)

        new = staticmethod(wrapper)
    else:
        return
    wrapper.__doc__ = func.__doc__
    wrapper.__name__ = func.__name__
    new._dlw = True
    setattr(cls, attr, new)


def patch_config(mod):
    _wrap(mod.PreTrainedConfig)


def patch_generation_config(mod):
    _wrap(mod.GenerationConfig, use_class_family=False)


def patch_modeling(mod):
    _wrap(mod.PreTrainedModel)


def patch_tokenization(mod):
    base = mod.PreTrainedTokenizerBase
    raw = base.__dict__["from_pretrained"]
    if getattr(raw, "_dlw", False):
        return
    func = raw.__func__

    def wrapper(klass, *args, **kwargs):
        name = args[0] if args else kwargs.get("pretrained_model_name_or_path")
        if _is_remote(name):
            args, kwargs = _redirect(klass, args, kwargs, True)
            # Concrete classes (BertTokenizer, T5Tokenizer, ...) rebuild their own
            # tokenizer model from vocab files we do not have; load the generic
            # fast tokenizer from tokenizer.json instead (same API surface).
            from transformers import PreTrainedTokenizerFast

            return func(PreTrainedTokenizerFast, *args, **kwargs)
        return func(klass, *args, **kwargs)

    wrapper.__doc__ = func.__doc__
    new = classmethod(wrapper)
    new._dlw = True
    base.from_pretrained = new


def patch_image_processing(mod):
    _wrap(mod.ImageProcessingMixin)


def patch_feature_extraction(mod):
    _wrap(mod.FeatureExtractionMixin)


def patch_processing(mod):
    _wrap(mod.ProcessorMixin)


def patch_auto_factory(mod):
    _wrap(mod._BaseAutoModelClass, use_class_family=False)


def patch_auto_config(mod):
    _wrap(mod.AutoConfig, use_class_family=False)


def patch_auto_tokenizer(mod):
    _wrap(mod.AutoTokenizer, use_class_family=False)


def patch_auto_image_processor(mod):
    _wrap(mod.AutoImageProcessor, use_class_family=False)


def patch_auto_processor(mod):
    _wrap(mod.AutoProcessor, use_class_family=False)


def patch_auto_feature_extractor(mod):
    _wrap(mod.AutoFeatureExtractor, use_class_family=False)


# --------------------------------------------------------------------------
# Hub uploads / login: no-ops
# --------------------------------------------------------------------------
def _noop(what, ret=None):
    def f(*args, **kwargs):
        log(f"skipped {what} (offline smoke test)")
        return ret() if callable(ret) else ret

    return f


def patch_trainer(mod):
    T = mod.Trainer
    T.init_hf_repo = _noop("Trainer.init_hf_repo")
    T.push_to_hub = _noop("Trainer.push_to_hub")
    if hasattr(T, "_push_from_checkpoint"):
        T._push_from_checkpoint = _noop("Trainer._push_from_checkpoint")


def patch_push_to_hub_mixin(mod):
    if hasattr(mod, "PushToHubMixin"):
        mod.PushToHubMixin.push_to_hub = _noop("push_to_hub")


def patch_huggingface_hub(mod):
    who = lambda: {"name": "dlw-offline", "type": "user"}  # noqa: E731
    fakes = {
        "login": _noop("huggingface_hub.login"),
        "logout": _noop("huggingface_hub.logout"),
        "notebook_login": _noop("huggingface_hub.notebook_login"),
        "interpreter_login": _noop("huggingface_hub.interpreter_login"),
        "whoami": _noop("huggingface_hub.whoami", who),
        "create_repo": _noop("huggingface_hub.create_repo", "https://huggingface.co/dlw-offline/fake"),
        "upload_file": _noop("huggingface_hub.upload_file"),
        "upload_folder": _noop("huggingface_hub.upload_folder"),
    }
    for k, v in fakes.items():
        setattr(mod, k, v)
    try:
        api = mod.HfApi
        for k in ("create_repo", "upload_file", "upload_folder", "whoami"):
            f = fakes[k]
            setattr(api, k, lambda self, *a, _f=f, **kw: _f(*a, **kw))
    except AttributeError:
        pass
