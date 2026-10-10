"""Tables that decide what the fakes produce. Extend these first.

Everything here is plain data plus tiny generator functions, so adding a new
dataset, URL or model family is usually a one-line change. See
tools/nbtest/README.md, "Extending the fakes".
"""
from __future__ import annotations

import re

# --------------------------------------------------------------------------
# Built-in vocabulary (used for synthetic text everywhere)
# --------------------------------------------------------------------------
POS_WORDS = ("great excellent wonderful brilliant superb moving delightful charming "
             "enjoyable beautiful clever fun gripping fresh warm").split()
NEG_WORDS = ("terrible awful boring dull poor weak messy bland tedious clumsy "
             "painful forgettable shallow slow annoying").split()
NEUTRAL_WORDS = ("the a an movie film story plot acting actor director scene music "
                 "camera script ending character dialogue cast audience it this that "
                 "was is were are very quite rather really not and but so of to in on "
                 "with for about as by from at people time world city government market "
                 "report company team game player season school student teacher model "
                 "data network layer training loss weight gradient image text word "
                 "language translation summary question answer house river mountain "
                 "morning evening year day week new old big small first last good bad "
                 "said says will would can could should has have had made make makes "
                 "after before during while when where which who what why how").split()
TOPIC_WORDS = {  # for 4-class news-like data (ag_news order)
    0: "world government election minister war country president treaty".split(),
    1: "sports game team season player coach league match".split(),
    2: "business market company stock profit shares economy bank".split(),
    3: "science technology software computer internet research space chip".split(),
}
NAMES = ("emma olivia ava isabella sophia mia charlotte amelia harper evelyn liam noah "
         "william james oliver benjamin elijah lucas mason logan alexander ethan jacob "
         "michael daniel henry jackson sebastian aiden matthew samuel david joseph carter "
         "owen wyatt john jack luke jayden dylan grayson levi isaac gabriel julian mateo "
         "anthony jaxon lincoln joshua christopher andrew theodore caleb ryan asher nathan "
         "thomas leo isaiah charles josiah hudson christian hunter connor eli ezra aaron "
         "landon adrian jonathan nolan jeremiah easton elias colton cameron carson robert "
         "angel maverick nicholas dominic jaxson greyson adam ian austin santiago jordan").split()

# --------------------------------------------------------------------------
# datasets.load_dataset schemas
# --------------------------------------------------------------------------
# Each entry: name (or "name/config") -> dict(
#     columns: {column: kind}, kind one of
#         "text", "short_text", "long_text", "summary", "title", "id", "int_id",
#         "label:<n>" or "label:<name1,name2,...>", "tokens", "tags:<names,...>",
#         "image:<H>x<W>x<C>", "answers", "translation:<src>-<tgt>"
#     splits: list of split names (default train/validation/test)
#     label_col: optional, which column carries the class for text conditioning
# )
# Lookup order: exact "path/config", then path, then the last path component
# (so "stanfordnlp/imdb" finds "imdb"), then the DEFAULT schema.
_SENT2 = "label:neg,pos"
DATASET_SCHEMAS: dict[str, dict] = {
    "imdb": {"columns": {"text": "long_text", "label": _SENT2}, "splits": ["train", "test", "unsupervised"]},
    "rotten_tomatoes": {"columns": {"text": "text", "label": _SENT2}},
    "sst2": {"columns": {"idx": "int_id", "sentence": "text", "label": "label:negative,positive"}},
    "glue/sst2": {"columns": {"sentence": "text", "label": "label:negative,positive", "idx": "int_id"}},
    "glue/cola": {"columns": {"sentence": "text", "label": "label:unacceptable,acceptable", "idx": "int_id"}},
    "glue/mrpc": {"columns": {"sentence1": "text", "sentence2": "text", "label": "label:not_equivalent,equivalent", "idx": "int_id"}},
    "glue/qqp": {"columns": {"question1": "text", "question2": "text", "label": "label:not_duplicate,duplicate", "idx": "int_id"}},
    "glue/stsb": {"columns": {"sentence1": "text", "sentence2": "text", "label": "float", "idx": "int_id"}},
    "glue/mnli": {"columns": {"premise": "text", "hypothesis": "text", "label": "label:entailment,neutral,contradiction", "idx": "int_id"},
                  "splits": ["train", "validation_matched", "validation_mismatched", "test_matched", "test_mismatched"]},
    "glue/qnli": {"columns": {"question": "text", "sentence": "text", "label": "label:entailment,not_entailment", "idx": "int_id"}},
    "glue/rte": {"columns": {"sentence1": "text", "sentence2": "text", "label": "label:entailment,not_entailment", "idx": "int_id"}},
    "glue/wnli": {"columns": {"sentence1": "text", "sentence2": "text", "label": "label:not_entailment,entailment", "idx": "int_id"}},
    "glue": {"columns": {"sentence": "text", "label": "label:negative,positive", "idx": "int_id"}},
    "ag_news": {"columns": {"text": "text", "label": "label:World,Sports,Business,Sci/Tech"}, "splits": ["train", "test"]},
    "yelp_review_full": {"columns": {"label": "label:1 star,2 star,3 stars,4 stars,5 stars", "text": "long_text"}, "splits": ["train", "test"]},
    "yelp_polarity": {"columns": {"text": "long_text", "label": "label:1,2"}, "splits": ["train", "test"]},
    "amazon_polarity": {"columns": {"label": "label:negative,positive", "title": "title", "content": "text"}, "splits": ["train", "test"]},
    "emotion": {"columns": {"text": "text", "label": "label:sadness,joy,love,anger,fear,surprise"}},
    "tweet_eval": {"columns": {"text": "short_text", "label": "label:negative,neutral,positive"}},
    "tweet_eval/emotion": {"columns": {"text": "short_text", "label": "label:anger,joy,optimism,sadness"}},
    "tweet_eval/hate": {"columns": {"text": "short_text", "label": "label:non-hate,hate"}},
    "tweet_eval/offensive": {"columns": {"text": "short_text", "label": "label:non-offensive,offensive"}},
    "tweet_eval/irony": {"columns": {"text": "short_text", "label": "label:non_irony,irony"}},
    "tweet_eval/sentiment": {"columns": {"text": "short_text", "label": "label:negative,neutral,positive"}},
    "multi_nli": {"columns": {"promptID": "int_id", "pairID": "id", "premise": "text", "hypothesis": "text",
                              "genre": "title", "label": "label:entailment,neutral,contradiction"},
                  "splits": ["train", "validation_matched", "validation_mismatched"]},
    "snli": {"columns": {"premise": "text", "hypothesis": "text", "label": "label:entailment,neutral,contradiction"}},
    "anli": {"columns": {"uid": "id", "premise": "text", "hypothesis": "text", "label": "label:entailment,neutral,contradiction", "reason": "short_text"},
             "splits": ["train_r1", "dev_r1", "test_r1", "train_r2", "dev_r2", "test_r2", "train_r3", "dev_r3", "test_r3"]},
    "billsum": {"columns": {"text": "long_text", "summary": "summary", "title": "title"}, "splits": ["train", "test", "ca_test"]},
    "cnn_dailymail": {"columns": {"article": "long_text", "highlights": "summary", "id": "id"}},
    "xsum": {"columns": {"document": "long_text", "summary": "summary", "id": "id"}},
    "samsum": {"columns": {"id": "id", "dialogue": "long_text", "summary": "summary"}},
    "squad": {"columns": {"id": "id", "title": "title", "context": "long_text", "question": "text", "answers": "answers"}, "splits": ["train", "validation"]},
    "conll2003": {"columns": {"id": "id", "tokens": "tokens",
                              "pos_tags": "tags:NN,VB,JJ,DT,IN,PRP,RB,CC,CD,.",
                              "chunk_tags": "tags:O,B-NP,I-NP,B-VP,I-VP",
                              "ner_tags": "tags:O,B-PER,I-PER,B-ORG,I-ORG,B-LOC,I-LOC,B-MISC,I-MISC"}},
    "wnut_17": {"columns": {"id": "id", "tokens": "tokens",
                            "ner_tags": "tags:O,B-corporation,I-corporation,B-creative-work,I-creative-work,B-group,I-group,B-location,I-location,B-person,I-person,B-product,I-product"}},
    "wikitext": {"columns": {"text": "long_text"}},
    "tiny_shakespeare": {"columns": {"text": "long_text"}},
    "opus_books": {"columns": {"id": "id", "translation": "translation:en-fr"}, "splits": ["train"]},
    "wmt16": {"columns": {"translation": "translation:de-en"}},
    "wmt14": {"columns": {"translation": "translation:de-en"}},
    "mnist": {"columns": {"image": "image:28x28x1", "label": "label:0,1,2,3,4,5,6,7,8,9"}, "splits": ["train", "test"]},
    "fashion_mnist": {"columns": {"image": "image:28x28x1", "label": "label:T - shirt / top,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"}, "splits": ["train", "test"]},
    "cifar10": {"columns": {"img": "image:32x32x3", "label": "label:airplane,automobile,bird,cat,deer,dog,frog,horse,ship,truck"}, "splits": ["train", "test"]},
    "cifar100": {"columns": {"img": "image:32x32x3", "fine_label": "label:100", "coarse_label": "label:20"}, "splits": ["train", "test"]},
    "beans": {"columns": {"image_file_path": "id", "image": "image:64x64x3", "labels": "label:angular_leaf_spot,bean_rust,healthy"}},
    "food101": {"columns": {"image": "image:64x64x3", "label": "label:101"}, "splits": ["train", "validation"]},
}
DEFAULT_SCHEMA = {"columns": {"text": "text", "label": "label:neg,pos"}}
DEFAULT_SPLITS = ["train", "validation", "test"]
ROWS_PER_SPLIT = 64

# Builders that read local files: passed straight through to the real
# datasets.load_dataset (they need no network).
LOCAL_BUILDERS = {"csv", "json", "text", "parquet", "arrow", "pandas", "imagefolder",
                  "audiofolder", "webdataset", "sql", "generator"}

# --------------------------------------------------------------------------
# Plain-file URLs (urllib / requests / torch.hub / torchvision download_url)
# --------------------------------------------------------------------------
# (regex on the full URL, kind). First match wins. Kinds understood by
# _net.synthesise(): "corpus" (prose), "names" (one name per line),
# "tsv_pairs" (manythings.org style "src\ttgt\tattribution"),
# "csv:<col1>,<col2>,..." (CSV with that header), "csv_pairs" (src,tgt),
# "json", "zip:<inner kind>:<inner filename>", "tar.gz:<inner kind>:<inner filename>",
# "bytes" (random bytes). Extend this list when a notebook downloads
# something new.
URL_RULES: list[tuple[str, str]] = [
    (r"PennFudanPed\.zip$", "pennfudan"),   # lab-05: zip with PennFudanPed/PNGImages + PedMasks
    # lab-08 / notebook 06: PyTorch tutorial translation pairs, data/eng-fra.txt ("English\tFrench")
    (r"download\.pytorch\.org/tutorial/data\.zip$", "zip:tsv_pairs_prefixed:data/eng-fra.txt"),
    (r"names\.txt$", "names"),
    (r"(tinyshakespeare|shakespeare|input\.txt$)", "corpus"),
    (r"manythings\.org/.+/([a-z]{3})-eng\.zip$", "zip:tsv_pairs:{1}.txt"),
    (r"(fra|spa|deu|ita|por)-eng\.zip$", "zip:tsv_pairs:{1}.txt"),
    (r"\.tsv$", "tsv_pairs"),
    # lab-10 / notebook 08: Laurer et al. (2023) cleaned Manifesto Project CSVs (raw.githubusercontent.com)
    (r"less-annotating-with-bert-nli/.+/df_manifesto_military_(train|test)\.csv$",
     "csv:idx,label=0|1|2,label_text=Military: Positive|Military: Negative|Other,text_original,"
     "label_domain_text=Economy|External Relations|Fabric of Society|Freedom and Democracy|Political System|Social Groups|Welfare and Quality of Life,"
     "text_preceding,text_following,manifesto_id,country_name=United Kingdom|Ireland|New Zealand|Australia|United States,date"),
    (r"less-annotating-with-bert-nli/.+/df_manifesto_(train|test)\.csv$",
     "csv:idx,label=0|1|2|3|4|5|6|7,text_original,"
     "label_domain_text=Economy|External Relations|Fabric of Society|Freedom and Democracy|Political System|Social Groups|Welfare and Quality of Life|No other category applies,"
     "label_text=Welfare State Expansion|Environmental Protection|Market Regulation|Law and Order: Positive,"
     "text_preceding,text_following,manifesto_id,country_name=United Kingdom|Ireland|New Zealand|Australia|United States,date"),
    (r"imdb.*\.csv$", "csv:review,sentiment"),
    (r"titanic.*\.csv$", "csv:PassengerId,Survived,Pclass,Sex,Age,Fare"),
    (r"\.csv$", "csv_pairs"),
    (r"\.json$", "json"),
    (r"\.(txt|text|md)$", "corpus"),
    (r"\.zip$", "zip:csv_pairs:data.csv"),
    (r"\.(tar\.gz|tgz)$", "tar.gz:corpus:data.txt"),
]


# Plain-file URLs on hosts that are otherwise reserved for library-level fakes
# (huggingface.co, download.pytorch.org) but which notebooks fetch as ordinary files.
PLAIN_FILE_ALLOW: list[str] = [
    r"download\.pytorch\.org/tutorial/data\.zip$",   # lab-08 / notebook 06
]


def classify_url(url: str) -> tuple[str, re.Match | None] | None:
    path = url.split("?", 1)[0].split("#", 1)[0]
    for pattern, kind in URL_RULES:
        m = re.search(pattern, path, flags=re.I)
        if m:
            return kind, m
    return None


# --------------------------------------------------------------------------
# Hugging Face model families
# --------------------------------------------------------------------------
# (regex on the lower-cased checkpoint name, family). First match wins.
FAMILY_RULES: list[tuple[str, str]] = [
    (r"distilbert", "distilbert"),
    (r"deberta", "deberta-v2"),
    (r"roberta|xlm-r|camembert", "roberta"),
    (r"electra", "electra"),
    (r"opus-mt|marian", "marian"),
    (r"bart|pegasus", "bart"),
    (r"t5|t0|flan|ul2", "t5"),
    (r"distilgpt2|gpt2|gpt-2|dialogpt", "gpt2"),
    (r"llama|mistral|qwen|phi|gemma|smollm|opt-|pythia|gpt-neo|tinystories|falcon|olmo", "llama"),
    (r"\bvit\b|vit-|deit|beit|dinov2", "vit"),
    (r"bert|minilm|mpnet|bge|e5-|gte-", "bert"),
]
# transformers model_type -> family (used when a concrete class such as
# T5ForConditionalGeneration.from_pretrained(...) is called)
MODEL_TYPE_TO_FAMILY = {
    "bert": "bert", "distilbert": "distilbert", "roberta": "roberta", "deberta-v2": "deberta-v2",
    "deberta": "deberta-v2", "electra": "electra", "t5": "t5", "mt5": "t5", "bart": "bart",
    "marian": "marian", "gpt2": "gpt2", "llama": "llama", "mistral": "llama", "qwen2": "llama",
    "vit": "vit",
}
# Label sets attached to checkpoints whose names imply a fine-tuned head.
LABEL_RULES: list[tuple[str, list[str]]] = [
    (r"mnli|nli|xnli", ["contradiction", "neutral", "entailment"]),
    (r"sst-?2|sentiment|imdb|emotion-english|polarity", ["NEGATIVE", "POSITIVE"]),
    (r"ner|conll", ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]),
]


def family_for(name: str) -> str | None:
    low = name.lower()
    for pattern, fam in FAMILY_RULES:
        if re.search(pattern, low):
            return fam
    return None


def labels_for(name: str) -> list[str] | None:
    low = name.lower()
    for pattern, labels in LABEL_RULES:
        if re.search(pattern, low):
            return labels
    return None
