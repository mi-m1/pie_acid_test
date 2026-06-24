import pandas as pd
from tqdm import tqdm
import os
import re
from pathlib import Path

# All paths are derived from the repo root so the script works after a fresh
# clone, regardless of where the repo lives or the current working directory.
# Repo root is two levels up from preprocessing/src/.
REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"


def raw(*parts):
    """Build an absolute path under data/raw/ from path components."""
    return str(RAW_DIR.joinpath(*parts))


DATASETS = {
    "nc": {
        "eng-extra": raw("compounds_ramisch/comp-datasets-release-v2/annotations/filtered/en-extra.filtered.csv"),
        "eng": raw("compounds_ramisch/comp-datasets-release-v2/annotations/filtered/en.filtered.csv"),
        "fr": raw("compounds_ramisch/comp-datasets-release-v2/annotations/filtered/fr.filtered.csv"),
        "pt": raw("compounds_ramisch/comp-datasets-release-v2/annotations/filtered/pt.filtered.csv"),
    },

    "ncs-eng": {
        "head_mod": raw("eacl2021/noun_compound_senses-main/dataset/en/neutral/P2_sents.csv"),
        "mwe_synonym": raw("eacl2021/noun_compound_senses-main/dataset/en/neutral/P1_sents.csv"),
        "compositionality_score": raw("eacl2021/noun_compound_senses-main/input/sentids_en.csv"),
    },

    "ncs-pt": {
        "head_mod": raw("eacl2021/noun_compound_senses-main/dataset/pt/neutral/P2_sents.csv"),
        "mwe_synonym": raw("eacl2021/noun_compound_senses-main/dataset/pt/neutral/P1_sents.csv"),
        "compositionality_score": raw("eacl2021/noun_compound_senses-main/input/sentids_pt.csv"),
    },

    "semeval":{
        "train_0shot": raw("semeval2022_task2/SubTaskA/Data/train_zero_shot.csv"),
        "train_1shot": raw("semeval2022_task2/SubTaskA/Data/train_one_shot.csv"),
        "dev": raw("semeval2022_task2/SubTaskA/Data/dev.csv"),
        "dev-labels": raw("semeval2022_task2/SubTaskA/Data/dev_gold.csv"),
        "test": raw("semeval2022_task2/SubTaskA/TestData/test.csv"),
        # The SemEval-2022 Task 2 Subtask A *test gold* labels are not part of
        # the cloned SemEval repo and are not fetched by 1_grab_datasets.py.
        # Obtain semeval-test_gold_a.csv separately and place it in data/raw/.
        "test-labels": raw("semeval-test_gold_a.csv"),
    },

    "semeval_b": {
        "train": raw("semeval2022_task2/SubTaskB/TrainData/train_data.csv"),
        "dev": raw("semeval2022_task2/SubTaskB/EvaluationData/dev.csv"),
        "dev-gold": raw("semeval2022_task2/SubTaskB/EvaluationData/dev.gold.csv"),
    },

    "dice": {
        "dice": raw("dice/dice_v4_with_IDs.csv"),
        # paraphrase file produced in data/processed/, not data/raw/
        "paraphrases": str(PROC_DIR / "paraphrases.csv"),
    },

    "ncimp": {
        "scores": raw("finding_idiomaticity/dataset/human_compositionality scores.xlsx"),
        "eng_sent1": raw("finding_idiomaticity/dataset/EN/naturalistics_examplesent1.csv"),
        "eng_sent2": raw("finding_idiomaticity/dataset/EN/naturalistics_examplesent2.csv"),
        "eng_sent3": raw("finding_idiomaticity/dataset/EN/naturalistics_examplesent3.csv"),
        "pt_sent1": raw("finding_idiomaticity/dataset/PT/naturalistics_examplesent1.csv"),
        "pt_sent2": raw("finding_idiomaticity/dataset/PT/naturalistics_examplesent2.csv"),
        "pt_sent3": raw("finding_idiomaticity/dataset/PT/naturalistics_examplesent3.csv"),
    }

}

NC_RENAME_DICT = {
    "compound_lemma": "expression",
    "headLemma": "head",
    "modifierLemma": "modifier",
    "compositionality": "compositionality_score",
    "equivalents": "raw_paraphrases"
}

NCS_RENAME_DICT = {
    "compound": "expression",
    "compositionality": "compositionality_score",
}

SEMEVAL_RENAME_DICT = {
    "ID": "original_ID",
    "Setting": "semeval_setting",
    "Language": "lang",
    "MWE": "expression",
}

SEMEVAL_B_RENAME_DICT = {
    "ID": "original_ID",
    "Language": "lang",
    "MWE1": "expression",
    "sentence1": "sentence_1",
    "sentence2": "sentence_2",
}

DICE_RENAME_DICT = {
    "ID": "original_ID",
    "Idiom": "expression",
    "Sentence_Cleaned": "sentence",
    "Extracted_Phrase": "extracted_phrase",
}

ncimp_RENAME_DICT = {
    "compound": "expression",
    "original sentence": "sentence",
    "head_1": "head",
    "modifier_1": "modifier",
    "CompositionalityType": "compositionality_type",
    "CompositionalityToken": "compositionality_token",
}



def add_metadata(df, name, ):

    df["source"] = name

    return df



def combine_nc(datasets, name,):

    dataset_paths = datasets[name]
    print(dataset_paths)

    # combine eng-extra with eng, and form the english set

    eng = pd.read_csv(dataset_paths["eng"], sep="\t")

    eng_extra = pd.read_csv(dataset_paths["eng-extra"], sep="\t")

    all_eng = pd.concat([eng, eng_extra])

    all_eng["lang"] = "eng"


    # combine the rest of the langs with eng
    rest_langs = ["fr", "pt"]

    rest_langs_dfs = []

    for lang in rest_langs:

        df = pd.read_csv(dataset_paths[lang], sep="\t")
        df["lang"] = lang

        rest_langs_dfs.append(df)

    all_nc = pd.concat([all_eng, *rest_langs_dfs])

    return all_nc


def run_nc(datasets, name, save_data=False):


    nc = combine_nc(datasets, name)

    # drop columns that are not needed in the df
    nc_drop_cols = ["compound_surface", "compound_lemmapos", "nAnnot", "avgHead", "stdevHead", "avgModifier", "stdevModifier", "stdevHeadModifier"]

    nc_dropped = nc.drop(columns=nc_drop_cols)

    nc_dropped = nc_dropped.rename(columns=NC_RENAME_DICT)


    # add in metadata
    data = add_metadata(nc_dropped, "nc")

    #replace "_" with space
    data["expression"] = data["expression"].apply(lambda x: x.replace("_", " "))


    # save
    if save_data:
        data.to_csv(PROC_DIR / "nc.csv", index=False)

    return data



###### NCS ######



# leading "This is a/an" (eng) or "Este é um / Esta é uma / ..." (pt) templates
NCS_TEMPLATE_PREFIX = {
    "eng": r"^This is an?\s+",
    "pt": r"^(Este|Esta|Estes|Estas|Isto)\s+(é|são)\s+(?:(umas|uma|uns|um|os|as|o|a)\s+)?",
}


def strip_template(text, lang):
    """Remove the demonstrative-copula template ("This is a X" / "Este é um X .")
    so that only the head/modifier/synonym phrase remains."""
    text = re.sub(NCS_TEMPLATE_PREFIX[lang], "", str(text))
    text = re.sub(r"\s*\.?\s*$", "", text)  # strip trailing " ." / whitespace (pt)
    return text.strip()


def extract_head_mod(df, lang):
    df["head"] = df["head only"].apply(lambda x: strip_template(x, lang))
    df["modifier"] = df["modifier only"].apply(lambda x: strip_template(x, lang))

    return df



def extract_raw_paraphrase(df, lang):

    df["raw_paraphrase"] = df["mwe synonym"].apply(lambda x: strip_template(x, lang))

    return df


def combine_ncs(dataset, name, save_data=False):

    dataset_paths = dataset[name]

    # language drives the template-stripping; ncs-eng -> eng, otherwise pt
    lang = "eng" if name == "ncs-eng" else "pt"

    snapshots = []

    for feature, filepath in dataset_paths.items():

        df = pd.read_csv(filepath)

        if feature == "head_mod":
            hm_extracted = extract_head_mod(df, lang)
            snapshots.append(hm_extracted)

        elif feature == "mwe_synonym":
            rp_extracted = extract_raw_paraphrase(df, lang)
            snapshots.append(rp_extracted)

        elif feature == "compositionality_score":
            comp = df[["compound", "compositionality"]]
            snapshots.append(comp)

    combined = snapshots[0]
    for snapshot in snapshots[1:]:
        combined = combined.merge(snapshot, on="compound")

    # remove unnecessary columns

    columns_to_drop = ['neutral sentence_x', 'neutral sentence_y', 'mwe synonym', 'head only', 'modifier only',]

    combined = combined.drop(columns=columns_to_drop).rename(columns=NCS_RENAME_DICT)

    combined["lang"] = lang

    combined = add_metadata(combined, "nctti")

    if save_data:
        combined.to_csv(PROC_DIR / f"{name}.csv", index=False)

    return combined



###### SEMEVAL ####



def join_split_and_label(semeval_files, split_name):

    #combine the test with test-labels
    df = pd.read_csv(semeval_files[split_name])

    if split_name == "test":
        labels = "test-labels"
    elif split_name == "dev":
        labels = "dev-labels"

    df_labels = pd.read_csv(semeval_files[labels])
    df_combined = df.merge(df_labels, on=["ID", "Language"]).drop(columns=["DataID"])

    df_combined["original_split"] = split_name

    return df_combined


def combine_semeval(datasets, name, save_data=False):

    semeval_files = datasets[name]

    #combine test with test-labels
    df_test = join_split_and_label(semeval_files, "test")

    #combined dev with dev-labels
    df_dev = join_split_and_label(semeval_files, "dev")

    # combine the rest of the files

    splits = list(semeval_files.keys())
    nonTest_splits = [x for x in splits if "test" not in x and "dev" not in x]

    print(nonTest_splits)

    train_dfs = [pd.read_csv(semeval_files[x]) for x in nonTest_splits]

    for df in train_dfs:
        df["original_split"] = "train"

    all_dfs = [*train_dfs, df_test, df_dev]

    combined = pd.concat(all_dfs, ignore_index=True).drop(columns=["DataID", "Previous", "Target", "Next"]).rename(columns=SEMEVAL_RENAME_DICT)

    # SemEval repeats each expression across many example sentences; keep just
    # one row per (expression, Label) so each expression yields a single
    # idiomatic (1) and a single literal (0) row, mirroring the DICE dedup.
    combined = combined.drop_duplicates(subset=["expression", "Label"]).reset_index(drop=True)

    combined = add_metadata(combined, "semeval_a")

    if save_data:
        combined.to_csv(PROC_DIR / "semeval_subtaskA.csv", index=False)

    return combined



###### SEMEVAL SubTaskB ####


def _common_affix_diff(s1, s2):
    """Fallback: strip the shared char prefix/suffix of two strings and return
    the differing middle of s2 (used when the MWE can't be located in s1)."""
    n = min(len(s1), len(s2))
    p = 0
    while p < n and s1[p] == s2[p]:
        p += 1
    q = 0
    while q < n - p and s1[-1 - q] == s2[-1 - q]:
        q += 1
    para = s2[p: len(s2) - q].strip()
    return para if para else pd.NA


def extract_paraphrase(mwe, s1, s2):
    """In SubTaskB, sentence_1 contains the expression (MWE1) and sentence_2 is
    the same sentence with the expression swapped for its paraphrase. Locate the
    MWE in sentence_1 and return whatever text replaced it in sentence_2.

    Anchoring on the MWE span (rather than a plain char diff) keeps words the
    expression and paraphrase happen to share, e.g. "birth rate" -> "birth
    statistic" returns the full "birth statistic", not just "statistic".
    """
    if not (isinstance(mwe, str) and isinstance(s1, str) and isinstance(s2, str)):
        return pd.NA

    idx = s1.lower().find(mwe.lower())
    if idx == -1:
        return _common_affix_diff(s1, s2)

    prefix = s1[:idx]
    suffix = s1[idx + len(mwe):]

    # sentence_2 should be prefix + paraphrase + suffix (context preserved)
    if s2.startswith(prefix) and s2.endswith(suffix) and len(s2) >= len(prefix) + len(suffix):
        return s2[len(prefix): len(s2) - len(suffix)].strip()

    return _common_affix_diff(s1, s2)


def combine_semeval_b(datasets, name, save_data=False):
    """Build the SubTaskB (sentence-pair similarity) data, labelling each row
    by its sim value: sim == 1 -> idiomatic ("i"), sim == None -> literal ("l").
    Only train and dev have gold sim labels, so test/eval are excluded."""

    semeval_files = datasets[name]

    # train_data already carries the sim column
    train = pd.read_csv(semeval_files["train"])
    train["original_split"] = "train"

    # dev needs its gold labels joined on (ID, Language)
    dev = pd.read_csv(semeval_files["dev"])
    dev_gold = pd.read_csv(semeval_files["dev-gold"])
    dev = dev.merge(dev_gold[["ID", "Language", "sim"]], on=["ID", "Language"], how="inner")
    dev["original_split"] = "dev"

    # rename before concat: train uses sentence_1/2 natively, dev uses sentence1/2,
    # so normalise the column names first to avoid duplicate columns
    train = train.rename(columns=SEMEVAL_B_RENAME_DICT)
    dev = dev.rename(columns=SEMEVAL_B_RENAME_DICT)

    combined = pd.concat([train, dev], ignore_index=True)

    # sim is a string ("1"/"None") in train and a float in dev.gold -> normalise
    # ("None" / missing becomes NaN here)
    combined["sim"] = pd.to_numeric(combined["sim"], errors="coerce")

    # label the expression by sim: sim == 1 -> idiomatic ("i"), sim == None -> literal ("l")
    combined["label"] = pd.Series(
        pd.NA, index=combined.index, dtype="object"
    )
    combined.loc[combined["sim"] == 1.0, "label"] = "i"
    combined.loc[combined["sim"].isna(), "label"] = "l"

    # keep only the clearly-labelled pairs (drops dev rows with intermediate sim)
    combined = combined[combined["label"].notna()].reset_index(drop=True)

    # the bare paraphrase is whatever replaced the expression in sentence_2
    combined["raw_paraphrase"] = combined.apply(
        lambda r: extract_paraphrase(r["expression"], r["sentence_1"], r["sentence_2"]), axis=1
    )

    keep_cols = ["original_ID", "lang", "expression", "MWE2", "sentence_1", "sentence_2", "raw_paraphrase", "sim", "label", "original_split"]
    combined = combined[keep_cols]

    # Keep one row per (expression, label) so each expression yields at most one
    # idiomatic ("i") and one literal ("l") row (mirrors the DICE / SubTaskA dedup).
    combined = combined.drop_duplicates(subset=["expression", "label"]).reset_index(drop=True)

    # head / modifier (multilingual EN+PT), same scheme as DICE but per-language:
    #   literal ("l")   -> syntactic head + modifier from the per-language parse
    #   idiomatic ("i") -> multilingual-BERT contextual cosine vs the paraphrase,
    #                      embedding the expression in sentence_1 (which contains it)
    multi_tok, multi_model = _get_bert(_MULTI_BERT)

    def _head_mod(row):
        lang = LANG_NORMALIZE.get(row["lang"], row["lang"])
        if lang not in _SPACY_MODELS:        # no parser available for this language
            return pd.Series([None, None])
        nlp = _get_nlp(lang)
        if row["label"] == "l":
            return pd.Series(syntactic_head_mod(row["expression"], nlp))
        if row["label"] == "i":
            return pd.Series(
                similarity_head_mod(row["expression"], row["raw_paraphrase"], row["sentence_1"], nlp, multi_tok, multi_model)
            )
        return pd.Series([None, None])

    tqdm.pandas(desc="SemEval-B head/modifier")
    combined[["head", "modifier"]] = combined.progress_apply(_head_mod, axis=1)

    combined = add_metadata(combined, "semeval_b")

    if save_data:
        combined.to_csv(PROC_DIR / "semeval_subtaskB.csv", index=False)

    return combined



###### DICE #####

# which model's paraphrase column to use for idiomatic DICE rows
DICE_PARAPHRASE_COL = "paraphrase1_gpt55pro20260423"

# spaCy POS of a phrase's head token -> the phrase type it implies
_POS_TO_PHRASE = {"VERB": "VP", "AUX": "VP", "ADP": "PP", "NOUN": "NP", "PROPN": "NP"}

# spaCy is heavy to import/load, so load each language model lazily and once.
# Keyed by normalised language code (see LANG_NORMALIZE).
_SPACY_MODELS = {"eng": "en_core_web_sm", "pt": "pt_core_news_sm"}
_NLP_CACHE = {}


def _get_nlp(lang="eng"):
    if lang not in _NLP_CACHE:
        import spacy
        _NLP_CACHE[lang] = spacy.load(_SPACY_MODELS[lang])
    return _NLP_CACHE[lang]


def load_dice_paraphrases(path, col=DICE_PARAPHRASE_COL):
    """Read paraphrases.csv and return an {expression -> paraphrase} map from the
    chosen model column. Expressions are lower-cased/stripped so they match
    DICE's expression strings."""
    para = pd.read_csv(path)
    para["expression"] = para["expression"].astype(str).str.strip().str.lower()
    return dict(zip(para["expression"], para[col]))


def literal_head_word(expression, nlp=None):
    """For a literal expression, return the single head word to keep as the
    raw_paraphrase: the verb of a verb phrase, the noun of a noun phrase, or the
    preposition of a prepositional phrase. The phrase type is read off the
    dependency-parse root's POS. Expressions whose root isn't a verb / noun /
    preposition (e.g. adjective or adverb coordinations like "free and easy")
    don't fit VP/NP/PP and return None so they can be discarded."""
    nlp = nlp or _get_nlp()
    doc = nlp(str(expression))
    if len(doc) == 0:
        return None
    roots = [t for t in doc if t.dep_ == "ROOT"]
    root = roots[0] if roots else doc[0]
    if root.pos_ in _POS_TO_PHRASE:
        return root.text
    return None


def dice_raw_paraphrase(df, paraphrases_path):
    """Add a raw_paraphrase column: idiomatic ("i") rows take the model
    paraphrase from paraphrases.csv; literal ("l") rows keep the head word of
    the expression (verb / noun / preposition by phrase type)."""
    para_map = load_dice_paraphrases(paraphrases_path)
    nlp = _get_nlp()

    def _paraphrase(row):
        expr = str(row["expression"]).strip().lower()
        if row["label"] == "i":
            return para_map.get(expr)
        if row["label"] == "l":
            return literal_head_word(expr, nlp)
        return None

    df["raw_paraphrase"] = df.apply(_paraphrase, axis=1)

    # drop rows with no paraphrase: literal expressions that aren't VP/NP/PP
    # (and any idiom missing from paraphrases.csv)
    df = df[df["raw_paraphrase"].notna()].reset_index(drop=True)
    return df


# --- head / modifier extraction ------------------------------------------------
#
# Literal ("l") rows decompose compositionally, so head/modifier come straight
# from the dependency parse. Idiomatic ("i") rows don't, so we follow Mi et al.
# (arXiv:2606.03817) and measure each expression word's *contextualised*
# similarity to the paraphrase (the idiom's meaning) with ModernBERT, taking the
# most similar word as the head.

# content POS — everything else (DET, ADP, CCONJ, PRON, AUX, PART, …) is a function word
_CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}
# dependency relations treated as the syntactic modifier of the head
_MODIFIER_DEPS = {"amod", "compound", "nmod", "advmod", "npadvmod", "poss", "nummod"}


def syntactic_head_mod(expression, nlp):
    """label == 'l': head = dependency-parse ROOT, modifier = the root's
    modifier-type dependents joined in surface order."""
    doc = nlp(str(expression))
    if len(doc) == 0:
        return None, None
    roots = [t for t in doc if t.dep_ == "ROOT"]
    root = roots[0] if roots else doc[0]
    mods = sorted((c for c in root.children if c.dep_ in _MODIFIER_DEPS), key=lambda t: t.i)
    return root.text, (" ".join(t.text for t in mods) if mods else None)


# Contextual embeddings for the idiomatic-row head choice. English DICE uses
# ModernBERT; multilingual SemEval uses multilingual BERT. Loaded lazily and
# cached by model name (heavy), mirroring the spaCy loader above.
_DICE_BERT = "answerdotai/ModernBERT-base"
_MULTI_BERT = "bert-base-multilingual-cased"
_BERT_CACHE = {}


def _get_bert(name):
    if name not in _BERT_CACHE:
        import torch
        from transformers import AutoTokenizer, AutoModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModel.from_pretrained(name).eval().to(device)
        _BERT_CACHE[name] = (tok, model)
    return _BERT_CACHE[name]


def _final_layer(text, tok, model):
    """Final-layer hidden states (n_subtok, d) and per-subtoken char offsets."""
    import torch
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = {k: v.to(model.device) for k, v in enc.items()}  # match the model's device (GPU if available)
    with torch.no_grad():
        hidden = model(**enc).last_hidden_state[0]
    return hidden, offsets


def _pool_span(hidden, offsets, start, end):
    """Mean-pool the final-layer vectors of all (non-special) subtokens whose
    char span overlaps [start, end); None if nothing overlaps."""
    idx = [i for i, (a, b) in enumerate(offsets)
           if not (a == 0 and b == 0) and a < end and b > start]
    if not idx:
        return None
    return hidden[idx].mean(0)


def _cosine(a, b):
    import torch
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def similarity_head_mod(expression, paraphrase, sentence, nlp, tok, model):
    """label == 'i': embed each expression word in its sentence context with a
    contextual model (ModernBERT for DICE / multilingual BERT for SemEval) and
    pick as head the word whose final-layer vector is most cosine-similar to the
    mean-pooled paraphrase vector; the modifier is the remaining content word(s).
    Following Mi et al. (arXiv:2606.03817)."""
    if not isinstance(paraphrase, str) or not paraphrase.strip():
        return None, None

    # paraphrase vector: mean-pool its final-layer subtokens (the idiom's meaning)
    p_hidden, p_offsets = _final_layer(paraphrase.strip(), tok, model)
    para_vec = _pool_span(p_hidden, p_offsets, 0, len(paraphrase.strip()))
    if para_vec is None:
        return None, None

    # embed the expression inside its sentence so its tokens are contextualised;
    # fall back to the bare expression if it isn't found there
    expr = str(expression)
    ctx = sentence if isinstance(sentence, str) else expr
    offset = ctx.lower().find(expr.lower())
    if offset == -1:
        ctx, offset = expr, 0

    hidden, sub_offsets = _final_layer(ctx, tok, model)

    # spaCy supplies the expression's word tokens + char spans (relative to expr),
    # shifted by `offset` to index into the sentence we actually embedded
    doc = nlp(expr)
    scored = []
    for t in doc:
        # only content words are eligible to be the head (a function word like
        # "the"/"all" otherwise sometimes wins the cosine)
        if t.pos_ not in _CONTENT_POS:
            continue
        ws = offset + t.idx
        wvec = _pool_span(hidden, sub_offsets, ws, ws + len(t.text))
        if wvec is not None:
            scored.append((t, _cosine(wvec, para_vec)))
    if not scored:
        return None, None

    # NB: spaCy Token objects don't preserve identity across accesses, so exclude
    # the head by index (`t.i`), not by `is`.
    head_tok = max(scored, key=lambda x: x[1])[0]
    mods = [t for t in doc if t.i != head_tok.i and t.pos_ in _CONTENT_POS]
    return head_tok.text, (" ".join(t.text for t in mods) if mods else None)


def run_dice(datasets, name, save_data=False):

    dice_path = datasets[name][name]

    df = pd.read_csv(dice_path)

    # drop the raw (uncleaned) sentence; Sentence_Cleaned becomes the sentence column
    df = df.drop(columns=["Sentence_Original"]).rename(columns=DICE_RENAME_DICT)

    # DICE is English only; label is "i" (idiomatic) / "l" (literal)
    df["lang"] = "eng"

    # DICE repeats each expression across many example sentences; keep just one
    # row per (expression, label) so e.g. "smell a rat" yields a single
    # idiomatic row and a single literal row.
    df = df.drop_duplicates(subset=["expression", "label"]).reset_index(drop=True)

    # idiomatic rows -> model paraphrase; literal rows -> phrase head word
    df = dice_raw_paraphrase(df, datasets[name]["paraphrases"])

    # head / modifier:
    #   literal ("l")    -> syntactic head + modifier from the dependency parse
    #   idiomatic ("i")  -> ModernBERT contextual cosine vs the paraphrase
    nlp = _get_nlp("eng")
    tok, model = _get_bert(_DICE_BERT)

    def _head_mod(row):
        if row["label"] == "l":
            return pd.Series(syntactic_head_mod(row["expression"], nlp))
        if row["label"] == "i":
            return pd.Series(
                similarity_head_mod(row["expression"], row["raw_paraphrase"], row["sentence"], nlp, tok, model)
            )
        return pd.Series([None, None])

    tqdm.pandas(desc="DICE head/modifier")
    df[["head", "modifier"]] = df.progress_apply(_head_mod, axis=1)

    df = add_metadata(df, "dice")

    if save_data:
        df.to_csv(PROC_DIR / "dice.csv", index=False)

    return df



###### NCIMP #####


def combine_ncimp(datasets, name, save_data=False):
    """Build the ncimp dataset at token level: one row per naturalistic example
    sentence, carrying both the type-level (context-independent) and token-level
    (in-context) human compositionality scores."""

    paths = datasets[name]

    # human_compositionality scores.xlsx holds the type/token scores; the xlsx
    # 'language' column uses 'en'/'pt' codes
    scores = pd.read_excel(paths["scores"])
    scores = scores[scores["experiment_type"] == "Naturalistic"]

    snapshots = []

    for lang_label, lang_code in [("eng", "en"), ("pt", "pt")]:
        for i in [1, 2, 3]:

            # the actual example-sentence text lives in the per-file CSVs
            raw = pd.read_csv(paths[f"{lang_label}_sent{i}"])

            # bare head/modifier words live in head_1/modifier_1 (the "original
            # head/modifier only" columns are full sentences, not words). Only the
            # EN files carry these; PT has no bare-word column, so it stays NaN.
            keep = ["compound", "original sentence"]
            keep += [c for c in ("head_1", "modifier_1") if c in raw.columns]
            sent_df = raw[keep]

            # the matching scores for this language + example-sentence file
            fname = f"naturalistics_examplesent{i}.csv"
            sub = scores[(scores["language"] == lang_code) & (scores["file"].str.endswith(fname))]
            sub = sub[["compound", "CompositionalityType", "CompositionalityToken"]]

            merged = sub.merge(sent_df, on="compound")
            merged["lang"] = lang_label

            snapshots.append(merged)

    combined = pd.concat(snapshots, ignore_index=True).rename(columns=ncimp_RENAME_DICT)

    combined = add_metadata(combined, "ncimp")

    if save_data:
        combined.to_csv(PROC_DIR / f"{name}.csv", index=False)

    return combined


###### UNIFY ALL ######


# normalise the various language codes to one scheme so the same language gets
# the same code across every source (nc/nctti/ncimp use eng/pt/fr; semeval uses
# the uppercase EN/PT/GL)
LANG_NORMALIZE = {
    "eng": "eng", "en": "eng", "EN": "eng",
    "pt": "pt", "PT": "pt", "por": "pt",
    "fr": "fr", "FR": "fr", "fra": "fr",
    "gl": "gl", "GL": "gl", "glg": "gl",
}


# the focused, source-agnostic schema the unified dataframe exposes
UNIFIED_COLS = [
    "source",                  # which dataset the row came from
    "lang",                    # normalised language code
    "expression",              # the MWE / compound
    "head",                    # head of the compound (nc / nctti)
    "modifier",                # modifier of the compound (nc / nctti)
    "label",                   # idiomatic-vs-literal style label (semeval_a / dice)
    "compositionality_score",  # type-level human score (nc / nctti)
    "compositionality_type",   # ncimp context-independent score
    "compositionality_token",  # ncimp in-context (per-sentence) score
    "raw_paraphrase",          # original paraphrase / synonym for the expression
    "original_split",          # the source's own train/dev/test split (semeval a & b)
]

# each unified column is filled from the first source column that exists and is
# non-null, in priority order (different sources name the same thing differently)
COALESCE_MAP = {
    "label": ["label", "Label"],
    # nctti and semeval_b both expose "raw_paraphrase" directly; nc uses the
    # plural "raw_paraphrases"
    "raw_paraphrase": ["raw_paraphrase", "raw_paraphrases"],
}


def coalesce_columns(df, target, sources):
    """Fill `target` from the first present, non-null `sources` column per row."""
    present = [c for c in sources if c in df.columns]

    if not present:
        df[target] = pd.NA
        return df

    series = df[present[0]].copy()
    for col in present[1:]:
        series = series.fillna(df[col])

    df[target] = series
    return df


def unify_all(datasets, save_data=False):
    """Build every dataset and stack them into one long-format dataframe with a
    single, source-agnostic schema (see UNIFIED_COLS).

    Each row only fills the columns its source provides (everything else is
    NaN). Source-specific column names (e.g. nc's "raw_paraphrases", semeval
    SubTaskB's "sentence_2") are coalesced onto the shared columns first.
    """

    frames = [
        run_nc(datasets, "nc"),
        combine_ncs(datasets, "ncs-eng"),
        combine_ncs(datasets, "ncs-pt"),
        # semeval subtask A intentionally excluded from the unified set
        combine_semeval_b(datasets, "semeval_b"),
        run_dice(datasets, "dice"),
        combine_ncimp(datasets, "ncimp"),
    ]

    unified = pd.concat(frames, ignore_index=True)

    # unify language codes across sources (e.g. EN -> eng)
    unified["lang"] = unified["lang"].map(LANG_NORMALIZE).fillna(unified["lang"])

    # collapse the differently-named source columns onto the shared schema
    for target, sources in COALESCE_MAP.items():
        unified = coalesce_columns(unified, target, sources)

    # any unified column a source never produced is created as all-NaN
    for col in UNIFIED_COLS:
        if col not in unified.columns:
            unified[col] = pd.NA

    unified = unified[UNIFIED_COLS]

    if save_data:
        unified.to_csv(PROC_DIR / "unified.csv", index=False)

    return unified


if __name__ == "__main__":

    PROC_DIR.mkdir(parents=True, exist_ok=True)

    nc_data = run_nc(DATASETS, "nc", save_data=True)

    ncs_eng_data = combine_ncs(DATASETS, "ncs-eng", save_data=True)

    ncs_pt_data = combine_ncs(DATASETS, "ncs-pt", save_data=True)

    semeval_data = combine_semeval(DATASETS, "semeval", save_data=True)

    semeval_b_data = combine_semeval_b(DATASETS, "semeval_b", save_data=True)

    dice_data = run_dice(DATASETS, "dice", save_data=True)

    ncimp_data = combine_ncimp(DATASETS, "ncimp", save_data=True)

    unified_data = unify_all(DATASETS, save_data=True)






