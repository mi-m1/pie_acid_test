import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm
from nltk.corpus import wordnet as wn

# NOTE: `openai` is imported lazily inside generate_paraphrases so that the
# (local, free) WordNet synonym generation can run without the openai package
# or an API key installed.


# Paths are derived from the repo root so the script works after a fresh clone.
# Repo root is two levels up from preprocessing/src/.
REPO_ROOT = Path(__file__).resolve().parents[2]
UNIFIED_PATH = str(REPO_ROOT / "data" / "processed" / "unified.csv")
# single output file holding every paraphrase/synonym source as its own column
OUTPUT_PATH = str(REPO_ROOT / "data" / "processed" / "paraphrases.csv")


# map the dataset's language codes to full names so the model knows which
# language to paraphrase in
LANG_NAMES = {
    "eng": "English",
    "pt": "Portuguese",
    "fr": "French",
    "gl": "Galician",
}

# map the dataset's language codes to the Open Multilingual WordNet codes
# (these need nltk.download('wordnet') and nltk.download('omw-1.4'))
WORDNET_LANGS = {
    "eng": "eng",
    "pt": "por",
    "fr": "fra",
    "gl": "glg",
}


SYSTEM_PROMPT = (
    "You are a lexicographer. Given a multiword expression (an idiom or noun "
    "compound), reply with a SINGLE word in the same language that best "
    "paraphrases its overall meaning. Reply with only that one word: no "
    "punctuation, no quotes, no explanation."
)


def unique_expressions(unified_path=UNIFIED_PATH):
    """Return the unique (expression, lang) pairs from the unified dataset."""
    df = pd.read_csv(unified_path)

    pairs = (
        df[["expression", "lang"]]
        .dropna(subset=["expression"])
        .drop_duplicates()
        .reset_index(drop=True)
    )
    return pairs


def build_user_prompt(expression, lang):
    language = LANG_NAMES.get(lang, lang)
    return (
        f"Language: {language}\n"
        f"Expression: {expression}\n"
        "One-word paraphrase:"
    )


def extract_reasoning(response):
    """Pull the reasoning summary out of a Responses API result.

    The gpt-5 family doesn't expose raw chain-of-thought; with
    `reasoning={"summary": ...}` it returns summary text inside `reasoning`
    items in `response.output`. Each item carries a list of summary parts.
    Returns the joined text, or "" if the model emitted no summary.
    """
    parts = []
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) == "reasoning":
            for summary in getattr(item, "summary", None) or []:
                text = getattr(summary, "text", "")
                if text:
                    parts.append(text)
    return "\n".join(parts)


USAGE_FIELDS = ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")


def extract_usage(response):
    """Pull token counts out of a Responses API result.

    `response.usage` carries input/output/total totals; the reasoning-token
    count lives under `output_tokens_details`. Returns a dict keyed by
    USAGE_FIELDS, with None for anything the response didn't report.
    """
    usage = getattr(response, "usage", None)
    details = getattr(usage, "output_tokens_details", None)
    return {
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "reasoning_tokens": getattr(details, "reasoning_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def get_paraphrase(client, MODEL, expression, lang):
    """Prompt the OpenAI Responses API for a one-word paraphrase of a single expression.

    Returns (paraphrase, reasoning_summary, usage_dict).
    """
    response = client.responses.create(
        model=MODEL,
        instructions=SYSTEM_PROMPT,
        input=build_user_prompt(expression, lang),
        # generous budget: on reasoning models (the gpt-5 family) reasoning tokens
        # count against this, so a tiny cap (e.g. 10) can return empty output_text.
        # A few expressions exhausted a 2000-token cap entirely on reasoning and
        # returned empty output, so the budget is raised to leave room for the word.
        max_output_tokens=4000,
        # ask the model to return a summary of its reasoning so we can save it
        reasoning={"summary": "auto"},
    )

    text = (response.output_text or "").strip()
    # keep only the first token in case the model returns more than one word
    paraphrase = text.split()[0].strip(".,;:\"'") if text else ""
    return paraphrase, extract_reasoning(response), extract_usage(response)


def model_shorthand(model):
    """Compact, column-safe form of the model name (gpt-4o-mini -> gpt4omini)."""
    return model.replace("-", "").replace(".", "").replace("_", "")


def load_or_init(unified_path, output_path):
    """Start from the existing output file (so columns from other sources are
    kept) and make sure every unique expression has a row."""
    pairs = unique_expressions(unified_path)

    if os.path.exists(output_path):
        existing = pd.read_csv(output_path)
        # left-merge keeps all unique expressions and every column already saved
        return pairs.merge(existing, on=["expression", "lang"], how="left")

    return pairs.copy()


def generate_paraphrases(
    model,
    unified_path=UNIFIED_PATH,
    output_path=OUTPUT_PATH,
    max_workers=8,
    save_every=20,
):
    from openai import OpenAI  # imported here so WordNet-only runs don't need it

    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
        )  # reads OPENAI_API_KEY from the environment

    shorthand = model_shorthand(model)
    column = f"paraphrase1_{shorthand}"
    reasoning_col = f"reasoning1_{shorthand}"
    usage_cols = {field: f"{field}_{shorthand}" for field in USAGE_FIELDS}

    # one shared file: each source adds its own column, only filling the cells it
    # is still missing (so reruns and multiple sources are both cheap-resumable)
    data = load_or_init(unified_path, output_path)
    for col in (column, reasoning_col, *usage_cols.values()):
        if col not in data.columns:
            data[col] = pd.NA

    # A row counts as done only if it has BOTH a paraphrase and the token counts.
    # This re-calls rows written before usage tracking existed (paraphrase present
    # but token columns empty) so their usage gets backfilled, while still skipping
    # fully-populated rows. Token counts can't be recovered without a fresh call,
    # so the paraphrase for those rows is regenerated alongside them.
    total_col = usage_cols["total_tokens"]
    todo = data[data[column].isna() | data[total_col].isna()]
    print(f"{len(data)} unique expressions, {len(data) - len(todo)} already done for {column}, {len(todo)} to do")

    def fetch(idx, expression, lang):
        """Worker: the slow, network-bound API call. Returns no shared state."""
        try:
            paraphrase, reasoning, usage = get_paraphrase(client, model, expression, lang)
            return idx, paraphrase, reasoning, usage
        except Exception as e:
            print(f"failed on {expression!r} ({lang}): {e}")
            return idx, pd.NA, pd.NA, {}

    # The OpenAI client is thread-safe, so the worker threads only do the API
    # call and hand the result back. All DataFrame mutation and CSV writing stay
    # on this single (main) thread, where pandas is safe and the periodic save
    # still guarantees an interruption never loses much progress.
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(fetch, idx, row["expression"], row["lang"])
            for idx, row in todo.iterrows()
        ]

        completed = 0
        for future in tqdm(as_completed(futures), total=len(futures)):
            idx, paraphrase, reasoning, usage = future.result()
            data.at[idx, column] = paraphrase
            data.at[idx, reasoning_col] = reasoning
            for field, col in usage_cols.items():
                data.at[idx, col] = usage.get(field)

            # flush periodically rather than after every call: with many threads
            # in flight, writing the whole CSV every time would dominate runtime
            completed += 1
            if completed % save_every == 0:
                data.to_csv(output_path, index=False)

    data.to_csv(output_path, index=False)
    print(f"saved {len(data)} paraphrases to {output_path}")
    return data


def wordnet_synonyms(expression, lang):
    """Return the WordNet synonyms of an expression in its own language.

    WordNet stores multiword entries with underscores (e.g. "ancient_history"),
    so we underscore-join before lookup and space-join the results back. The
    expression itself is excluded, and order/uniqueness are preserved.
    """
    wn_lang = WORDNET_LANGS.get(lang)
    if wn_lang is None:
        return []

    lemma = expression.strip().lower().replace(" ", "_")

    synonyms = []
    for synset in wn.synsets(lemma, lang=wn_lang):
        for name in synset.lemma_names(lang=wn_lang):
            word = name.replace("_", " ")
            if word.lower() != expression.strip().lower() and word not in synonyms:
                synonyms.append(word)

    return synonyms


def generate_wordnet_synonyms(unified_path=UNIFIED_PATH, output_path=OUTPUT_PATH):
    """Look up WordNet synonyms for every unique expression and add them to the
    shared output file (preserving any paraphrase columns already there).

    Two columns are written: `wordnet_synonyms` (all synonyms, "; "-joined) and
    `wordnet_synonym1` (just the first, to mirror the one-word paraphrase).
    """
    data = load_or_init(unified_path, output_path)

    all_col, first_col = "wordnet_synonyms", "wordnet_synonym1"

    for idx, row in tqdm(data.iterrows(), total=len(data)):
        synonyms = wordnet_synonyms(row["expression"], row["lang"])

        data.at[idx, all_col] = "; ".join(synonyms) if synonyms else pd.NA
        data.at[idx, first_col] = synonyms[0] if synonyms else pd.NA

    data.to_csv(output_path, index=False)

    found = data[first_col].notna().sum()
    print(f"saved {len(data)} rows to {output_path} ({found} with a WordNet synonym)")
    return data


if __name__ == "__main__":

    MODELS = ["gpt-5.5-pro-2026-04-23", "gpt-5-nano-2025-08-07"]

    # everything lands in OUTPUT_PATH: each OpenAI model as its own
    # paraphrase1_<shorthand> column, plus the WordNet synonym columns
    for model in MODELS:
        generate_paraphrases(model)

    generate_wordnet_synonyms()


