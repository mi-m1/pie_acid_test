import json
import pandas as pd
embeddings_path = "embeddings/json/xlm-roberta-base_compounds.json"

lst_ebeddings = json.load(open(embeddings_path, "r", encoding="utf-8"))
df = pd.DataFrame(lst_ebeddings)

print(df)

for corpus in df["dataset"].unique():
    corpus_df = df[df["dataset"] == corpus]
    for task in corpus_df["label_head_modifier"].unique():
        task_df = corpus_df[corpus_df["label_head_modifier"] == task]
        print(f"Corpus: {corpus}, Label: {task}, #items: {len(task_df)}")
    for task in corpus_df["label_idiomaticity"].unique():
        task_df = corpus_df[corpus_df["label_idiomaticity"] == task]
        print(f"Corpus: {corpus}, Label: {task}, #items: {len(task_df)}")