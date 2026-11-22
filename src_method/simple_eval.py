import pandas as pd
from sklearn.metrics import classification_report
from glob import glob
import json
import sys
from tqdm import tqdm


input_file = sys.argv[1] if len(sys.argv) > 1 else "experiments/alg1_nc_avg/predictions/"

json_files = glob(f"{input_file}/*.json")

results = {}
for json_file in tqdm(json_files, desc="Processing JSON files"):
    df = pd.DataFrame(json.load(open(json_file, "r", encoding="utf-8")))
    # print(df)
    # print(df.columns)
    df = df[["gold", "pred"]]
    # print(f"Results for {json_file}:")
    results[json_file] = {
        "classification_report": classification_report(df["gold"], df["pred"], digits=4, zero_division=0),
        "f1_score": classification_report(df["gold"], df["pred"], digits=4, output_dict=True, zero_division=0)["weighted avg"]["f1-score"]
    }
    # classification_report(df["gold"], df["pred"], digits=4, zero_division=0)
    # f1 = classification_report(df["gold"], df["pred"], digits=4, output_dict=True, zero_division=0)["weighted avg"]["f1-score"]

# sorted_results = sorted(results.items(), key=lambda x: x[1]["f1_score"], reverse=True)
with open(f"{input_file}/summary.txt", "w", encoding="utf-8") as f:
    for s in ["train", "dev"]:
        for json_file in sorted(results.keys(), key=lambda x: int("".join([i for i in x if i.isdigit()]))):
            if f"{s}_" in json_file:
                result = results[json_file]
                f.write(f"Results for {json_file}:\n")
                f.write(result["classification_report"])
                f.write("\n\n")
                print(json_file, round(result["f1_score"],2))