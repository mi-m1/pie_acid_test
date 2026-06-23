import pandas as pd

df = pd.read_csv("/mnt/parscratch/users/acq22zm/valeria_book_chapter/data/raw/semeval2022_task2/SubTaskB/TrainData/train_data.csv")

# df = df[df["source"] == "semeval_a" or "semeval_b"]

# print(df.shape)


print(df["sim"].value_counts())

print(df.shape)

