import pandas as pd

data = []

for file in ["train.txt", "test.txt", "val.txt"]:

    with open(file, "r", encoding="utf-8") as f:

        for line in f:

            text, emotion = line.strip().split(";")

            data.append([
                text,
                emotion
            ])

df = pd.DataFrame(
    data,
    columns=[
        "text",
        "emotion"
    ]
)

df.to_csv(
    "emotion_dataset.csv",
    index=False
)

print("✅ Dataset Created Successfully")
print("Rows:", len(df))
print(df.head())