import pandas as pd
import numpy as np
import re
import unicodedata
from sklearn.model_selection import train_test_split

def load_data(path):
    data = pd.read_csv(path)
    return data[["comment", "toxic"]]

def clean_text(text):
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text

def preprocess_data(data):
    data = data.dropna(subset=["comment", "toxic"])
    data = data[data["toxic"].isin([0, 1])]
    data["comment"] = data["comment"].apply(clean_text)
    data = data[data["comment"] != ""]
    label_counts = data.groupby("comment")["toxic"].transform("nunique")
    data = data[label_counts == 1]
    data = data.drop_duplicates(subset=["comment"])
    data["toxic"] = data["toxic"].astype(int)
    return data.reset_index(drop=True)

def split_data(data):
    X = data["comment"].to_numpy()
    y = data["toxic"].to_numpy()
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split( X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    return X_train, X_val, X_test, y_train, y_val, y_test