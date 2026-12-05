import pandas as pd

def load_data():
    data = pd.read_csv(
        "/Users/arina/Desktop/university/ФОСИИ/russian_comments_from_2ch_pikabu.csv",
        sep=",",
        engine="python"
    )
    return data

import matplotlib.pyplot as plt
from data_preprocessing import load_data


class Visualizer:
    def __init__(self, data):
        self.data = data.copy()
        self.data["length"] = (
            self.data["comment"].fillna("").str.split().str.len()
        )

    def class_distribution(self):
        counts = self.data["toxic"].value_counts().sort_index()

        plt.figure(figsize=(7, 5))
        plt.bar(counts.index.astype(str), counts.values)
        plt.xlabel("Class")
        plt.ylabel("Number of comments")
        plt.title("Class Distribution")
        plt.show()

    def comment_length(self):
        plt.figure(figsize=(9, 5))
        plt.hist(self.data["length"], bins=50)
        plt.xlabel("Number of words")
        plt.ylabel("Number of comments")
        plt.title("Comment Length Distribution")
        plt.show()

    def length_by_class(self):
        non_toxic = self.data[self.data["toxic"] == 0]["length"]
        toxic = self.data[self.data["toxic"] == 1]["length"]

        plt.figure(figsize=(7, 5))
        plt.boxplot([non_toxic, toxic])
        plt.xticks([1, 2], ["Non-toxic", "Toxic"])
        plt.ylabel("Number of words")
        plt.title("Comment Length by Class")
        plt.show()


if __name__ == "__main__":
    data = load_data()

    visualizer = Visualizer(data)
    visualizer.class_distribution()
    visualizer.comment_length()
    visualizer.length_by_class()

