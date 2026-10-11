"""
This script covers task 1, 2, and 3 for Text Mining Assignment 1:
1. Loads all 20 categories from the 20 newsgroups dataset.
2. Compares three sklearn classifiers, including Logistic Regression.
3. Compares three feature types: counts, term frequency, and tf-idf.
"""
#%%
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import datetime
from time import perf_counter

from sklearn.base import clone
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import csv

#%%
#------------------------------- begin ----------------------------------
@dataclass(frozen=True)
class ExperimentResult:
    feature_type: str
    classifier: str
    precision_macro: float
    recall_macro: float
    f1_macro: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    runtime_seconds: float


#------------------------------- Task 1 begin ----------------------------------
# Load the train/test split for all 20 newsgroups categories.
def load_data():
    train_data = fetch_20newsgroups(
        subset="train",
        shuffle=True,
        random_state=42,
    )
    test_data = fetch_20newsgroups(
        subset="test",
        shuffle=True,
        random_state=42,
    )
    return train_data, test_data

#------------------------------- Task 2 begin ----------------------------------
# Return the three classifiers required by Task 2.
def build_classifiers():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVC": LinearSVC(random_state=42, max_iter=10000), #increased to 10000 to aviod warning
    }

#------------------------------- Task 3 begin ----------------------------------
# Return the three feature representations required by Task 3.
def build_feature_extractors():
    return {
        "counts": CountVectorizer(),
        "tf": TfidfVectorizer(use_idf=False),
        "tf-idf": TfidfVectorizer(),
    }




#------------------------------- Tasks 2 and 3 ----------------------------------
# Fit one vectorizer/classifier pipeline and return precision, recall, and F1.
def evaluate_model(feature_name, vectorizer, classifier_name, classifier, train_data, test_data):
    pipeline = Pipeline(
        [
            ("vectorizer", clone(vectorizer)),
            ("classifier", clone(classifier)),
        ]
    )

    start_time = perf_counter()
    pipeline.fit(train_data.data, train_data.target)
    predictions = pipeline.predict(test_data.data)
    runtime = perf_counter() - start_time

    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        test_data.target,
        predictions,
        average="macro",
        zero_division=0,
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        test_data.target,
        predictions,
        average="weighted",
        zero_division=0,
    )

    return ExperimentResult(
        feature_type=feature_name,
        classifier=classifier_name,
        precision_macro=precision_macro,
        recall_macro=recall_macro,
        f1_macro=f1_macro,
        precision_weighted=precision_weighted,
        recall_weighted=recall_weighted,
        f1_weighted=f1_weighted,
        runtime_seconds=runtime,
    )

# Print out results for the report and/or save them as csv. sort is applied before both (None keeps the given order).
def output_results_table(results, sort=None, output=["print"]):
    headers = [
        "Feature",
        "Classifier",
        "Precision (macro)",
        "Recall (macro)",
        "F1 (macro)",
        "Precision (weighted)",
        "Recall (weighted)",
        "F1 (weighted)",
        "Time (s)",
    ]
    rows = [
        [
            result.feature_type,
            result.classifier,
            f"{result.precision_macro:.3f}",
            f"{result.recall_macro:.3f}",
            f"{result.f1_macro:.3f}",
            f"{result.precision_weighted:.3f}",
            f"{result.recall_weighted:.3f}",
            f"{result.f1_weighted:.3f}",
            f"{result.runtime_seconds:.2f}",
        ]
        for result in results
    ]

    column_widths = [
        max(len(str(row[index])) for row in [headers] + rows)
        for index in range(len(headers))
    ]


    # sort example: [("Classifier", "asc"), ("Precision (macro)", "desc")]; without second part, it means "asc".
    # Sort by the last key first. The first key ends up with the highest priority eventually.
    for item in reversed(sort or []):
        column, direction = (item, "asc") if isinstance(item, str) else item
        col = headers.index(column)
        # Numbers are compared as numbers, so ex: "20.50" doesn't come before "9.50" like it would as text.
        rows = sorted(rows, key=lambda row: float(row[col]) if row[col].replace(".", "", 1).isdigit() else row[col],
                      reverse=direction == "desc")

    def format_row(rows):
        return "\n".join(
            " | ".join(str(value).ljust(column_widths[index]) for index, value in enumerate(row))
            for row in rows
        )

    separator = "-+-".join("-" * width for width in column_widths)

    if "print" in output:
        print(format_row([headers]))
        print(separator)
        print(format_row(rows))

    if "csv" in output:
        os.makedirs("saved_data_sheets", exist_ok=True)
        path = os.path.join("saved_data_sheets", f"results_{datetime.now():%y%m%d_%H%M}.csv")
        with open(path, "w", newline="") as file:
            csv.writer(file).writerows([headers] + rows)
        print(f"Saved {path}")



def main():
    #------------------------------- Task 1 begin ----------------------------------
    train_data, test_data = load_data()
    print(f"Training documents: {len(train_data.data)}")
    print(f"Test documents: {len(test_data.data)}")
    print(f"Categories: {len(train_data.target_names)}")
    print()


    #------------------------------- Task 2 begin ----------------------------------
    classifiers = build_classifiers()

    #------------------------------- Tasks 2 and 3 begin ----------------------------------
    feature_extractors = build_feature_extractors()

    results = []
    for feature_name, vectorizer in feature_extractors.items():
        for classifier_name, classifier in classifiers.items():
            print(f"Running {classifier_name} with {feature_name} features...")
            result = evaluate_model(
                feature_name,
                vectorizer,
                classifier_name,
                classifier,
                train_data,
                test_data,
            )
            results.append(result)


    results = sorted(results, key=lambda result: result.f1_macro, reverse=True)

    
    print("\nTask 1-3 results, sorted by macro F1:")
    
    # Output the results
    # Print/Create CSV for the results
    output_results_table(results,sort=[("Classifier","asc"),("Feature","asc")], output=["print","csv"])  # Sort based on "Classifier" and "Feature" for a better look

       
    best_result = results[0]
    print(
        "\nBest combination for Task 4: "
        f"{best_result.classifier} with {best_result.feature_type} features "
        f"(macro F1 = {best_result.f1_macro:.3f})."
    )


if __name__ == "__main__":
    main()

# %%
