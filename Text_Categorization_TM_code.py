"""
This script covers tasks 1 to 4 of text categorization for the Text Mining course:
1. Loads all 20 categories from the 20 newsgroups dataset.
2. Compares three sklearn classifiers, including Logistic Regression.
3. Compares three feature types: counts, term frequency, and tf-idf.
4. Tries different TfidfVectorizer settings (lowercase, stop_words, analyzer with ngram_range, max_features) with the best classifier and feature type.
The plots need drawing_functions.py in the same folder.
"""
#%%
import os
from dataclasses import dataclass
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

import matplotlib.pyplot as plt

from drawing_functions import (
    fit_worst_and_best,
    plot_confusion_matrices,
    plot_feature_effects_side_by_side,
    plot_score_time_trade_off,
)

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
def load_data(remove=()):
    train_data = fetch_20newsgroups(
        subset="train",
        shuffle=True,
        random_state=42,
        remove=remove
    )
    test_data = fetch_20newsgroups(
        subset="test",
        shuffle=True,
        random_state=42,
        remove=remove
    )
    return train_data, test_data

#------------------------------- Task 2 begin ----------------------------------
# Return the three classifiers required by Task 2.
def build_classifiers():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVC": LinearSVC(random_state=42, max_iter=50000), #increased to 10000 to aviod warning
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

#------------------------------- Task 3 begin ----------------------------------
# Return the three feature representations requird by Task 3.
def build_feature_extractors():
    return {
        "counts": CountVectorizer(),
        "tf": TfidfVectorizer(use_idf=False),
        "tf-idf": TfidfVectorizer(),
    }




# Print out results for the report and/or save them as csv. sort is applied before both (None keeps the given order).
def output_results_table(results, sort=None, output=["print"], task=None):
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
    # Sort by the last key first. Reverse order sorting so that the earlier keys would have a higher priority
    for item in reversed(sort or []):
        column, direction = (item, "asc") if isinstance(item, str) else item
        col = headers.index(column)
        # Numberical orders for numbers as strings are implemented:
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
        path = os.path.join("saved_data_sheets", f"results_{task}.csv")
        with open(path, "w", newline="") as file:
            csv.writer(file).writerows([headers] + rows)
        print(f"\n------------------------------------------------\nSaved {path} for Task {task}\n------------------------------------------------")
        
        

#------------------------------- Task 4 begin ----------------------------------
# Change one TfidfVectorizer parameters one at a time (others defaults).
def tfidf_vectorizer_parameter_study(params, classifier_name, train_data, test_data):
    classifier = build_classifiers()[classifier_name]

    # for analyzer_ngram_range
    combined_keys = {"analyzer_ngram_range": ("analyzer", "ngram_range")}

    results = []
    for param_name, values in params.items():
        print(f"\nTask 4: comparing {param_name} values...")
        for value in values:
            if param_name in combined_keys:
                kwargs = dict(zip(combined_keys[param_name], value))
            else:
                kwargs = {param_name: value}

            # "English" (capitalized) raises an error! So we used "english"
            if isinstance(kwargs.get("stop_words"), str):
                kwargs["stop_words"] = kwargs["stop_words"].lower()

            setting = ", ".join(f"{key}={val}" for key, val in kwargs.items())
            print(f"Running {classifier_name} with tf-idf ({setting})...")
            tfidf = TfidfVectorizer(**kwargs)
            results.append(
                evaluate_model(setting, tfidf, classifier_name, classifier, train_data, test_data)
            )

    # keep the given order so each parameter's values stay next to it
    print("\nTask 4 results (one parameter changed at a time, rest at default):")
    
    return results


def main():
    #------------------------------- Task 1 begin ----------------------------------
    train_data, test_data = load_data(remove=("headers", "footers", "quotes"))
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
    output_results_table(results,sort=[("Classifier","asc"),("Feature","asc")], output=["print","csv"], task="1-3")  # Sort based on "Classifier" and "Feature" for a better look

       
    best_result = results[0]
    print(
        "\nBest combination for Task 4: "
        f"{best_result.classifier} with {best_result.feature_type} features "
        f"(macro F1 = {best_result.f1_macro:.3f})."
    )

    # Plots for tasks 1-3: worst vs best side by side, then the scatter plot
    worst_and_best = fit_worst_and_best(results, feature_extractors, classifiers, train_data, test_data)
    plot_confusion_matrices(worst_and_best, test_data.target, train_data.target_names, task="1-3")
    plot_feature_effects_side_by_side(worst_and_best, train_data.target_names, task="1-3")
    plot_score_time_trade_off(results, task="1-3")

    #------------------------------- Tasks 4 begin ----------------------------------
    analyzer_ngram_range =[
        ('word', (1, 1)),
        ('word', (1, 2)),
        ('word', (2, 2)),
        ('char', (2, 4)),
        ('char_wb', (2, 4))
    ]
    parameter_study_values = {
        "lowercase":[True,False],
        "stop_words":["English",None],
        "analyzer_ngram_range":analyzer_ngram_range,
        "max_features":[1000,5000,10000,50000,None]
    }
    
    task4_results=tfidf_vectorizer_parameter_study(
        parameter_study_values,
        classifier_name=best_result.classifier,
        test_data=test_data,
        train_data=train_data
    )
    
    output_results_table(task4_results, output=["print", "csv"], task="4")

    # Best results report for the task 4:
    # Best value of each parameter.
    print("\nBest value for each parameter in Task 4:")
    start = 0
    for param_name, values in parameter_study_values.items():
        group = task4_results[start:start + len(values)]
        start += len(values)
        best_in_group = max(group, key=lambda result: result.f1_macro)
        print(f"  {param_name}: {best_in_group.feature_type} (macro F1 = {best_in_group.f1_macro:.3f})")

    best_task4_result = max(task4_results, key=lambda result: result.f1_macro)
    print(
        "\nBest TfidfVectorizer setting in Task 4: "
        f"{best_task4_result.feature_type} with {best_task4_result.classifier} "
        f"(macro F1 = {best_task4_result.f1_macro:.3f}, Task 1-3 default tf-idf was {best_result.f1_macro:.3f})."
    )

    # Plot for task 4
    plot_score_time_trade_off(task4_results, task="4")

    plt.show()

if __name__ == "__main__":
    main()

# %%
