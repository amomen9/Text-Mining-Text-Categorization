"""
Plotting functions for text categorization in the Text Mining course.
The plots follow the scikit-learn example "Classification of text documents using sparse features":
https://scikit-learn.org/stable/auto_examples/text/plot_document_classification_20newsgroups.html
"""
#%%
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.text import Text

from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ConfusionMatrixDisplay


# Save the figure in plots/ with a static name, a new run overwrites the old file
def save_plot(fig, file_name):
    os.makedirs("plots", exist_ok=True)
    path = os.path.join("plots", file_name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved {path}")


#------------------------------- Tasks 1-3 ----------------------------------
# Refit the worst and best combinations, the plots need their predictions and coefficients
def fit_worst_and_best(results, feature_extractors, classifiers, train_data, test_data):
    worst_result = min(results, key=lambda result: result.f1_macro)
    best_result = max(results, key=lambda result: result.f1_macro)

    worst_and_best = []
    for label, result in (("Worst", worst_result), ("Best", best_result)):
        vectorizer = clone(feature_extractors[result.feature_type])
        clf = clone(classifiers[result.classifier])

        X_train = vectorizer.fit_transform(train_data.data)
        X_test = vectorizer.transform(test_data.data)
        clf.fit(X_train, train_data.target)
        pred = clf.predict(X_test)
        feature_names = vectorizer.get_feature_names_out()

        worst_and_best.append((label, result, clf, pred, X_train, feature_names))
    return worst_and_best


# Confusion matrices of the worst and best results, side by side
def plot_confusion_matrices(worst_and_best, y_test, target_names, task):
    fig, axes = plt.subplots(1, 2, figsize=(26, 11), layout="constrained")
    for ax, (label, result, clf, pred, X_train, feature_names) in zip(axes, worst_and_best):
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, ax=ax, xticks_rotation="vertical"
        )
        ax.xaxis.set_ticklabels(target_names)
        ax.yaxis.set_ticklabels(target_names)
        _ = ax.set_title(
            f"{label}: Confusion Matrix for {clf.__class__.__name__}\n"
            f"on {result.feature_type} features (macro F1 = {result.f1_macro:.3f})"
        )
    fig.suptitle(f"Task {task}: worst vs best result", fontsize=16)
    save_plot(fig, f"confusion_matrices_task{task}.png")
    return fig


def plot_feature_effects(clf, X_train, feature_names, target_names, ax):
    # MultinomialNB has no coef_. Its log probabilities minus their mean over the classes play the same role
    if hasattr(clf, "coef_"):
        coef = clf.coef_
    else:
        coef = clf.feature_log_prob_ - clf.feature_log_prob_.mean(axis=0)

    # learned coefficients weighted by frequency of appearance
    average_feature_effects = coef * np.asarray(X_train.mean(axis=0)).ravel()

    # top 2 instead of top 5, 20 classes x 5 words would be too many bars
    for i, label in enumerate(target_names):
        top2 = np.argsort(average_feature_effects[i])[-2:][::-1]
        if i == 0:
            top = pd.DataFrame(feature_names[top2], columns=[label])
            top_indices = top2
        else:
            top[label] = feature_names[top2]
            top_indices = np.concatenate((top_indices, top2), axis=None)
    top_indices = np.unique(top_indices)
    predictive_words = feature_names[top_indices]

    # plot feature effects
    n_classes = len(target_names)
    bar_size = 0.25
    padding = 1.5
    y_locs = np.arange(len(top_indices)) * (n_classes * bar_size + padding)

    for i, label in enumerate(target_names):
        ax.barh(
            y_locs + (i - n_classes / 2) * bar_size,
            average_feature_effects[i, top_indices],
            height=bar_size,
            label=label,
            color=plt.cm.tab20(i),  # default color cycle has only 10 colors
        )
    ax.set(
        yticks=y_locs,
        yticklabels=predictive_words,
        ylim=[
            0 - (n_classes / 2 + 1) * bar_size,
            y_locs[-1] + (n_classes / 2 + 1) * bar_size,
        ],
    )
    ax.legend(loc="lower right", fontsize="small")

    # transposed, 20 columns do not fit in one line
    print("top 2 keywords per class:")
    print(top.T)

    return ax


# Average feature effects of the worst and best results, side by side
def plot_feature_effects_side_by_side(worst_and_best, target_names, task):
    fig, axes = plt.subplots(1, 2, figsize=(22, 30), layout="constrained")
    for ax, (label, result, clf, pred, X_train, feature_names) in zip(axes, worst_and_best):
        print(f"\n{label} result ({result.classifier} with {result.feature_type} features):")
        _ = plot_feature_effects(clf, X_train, feature_names, target_names, ax).set_title(
            f"{label}: Average feature effect for {clf.__class__.__name__}\n"
            f"on {result.feature_type} features (macro F1 = {result.f1_macro:.3f})"
        )
    fig.suptitle(f"Task {task}: worst vs best result", fontsize=16)
    save_plot(fig, f"feature_effects_task{task}.png")
    return fig


#------------------------------- Tasks 1-3 and 4 ----------------------------------
# Task 4 names look like "analyzer=word, ngram_range=(1, 1)". True if every value in it is TfidfVectorizer's default
def is_default_setting(name):
    defaults = TfidfVectorizer().get_params()
    pairs = [pair.split("=", 1) for pair in re.split(r", (?=\w+=)", name)]  # the comma inside (1, 1) is not a separator
    return all(len(pair) == 2 and pair[0] in defaults and str(defaults[pair[0]]) == pair[1] for pair in pairs)


# Score-time trade-off. results only keep the total time (vectorizing + training + test) per run
def plot_score_time_trade_off(results, task):
    # if all runs use the same classifier (task 4), the setting alone is a good enough name
    same_classifier = len({x.classifier for x in results}) == 1

    # identical results are the same model (task 4 default setting shows up 4 times). One point, named "Default"
    # instead of listing every studied parameter value
    merged = {}
    for x in results:
        if is_default_setting(x.feature_type):
            name = "Default"
        else:
            name = x.feature_type if same_classifier else f"{x.classifier} ({x.feature_type})"
        key = (x.classifier, x.f1_macro, x.precision_macro, x.recall_macro)
        if key in merged:
            if name not in merged[key][0].split("\n"):
                merged[key] = (merged[key][0] + "\n" + name, x.f1_macro, merged[key][2])
        else:
            merged[key] = (name, x.f1_macro, x.runtime_seconds)
    results = list(merged.values())
    results = [[x[i] for x in results] for i in range(3)]

    clf_names, score, total_time = results
    total_time = np.array(total_time)

    fig, ax1 = plt.subplots(figsize=(10, 8), layout="constrained")
    ax1.scatter(score, total_time, s=60)
    ax1.set(
        title=f"Task {task}: Score-time trade-off",
        yscale="log",
        xlabel="test F1 (macro)",
        ylabel="training + test time (s)",
        ymargin=0.15,  # room for the labels of the lowest points
    )

    texts = []
    for i, txt in enumerate(clf_names):
        texts.append(
            ax1.annotate(
                txt,
                (score[i], total_time[i]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                arrowprops=dict(arrowstyle="-", color="gray", lw=0.5),
            )
        )

    # labels of close points overlap. Move them down/up (-3, +3, -6, +6, ... points) until they don't
    # Text.get_window_extent is the text box only, annotation's own one also covers the line to the point
    fig.canvas.draw()
    placed = []
    for text in sorted(texts, key=lambda text: text.xy[1], reverse=True):
        step = 0
        while step < 200 and any(Text.get_window_extent(text).overlaps(other) for other in placed):
            step += 1
            text.xyann = (6, 3 * ((step + 1) // 2) * (-1 if step % 2 else 1))
        placed.append(Text.get_window_extent(text))
    save_plot(fig, f"score_time_trade_off_task{task}.png")
    return fig
