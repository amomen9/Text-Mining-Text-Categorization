# Text Categorization of Newsgroup Posts

This repository contains the text categorization code for the Text Mining course.

## Current Status

Tasks 1-3 are implemented in `Text_Categorization_TM_code.py`.

The script:

1. Loads the full 20 Newsgroups dataset with all 20 categories.
2. Compares three classifiers:
   - Logistic Regression
   - Multinomial Naive Bayes
   - Linear SVC
3. Compares three feature representations:
   - Counts
   - Term frequency, without idf
   - Tf-idf
4. Prints precision, recall, and F1 scores using both macro and weighted averages.
5. Prints the best classifier/feature combination to use for Task 4.

## How To Run Tasks 1-3

Run:

```bash
python Text_Categorization_TM_code.py
```

The script downloads the 20 Newsgroups data automatically through scikit-learn if it is not already cached locally.

Required Python packages:

- scikit-learn

## Task 1-3 Result Summary

The best result from Tasks 1-3 was:

```text
Linear SVC with tf-idf features
Macro F1: 0.846
Weighted F1: 0.852
```

This should be used as the starting point for Task 4.

## Message For Task 4

For Task 4, please continue with `LinearSVC` and `TfidfVectorizer`, because this was the best-performing combination from Tasks 1-3.

Suggested base setup:

```python
TfidfVectorizer()
LinearSVC(random_state=42, max_iter=10000)
```

Please experiment with the following `TfidfVectorizer` parameters:

- `lowercase`: compare `True` and `False`
- `stop_words`: compare `None` and `"english"`
- `analyzer` with `ngram_range`: try several word/character n-gram settings
- `max_features`: try several values, such as `5000`, `10000`, `20000`, and `None`

For each setting, store or print precision, recall, and F1 scores so the results can be added to the report.

## Report Notes

For the report, Tasks 1-3 can be described as a comparison of three classifiers and three feature weighting methods on the full 20-category version of the 20 Newsgroups dataset.

The main finding is that tf-idf features worked best overall, and Linear SVC gave the highest macro F1 score among the tested classifiers.
