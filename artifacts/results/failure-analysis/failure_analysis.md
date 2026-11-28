# Failure analysis (100% training proportion)

The analysis uses 39,774 labelled recipes and the three official outer test folds. It reads the saved predictions and does not retrain models.

## Method-level results

| Method | Mean macro-F1 | Fold SD | Mean accuracy |
|---|---:|---:|---:|
| tfidf | 0.7048 | 0.0053 | 0.7820 |
| embedding | 0.6462 | 0.0135 | 0.7631 |
| probability_fusion | 0.7200 | 0.0040 | 0.7952 |
| feature_fusion | 0.7255 | 0.0089 | 0.8002 |

Exploratory paired group-bootstrap intervals versus TF-IDF:

- probability_fusion: difference 0.0152, 95% interval [0.0119, 0.0184] (2000 replicates).
- feature_fusion: difference 0.0207, 95% interval [0.0161, 0.0252] (2000 replicates).
These fusion contrasts are supplemental; the preregistered primary contrast is embedding minus TF-IDF.

## Error-category counts

| Category | Count |
|---|---:|
| feature_fusion_rescue | 519 |
| probability_fusion_rescue | 72 |
| embedding_only_rescue | 756 |
| tfidf_only_rescue | 856 |
| fusion_regression | 30 |
| all_methods_fail | 6,053 |

## Largest feature-fusion confusions

| True class | Predicted class | Count |
|---|---|---:|
| french | italian | 491 |
| italian | french | 302 |
| cajun_creole | southern_us | 258 |
| vietnamese | thai | 182 |
| greek | italian | 181 |
| french | southern_us | 175 |
| southern_us | cajun_creole | 175 |
| spanish | italian | 169 |
| british | southern_us | 162 |
| southern_us | italian | 154 |
| mexican | southern_us | 147 |
| italian | southern_us | 145 |

## Per-class macro-F1

The full machine-readable table is in `per_class_100.csv`; the table below reports the mean across outer folds.

| Class | TF-IDF | Embedding | Probability fusion | Feature fusion |
|---|---:|---:|---:|---:|
| brazilian | 0.612 | 0.393 | 0.611 | 0.629 |
| british | 0.460 | 0.346 | 0.484 | 0.494 |
| cajun_creole | 0.725 | 0.721 | 0.740 | 0.745 |
| chinese | 0.817 | 0.808 | 0.832 | 0.831 |
| filipino | 0.653 | 0.585 | 0.678 | 0.685 |
| french | 0.615 | 0.586 | 0.629 | 0.644 |
| greek | 0.750 | 0.713 | 0.754 | 0.766 |
| indian | 0.883 | 0.878 | 0.892 | 0.891 |
| irish | 0.548 | 0.427 | 0.570 | 0.569 |
| italian | 0.843 | 0.834 | 0.857 | 0.862 |
| jamaican | 0.768 | 0.655 | 0.786 | 0.804 |
| japanese | 0.744 | 0.735 | 0.761 | 0.768 |
| korean | 0.790 | 0.719 | 0.810 | 0.802 |
| mexican | 0.910 | 0.909 | 0.922 | 0.923 |
| moroccan | 0.795 | 0.759 | 0.818 | 0.808 |
| russian | 0.489 | 0.382 | 0.521 | 0.543 |
| southern_us | 0.745 | 0.720 | 0.757 | 0.771 |
| spanish | 0.536 | 0.456 | 0.567 | 0.569 |
| thai | 0.779 | 0.750 | 0.778 | 0.775 |
| vietnamese | 0.632 | 0.548 | 0.632 | 0.632 |

## Representative cases

See `representative_cases_100.csv` for compact examples and `error_cases_100.csv` for every test recipe with a category assignment.
