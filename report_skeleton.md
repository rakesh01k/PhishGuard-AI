# PhishGuard AI: Phishing URL Detection — Report Skeleton

> Replace every bracketed prompt with evidence from your own dataset and model run. Do not copy metrics from examples or report results before training.

## Title
[Institution, course CSE305, author, guide, date]

## Abstract
[Problem, URL-only method, actual dataset and held-out findings, key limitation]

## Problem Statement
[Threat context, project scope, binary prediction target]

## Objectives
[Measurable objectives and acceptance criteria]

## Domain Context
[Phishing URLs, users and organizational workflow]

## Dataset
[Citation, acquisition date/version, license, source, raw columns, class counts]

## Feature Description
[List the features implemented in `phishguard/features.py` and rationale]

## Data Quality
[Missing values, invalid labels, duplicates, row counts before and after]

## EDA
[Insert generated plots and interpretations]

## Preprocessing
[Training-only imputation/scaling and pipeline diagram]

## Feature Engineering
[URL-only feature extraction and malformed URL handling]

## Feature Selection
[Kept/removed variables and selection rationale; no causal claims]

## ML Models
[Dummy, Logistic Regression, KNN, Decision Tree, Naive Bayes, Random Forest, boosters where available]

## Model Comparison
[Actual validation and held-out test comparison: accuracy, precision, recall, F1, ROC-AUC, PR-AUC]

## Cross-Validation
[Stratified folds, random seed, mean/spread, comparison to validation/test]

## Hyperparameter Tuning
[Search space, scoring, folds, selected parameters; confirm test remained untouched]

## Ensemble Learning
[Random Forest, available boosting models, voting and stacking results]

## Model Diversity
[Prediction disagreement matrix, error correlation, interpretation]

## Explainability
[Model-based and permutation importance; optional SHAP; correlation not causation]

## Error Analysis
[False-positive/negative examples, URL patterns, impact on conclusions]

## Final Model Selection
[Performance, generalization, interpretability, complexity, inference speed]

## Pipeline and Persistence
[Serialized pipeline, reload equality check, version and artifact handling]

## Backend
[FastAPI endpoints, validation, CORS, error behavior]

## Frontend
[Pages, user flow, loading/error/result states]

## Integration
[Browser-to-API request and response validation]

## Deployment
[Chosen backend/frontend platform, environment variables, artifact storage]

## Results
[Report only values produced by your actual run; identify the held-out test set]

## Limitations
[Bias, label noise, approximate domain parsing, concept drift, evasion, false positives]

## Future Improvements
[Public suffix support, temporal/external validation, monitoring, human feedback, drift-aware retraining]

## Conclusion
[Evidence-backed summary and practical boundary]

## References
[Dataset DOI, libraries, papers, and consulted sources]
