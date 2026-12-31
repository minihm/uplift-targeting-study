# Notebooks, in the order they were run

All outputs are kept. Each notebook reads from `data/`, which is not in the repository.

| Notebook | What it does | Data used |
|---|---|---|
| `01_experiment_check.ipynb` | Checks the randomized test and measures the overall effect of treatment | All rows; adjusted effects leave out the test set |
| `02_imbalance_check.ipynb` | Tests whether treated and control differ on the features, which led to the adjusted measure | Train and validation for the models and stop rules; the balance table uses all rows |
| `03_train_models.ipynb` | Trains the T-learner and the likelihood model, scores validation | Train, validation |
| `04_validation_evaluation.ipynb` | First validation results, before the plan was amended | Validation |
| `05_dr_learner.ipynb` | Fits the DR-learner challenger | Train |
| `06_validation_with_challenger.ipynb` | Full evaluation on validation, a rehearsal of the test run | Validation |
| `07_why_tlearner_falls_behind.ipynb` | Predicted and adjusted uplift by score decile | Validation |
| `08_test_evaluation.ipynb` | The rankings scored on the test set, once, at the tag `test-freeze` | Test |
