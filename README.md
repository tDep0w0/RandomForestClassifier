# Random Forest Classifier Evaluation on WDBC Dataset

This project contains a custom implementation of a Random Forest classifier built from scratch in Python. It evaluates the classifier's performance on the Wisconsin Diagnostic Breast Cancer (WDBC) dataset using Stratified K-Fold cross-validation. 

The project evaluates the model over different numbers of trees in the forest (1, 5, 10, 20, 30, 40, 50) and generates plots for several evaluation metrics: Accuracy, Precision, Recall, and F1 Score.

## Project Structure

- `main.py`: The entry point for the script. Loads the `wdbc.csv` dataset, partitions it using 5-fold Stratified K-Fold cross-validation, trains the `RandomForest` classifier, generates performance metrics, and plots the results.
- `wdbc.csv`: The provided Breast Cancer dataset (features and labels).
- `utils/`: The core logic for the decision tree and random forest implementation.
  - `random_forest.py`: `RandomForest` class definition.
  - `decision_tree.py`: `DecisionTree` class definition.
  - `entropy.py`, `child_entropy_cat.py`, `child_entropy_num.py`: Information gain and entropy calculation utilities.
  - `majority.py`: Utility to find the majority class in a leaf node.
  - `is_number.py`: Utility to check if values are numerical or categorical.
  - `plot_xy.py`: Utility wrapper using matplotlib to plot the results.


## Setup Instructions

### 1. Create a Virtual Environment

```bash
python -m venv venv
```

### 2. Activate the Virtual Environment

Activate the virtual environment:

**On macOS/Linux:**

```bash
source venv/bin/activate
```

**On Windows:**

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install scikit-learn matplotlib
```

### 4. Run the Model

```bash
python main.py
```

### What to expect:
1. The script will train and evaluate the custom `RandomForest` model with `n_trees = [1, 5, 10, 20, 30, 40, 50]`.
2. As it finishes evaluation for each configuration, it prints the average metrics (Accuracy, Precision, Recall, F1 Score) to the terminal.
3. At the end of the run, matplotlib windows will display the relationship between the number of trees and the different performance metrics. Close each window to proceed to the next plot.
