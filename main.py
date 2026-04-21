import csv
import os
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from utils.random_forest import RandomForest
from utils.plot_xy import plot_xy


def main():
    X = []
    y = []

    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, "wdbc.csv")

    with open(file_path, "r") as file:
        reader = csv.reader(file)
        _ = next(reader)

        for row in reader:
            if not row:
                continue

            X.append([float(val) for val in row[:-1]])
            y.append(row[-1])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    n_trees = [1, 5, 10, 20, 30, 40, 50]
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []

    for n in n_trees:
        k_accuracies = []
        k_precisions = []
        k_recalls = []
        k_f1_scores = []

        for train_index, test_index in skf.split(X, y):
            X_train = [X[i] for i in train_index]
            X_test = [X[i] for i in test_index]
            y_train = [y[i] for i in train_index]
            y_test = [y[i] for i in test_index]

            rf = RandomForest(n_trees=n)
            rf.fit(X_train, y_train)

            predictions = [rf.predict(x_i) for x_i in X_test]

            accuracy = accuracy_score(y_test, predictions)  # type: ignore
            precision = precision_score(
                y_test, predictions, average="binary", zero_division=0, pos_label="1"  # type: ignore
            )
            recall = recall_score(y_test, predictions, average="binary", zero_division=0, pos_label="1")  # type: ignore
            f1 = f1_score(y_test, predictions, average="binary", zero_division=0, pos_label="1")  # type: ignore

            k_accuracies.append(accuracy)
            k_precisions.append(precision)
            k_recalls.append(recall)
            k_f1_scores.append(f1)

        accuracies.append(sum(k_accuracies) / len(k_accuracies))
        precisions.append(sum(k_precisions) / len(k_precisions))
        recalls.append(sum(k_recalls) / len(k_recalls))
        f1_scores.append(sum(k_f1_scores) / len(k_f1_scores))

        print(
            f"Trees: {n}, Accuracy: {accuracies[-1]:.4f}, Precision: {precisions[-1]:.4f}, Recall: {recalls[-1]:.4f}, F1 Score: {f1_scores[-1]:.4f}"
        )

    plot_xy(
        n_trees,
        accuracies,
        title="Random Forest Accuracy vs Number of Trees",
        xlabel="Number of Trees",
        ylabel="Accuracy",
    )
    plot_xy(
        n_trees,
        precisions,
        title="Random Forest Precision vs Number of Trees",
        xlabel="Number of Trees",
        ylabel="Precision",
    )
    plot_xy(
        n_trees,
        recalls,
        title="Random Forest Recall vs Number of Trees",
        xlabel="Number of Trees",
        ylabel="Recall",
    )
    plot_xy(
        n_trees,
        f1_scores,
        title="Random Forest F1 Score vs Number of Trees",
        xlabel="Number of Trees",
        ylabel="F1 Score",
    )


if __name__ == "__main__":
    main()
