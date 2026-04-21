import numpy as np
from utils.decision_tree import DecisionTree
from utils.majority import majority


class RandomForest:
    def __init__(self, n_trees):
        self.n_trees = n_trees
        self.trees = []

    def fit(self, X, y):
        for _ in range(self.n_trees):
            indices = np.random.choice(len(X), size=len(X), replace=True)
            X_bootstrap = [X[i] for i in indices]
            y_bootstrap = [y[i] for i in indices]

            tree = DecisionTree()
            tree.fit(X_bootstrap, y_bootstrap, randomize_feature=True)
            self.trees.append(tree)

    def predict(self, x):
        votes = [tree.predict(x) for tree in self.trees]
        return majority(votes)
