import random
from utils.child_entropy_num import child_entropy_num
from utils.entropy import entropy
from utils.majority import majority
from utils.is_number import is_number
from typing import TypedDict
from utils.child_entropy_cat import child_entropy_cat


class TreeChild(TypedDict):
    condition: str
    attribute_value: str | float | None
    tree: Tree


class Tree:
    label: str | None
    attr_id: int | None
    children: list[TreeChild]

    def __init__(
        self,
        label: str | None = None,
        attr_id: int | None = None,
    ):
        self.label = label
        self.attr_id = attr_id
        self.children = []


class DecisionTree:
    def __init__(self):
        self.attribute_ids = []
        self.value = None

    def fit(self, X, y, randomize_feature=False) -> None:
        if len(X) == 0 or len(y) == 0:
            return

        self.attribute_ids = list(range(len(X[0])))
        self.value = self.get_decision_tree(X, y, randomize_feature)

    def get_decision_tree(self, X, y, randomize_feature=False) -> Tree:
        if len(set(y)) == 1:
            return Tree(label=y[0])

        parent_entropy = entropy(y)
        max_info_gain = 0
        best_attribute_id = 0
        best_attribute_threshold = None

        attribute_ids = (
            self.attribute_ids
            if not randomize_feature
            else random.sample(
                self.attribute_ids, k=int(len(self.attribute_ids) ** 0.5)
            )
        )

        for attribute_id in attribute_ids:
            col = [instance[attribute_id] for instance in X]
            threshold = None

            if is_number(col[0]):
                child_entropy, threshold = child_entropy_num(col, y)
                avg_entropy = child_entropy
            else:
                avg_entropy = child_entropy_cat(col, y)

            info_gain = parent_entropy - avg_entropy

            if info_gain > max_info_gain:
                max_info_gain = info_gain
                best_attribute_id = attribute_id
                best_attribute_threshold = threshold

        if max_info_gain == 0:
            return Tree(label=majority(y))

        node = Tree(attr_id=best_attribute_id)

        if is_number(X[0][best_attribute_id]) and best_attribute_threshold is not None:
            partition_left = [
                (instance, label)
                for instance, label in zip(X, y)
                if instance[best_attribute_id] <= best_attribute_threshold
            ]
            partition_right = [
                (instance, label)
                for instance, label in zip(X, y)
                if instance[best_attribute_id] > best_attribute_threshold
            ]

            child_node_left = self.get_decision_tree(
                [instance for instance, _ in partition_left],
                [label for _, label in partition_left],
                randomize_feature,
            )
            node.children.append(
                TreeChild(
                    condition="<=",
                    attribute_value=best_attribute_threshold,
                    tree=child_node_left,
                )
            )

            child_node_right = self.get_decision_tree(
                [instance for instance, _ in partition_right],
                [label for _, label in partition_right],
                randomize_feature,
            )
            node.children.append(
                TreeChild(
                    condition=">",
                    attribute_value=best_attribute_threshold,
                    tree=child_node_right,
                )
            )

            return node

        possible_values = set(instance[best_attribute_id] for instance in X)

        for value in possible_values:
            partition = [
                (instance, label)
                for instance, label in zip(X, y)
                if instance[best_attribute_id] == value
            ]

            child_node = self.get_decision_tree(
                [instance for instance, _ in partition],
                [label for _, label in partition],
                randomize_feature,
            )

            node.children.append(
                TreeChild(
                    condition="=",
                    attribute_value=value,
                    tree=child_node,
                )
            )

        node.children.append(
            TreeChild(
                condition="any",
                attribute_value=None,
                tree=Tree(label=majority(y)),
            )
        )

        return node

    def predict(self, new_instance) -> str:
        def predict_helper(tree: Tree, new_instance: list) -> str:
            if tree.label is not None:
                return tree.label

            if tree.attr_id is None:
                print("Error: Reached a non-leaf node without an attribute ID.")
                return "Error"

            value = new_instance[tree.attr_id]

            for child in tree.children:
                if (
                    (child["condition"] == "<=" and value <= child["attribute_value"])
                    or (child["condition"] == ">" and value > child["attribute_value"])
                    or (child["condition"] == "=" and value == child["attribute_value"])
                    or child["condition"] == "any"
                ):
                    return predict_helper(child["tree"], new_instance)

            print("Error: No matching child node found for the given instance.")
            return "Error: No matching child node found."

        if self.value is None:
            print("Error: The decision tree has not been trained yet.")
            return "Error: Tree not trained."
        
        return predict_helper(self.value, new_instance)
