from utils.entropy import entropy


def child_entropy_cat(X, y):
    possible_values = set(X)
    avg_entropy = 0

    for value in possible_values:
        partition_y = [label for (instance, label) in zip(X, y) if instance == value]
        avg_entropy += entropy(partition_y) * len(partition_y) / len(y)

    return avg_entropy
