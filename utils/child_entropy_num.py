from utils.entropy import entropy


def child_entropy_num(X: list[float], y: list) -> tuple[float, float | None]:
    sorted_pair = sorted(zip(X, y), key=lambda pair: pair[0])

    sorted_Y = [label for _, label in sorted_pair]

    min_avg_entropy = float("inf")
    opt_threshold = None

    for i in range(1, len(sorted_pair)):
        if sorted_pair[i][0] == sorted_pair[i - 1][0]:
            continue

        threshold = (sorted_pair[i][0] + sorted_pair[i - 1][0]) / 2

        partition_y_left = sorted_Y[:i]
        partition_y_right = sorted_Y[i:]

        avg_entropy = entropy(partition_y_left) * len(partition_y_left) / len(
            y
        ) + entropy(partition_y_right) * len(partition_y_right) / len(y)

        if avg_entropy < min_avg_entropy:
            min_avg_entropy = avg_entropy
            opt_threshold = threshold

    return (min_avg_entropy, opt_threshold)
