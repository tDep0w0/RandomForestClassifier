def majority(l: list):
    occurence = {}
    for item in l:
        occurence[item] = occurence.get(item, 0) + 1

    result = None
    max_value = 0

    for key, value in occurence.items():
        if value > max_value:
            max_value = value
            result = key

    return result


if __name__ == "__main__":
    print(majority(["abc", "b", "c", "b"]))
