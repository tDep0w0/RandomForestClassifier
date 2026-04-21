import numbers


def is_number(value):
    return isinstance(value, numbers.Number) and not isinstance(value, bool)
