import cupy as cp


def mean_abs(a, b):
    difference = a - b
    absolute = cp.abs(difference)
    return cp.sum(absolute) / a.dtype.type(a.size)


def max_abs(a, b):
    difference = a - b
    absolute = cp.abs(difference)
    return cp.max(absolute)


def relative(a, b):
    difference = a - b
    squared_diff = cp.square(difference)
    squared_a = cp.square(a)
    numerator = cp.sqrt(cp.sum(squared_diff))
    denominator = cp.sqrt(cp.sum(squared_a))
    return numerator / denominator
