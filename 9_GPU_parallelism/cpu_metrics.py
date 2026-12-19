import numpy as np


def mean_abs(a, b):
    difference = a - b
    absolute = np.abs(difference)
    return np.sum(absolute) / a.dtype.type(a.size)


def max_abs(a, b):
    difference = a - b
    return np.max(np.abs(difference))


def relative(a, b):
    difference = a - b
    numerator = np.sqrt(np.sum(np.square(difference)))
    denominator = np.sqrt(np.sum(np.square(a)))
    return numerator / denominator