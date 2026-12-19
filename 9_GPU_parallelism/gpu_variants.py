import cupy as cp


# same metrics, written as one expression (no named intermediate arrays)

def mean_abs_inline(a, b):
    return cp.sum(cp.abs(a - b)) / a.dtype.type(a.size)


def max_abs_inline(a, b):
    return cp.max(cp.abs(a - b))


def relative_inline(a, b):
    return cp.sqrt(cp.sum(cp.square(a - b))) / cp.sqrt(cp.sum(cp.square(a)))


# same metrics with cp.fuse: the element-wise part runs as one kernel

@cp.fuse()
def absolute_difference(a, b):
    return cp.abs(a - b)


@cp.fuse()
def squared_difference(a, b):
    return cp.square(a - b)


def mean_abs_fused(a, b):
    return cp.sum(absolute_difference(a, b)) / a.dtype.type(a.size)


def max_abs_fused(a, b):
    return cp.max(absolute_difference(a, b))


def relative_fused(a, b):
    return cp.sqrt(cp.sum(squared_difference(a, b))) / cp.sqrt(cp.sum(cp.square(a)))
