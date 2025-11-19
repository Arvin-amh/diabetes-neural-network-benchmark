import numpy as np


def _compute_fans(shape):
    """
    Utility function to compute fan_in and fan_out for a given weight shape.

    For:
      - Dense layers: shape = (fan_in, fan_out)
      - Conv layers:  shape = (out_channels, in_channels, kH, kW)
      - Vectors / biases: shape = (n,)
    """
    if len(shape) == 0:
        fan_in = fan_out = 1
    elif len(shape) == 1:
        fan_in = fan_out = shape[0]
    elif len(shape) == 2:
        fan_in, fan_out = shape
    else:
        # e.g. conv: (out_c, in_c, kH, kW, ...)
        receptive_field_size = int(np.prod(shape[2:])) if len(shape) > 2 else 1
        fan_in = shape[1] * receptive_field_size
        fan_out = shape[0] * receptive_field_size
    return fan_in, fan_out


def xavier_initializer(shape):
    "Xavier (Glorot) normal initializer."
    fan_in, fan_out = _compute_fans(shape)
    # std for Xavier normal
    std = np.sqrt(2.0 / float(fan_in + fan_out)) if (fan_in + fan_out) > 0 else 0.0
    return np.random.normal(loc=0.0, scale=std, size=shape).astype(np.float64)


def he_initializer(shape):
    "He (Kaiming) normal initializer."
    fan_in, _ = _compute_fans(shape)
    std = np.sqrt(2.0 / float(fan_in)) if fan_in > 0 else 0.0
    return np.random.normal(loc=0.0, scale=std, size=shape).astype(np.float64)


def random_normal_initializer(shape, mean=0.0, stddev=0.05):
    "Random normal initializer with given mean and stddev."
    return np.random.normal(loc=mean, scale=stddev, size=shape).astype(np.float64)


def zero_initializer(shape):
    "All zeros initializer."
    return np.zeros(shape, dtype=np.float64)


def one_initializer(shape):
    return np.ones(shape, dtype=np.float64)


def initializer(shape, mode="xavier"):
    if mode == "xavier":
        return xavier_initializer(shape)
    elif mode == "he":
        return he_initializer(shape)
    elif mode == "random_normal":
        return random_normal_initializer(shape)
    elif mode == "zero":
        return zero_initializer(shape)
    elif mode == "one":
        return one_initializer(shape)
    else:
        raise NotImplementedError("Not implemented initializer method")
