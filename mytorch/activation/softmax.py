import numpy as np
from mytorch import Tensor, Dependency

def softmax(x: Tensor, axis: int = -1) -> Tensor:
    "Row-wise softmax along given axis (default: last axis)"
    shifted = x.data - np.max(x.data, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    data = exps / np.sum(exps, axis=axis, keepdims=True)
    req_grad = x.requires_grad

    if req_grad:
        def grad_fn(grad):
            y = data
            dot = (grad * y).sum(axis=axis, keepdims=True)
            return y * (grad - dot)

        depends_on = [Dependency(x, grad_fn)]
    else:
        depends_on = []

    return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)