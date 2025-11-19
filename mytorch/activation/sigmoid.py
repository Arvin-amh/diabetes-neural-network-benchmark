import numpy as np
from mytorch import Tensor, Dependency

def sigmoid(x: Tensor) -> Tensor:
    "Sigmoid activation: 1 / (1 + exp(-x))"
    data = 1.0 / (1.0 + np.exp(-x.data))
    req_grad = x.requires_grad

    if req_grad:
        def grad_fn(grad):
            sig = data
            return grad * sig * (1.0 - sig)

        depends_on = [Dependency(x, grad_fn)]
    else:
        depends_on = []

    return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)