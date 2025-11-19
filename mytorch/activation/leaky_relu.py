import numpy as np
from mytorch import Tensor, Dependency

def leaky_relu(x: Tensor, negative_slope: float = 0.01) -> Tensor:
    "Leaky ReLU activation"
    data = np.where(x.data > 0, x.data, negative_slope * x.data)
    req_grad = x.requires_grad

    if req_grad:
        def grad_fn(grad):
            mask = np.where(x.data > 0, 1.0, negative_slope)
            return grad * mask

        depends_on = [Dependency(x, grad_fn)]
    else:
        depends_on = []

    return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)