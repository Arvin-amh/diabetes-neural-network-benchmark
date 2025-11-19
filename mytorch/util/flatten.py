import numpy as np
from mytorch import Tensor, Dependency

def flatten(x: Tensor) -> Tensor:
    """
    Flattens an n-dimensional tensor into a 1D tensor.

    Uses numpy's flatten and defines an appropriate grad_fn so that during
    backpropagation the gradient is reshaped back to the original shape.
    """
    # forward: store original shape for use in backward
    orig_shape = x.data.shape
    data = x.data.flatten()
    req_grad = x.requires_grad

    if req_grad:
        def grad_fn(grad: np.ndarray) -> np.ndarray:
            # reshape gradient back to original input shape
            return grad.reshape(orig_shape)

        depends_on = [Dependency(x, grad_fn)]
    else:
        depends_on = []

    return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)
