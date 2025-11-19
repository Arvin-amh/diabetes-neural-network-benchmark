import numpy as np
from mytorch import Tensor

def MeanSquaredError(y_pred: Tensor, y_true: Tensor) -> Tensor:
    """
    Mean Squared Error:
        MSE = mean( (y_pred - y_true)^2 )
    """
    diff = y_pred - y_true      # Tensor
    sq = diff * diff            # (y_pred - y_true)^2
    n = diff.data.size
    return sq.sum() * (1.0 / n)