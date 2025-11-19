import numpy as np
from mytorch import Tensor

def CategoricalCrossEntropy(y_pred: Tensor, y_true: Tensor, eps: float = 1e-12) -> Tensor:
    """
    Cross Entropy for one-hot labels:
        CE = - 1/N * sum_i sum_c y_true[i,c] * log( y_pred[i,c] )
    y_pred: probabilities (after softmax), shape (N, C)
    y_true: one-hot labels, shape (N, C)
    """
    #log(0)
    safe_pred = y_pred + Tensor(eps)

    # log
    log_probs = safe_pred.log(base=np.e)

    batch_size = y_true.data.shape[0]
    loss = -(y_true * log_probs).sum() / Tensor(float(batch_size))
    return loss