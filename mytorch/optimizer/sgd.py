from .optimizer import Optimizer


class SGD(Optimizer):
    """Stochastic Gradient Descent optimizer."""

    def __init__(self, parameters, lr: float = 0.01):
        # Call base class init in case it does internal bookkeeping
        super().__init__(parameters)
        # Keep our own reference to the parameter list
        self.parameters = list(parameters)
        self.lr = lr

    def zero_grad(self):
        """Set gradients of all parameters to zero."""
        for p in self.parameters:
            p.zero_grad()

    def step(self):
        """Perform one SGD update step."""
        for p in self.parameters:
            if p.grad is None:
                continue
            p.data = p.data - self.lr * p.grad.data