from mytorch import Tensor
from mytorch.layer import Layer
from mytorch.util import initializer

import numpy as np


class Linear(Layer):
    def __init__(self, inputs: int, outputs: int, need_bias: bool = False, mode="xavier") -> None:
        self.inputs = inputs
        self.outputs = outputs
        self.need_bias = need_bias
        self.weight: Tensor = None
        self.bias: Tensor = None
        self.initialize_mode = mode

        self.initialize()

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass of fully-connected layer.

        Computes: y = x @ W + b (if bias is enabled).
        Assumes x has shape (batch_size, inputs) and weight has shape (inputs, outputs).
        """
        out = x @ self.weight
        if self.bias is not None:
            # bias is broadcast along the batch dimension
            out = out + self.bias
        return out

    def initialize(self):
        """Initialize weight and bias using the selected initializer mode.

        Weight is initialized with the function from `mytorch.util.initializer`
        whose name matches `self.initialize_mode` (e.g. "xavier"). If such a
        function is not found, a standard normal initialization is used.

        Bias is initialized to zeros when `need_bias` is True.
        """
        # determine weight initializer based on mode
        init_fn = getattr(initializer, self.initialize_mode, None)
        shape = (self.inputs, self.outputs)
        if callable(init_fn):
            w_data = init_fn(shape)
        else:
            # fallback: simple Gaussian initialization
            w_data = np.random.randn(*shape).astype(np.float32)

        self.weight = Tensor(
            data=w_data,
            requires_grad=True,
        )

        if self.need_bias:
            # try to use a dedicated zero initializer if it exists
            zero_fn = getattr(initializer, "zeros", None)
            if callable(zero_fn):
                b_data = zero_fn((self.outputs,))
            else:
                b_data = np.zeros(self.outputs, dtype=np.float32)

            self.bias = Tensor(
                data=b_data,
                requires_grad=True,
            )
        else:
            self.bias = None

    def zero_grad(self):
        """Set gradients of all parameters in this layer to zero."""
        if self.weight is not None:
            self.weight.zero_grad()
        if self.bias is not None:
            self.bias.zero_grad()

    def parameters(self):
        """Return a list of all trainable parameters (weight and optional bias)."""
        params = []
        if self.weight is not None:
            params.append(self.weight)
        if self.bias is not None:
            params.append(self.bias)
        return params

    def __str__(self) -> str:
        return "linear - total param: {} - in: {}, out: {}".format(self.inputs * self.outputs, self.inputs,
                                                                   self.outputs)
