from mytorch import Tensor, Dependency
from mytorch.layer import Layer
from mytorch.util import initializer

import numpy as np

class Conv2d(Layer):
    def __init__(self, in_channels, out_channels, kernel_size=(1, 1), stride=(1, 1), padding=(1, 1), need_bias: bool = False, mode="xavier") -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.need_bias = need_bias
        self.weight: Tensor = None
        self.bias: Tensor = None
        self.initialize_mode = mode

        self.initialize()

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass for 2D convolution.

        Assumes input shape is (N, C_in, H, W).
        Weight shape is (C_out, C_in, kH, kW).
        Applies zero-padding on H and W, then slides the kernel with given stride.
        """
        x_data = x.data
        if x_data.ndim != 4:
            raise ValueError(f"Conv2d expected input of shape (N, C_in, H, W), got {x_data.shape}")

        N, C_in, H, W = x_data.shape
        C_out = self.out_channels
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding

        # Weight and bias tensors
        w = self.weight
        b = self.bias

        # Pad input on spatial dimensions (H, W)
        if ph > 0 or pw > 0:
            padded = np.pad(x_data, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant")
        else:
            padded = x_data

        H_p, W_p = padded.shape[2], padded.shape[3]
        out_h = (H_p - kh) // sh + 1
        out_w = (W_p - kw) // sw + 1

        out_data = np.zeros((N, C_out, out_h, out_w), dtype=padded.dtype)

        # Forward convolution
        for n in range(N):
            for oc in range(C_out):
                for i in range(out_h):
                    hs = i * sh
                    for j in range(out_w):
                        ws = j * sw
                        window = padded[n, :, hs:hs + kh, ws:ws + kw]  # shape: (C_in, kh, kw)
                        out_data[n, oc, i, j] = np.sum(window * w.data[oc])
                        if b is not None:
                            out_data[n, oc, i, j] += b.data[oc]

        requires_grad = x.requires_grad or w.requires_grad or (b is not None and b.requires_grad)
        depends_on = []

        if requires_grad:
            # We capture everything needed for backward via closure
            def grad_x_fn(grad: np.ndarray) -> np.ndarray:
                """Gradient w.r.t. input x."""
                grad_padded = np.zeros_like(padded)
                for n in range(N):
                    for oc in range(C_out):
                        for i in range(out_h):
                            hs = i * sh
                            for j in range(out_w):
                                ws = j * sw
                                g = grad[n, oc, i, j]
                                grad_padded[n, :, hs:hs + kh, ws:ws + kw] += g * w.data[oc]
                if ph > 0 or pw > 0:
                    return grad_padded[:, :, ph:ph + H, pw:pw + W]
                else:
                    return grad_padded

            def grad_w_fn(grad: np.ndarray) -> np.ndarray:
                """Gradient w.r.t. weights."""
                grad_w = np.zeros_like(w.data)
                for n in range(N):
                    for oc in range(C_out):
                        for i in range(out_h):
                            hs = i * sh
                            for j in range(out_w):
                                ws = j * sw
                                window = padded[n, :, hs:hs + kh, ws:ws + kw]
                                grad_w[oc] += grad[n, oc, i, j] * window
                return grad_w

            def grad_b_fn(grad: np.ndarray) -> np.ndarray:
                """Gradient w.r.t. bias."""
                grad_b = np.zeros_like(b.data)
                for n in range(N):
                    for oc in range(C_out):
                        for i in range(out_h):
                            for j in range(out_w):
                                grad_b[oc] += grad[n, oc, i, j]
                return grad_b

            # Add dependencies conditionally
            if x.requires_grad:
                depends_on.append(Dependency(x, grad_x_fn))
            if w.requires_grad:
                depends_on.append(Dependency(w, grad_w_fn))
            if b is not None and b.requires_grad:
                depends_on.append(Dependency(b, grad_b_fn))

        return Tensor(data=out_data, requires_grad=requires_grad, depends_on=depends_on)
    
    def initialize(self):
        "Initialize convolution weights and optional bias."
        kh, kw = self.kernel_size
        shape = (self.out_channels, self.in_channels, kh, kw)

        # Select initializer function based on mode
        init_fn = getattr(initializer, self.initialize_mode, None)
        if callable(init_fn):
            w_data = init_fn(shape)
        else:
            # Fallback: simple normal initialization
            w_data = np.random.randn(*shape).astype(np.float32)

        self.weight = Tensor(data=w_data, requires_grad=True)

        if self.need_bias:
            # Bias initialized to zeros
            b_data = np.zeros(self.out_channels, dtype=np.float32)
            self.bias = Tensor(data=b_data, requires_grad=True)
        else:
            self.bias = None

    def zero_grad(self):
        "Set gradients of all parameters in this layer to zero."
        if self.weight is not None:
            self.weight.zero_grad()
        if self.bias is not None:
            self.bias.zero_grad()

    def parameters(self):
        "Return a list of trainable parameters (weights and optional bias)."
        params = []
        if self.weight is not None:
            params.append(self.weight)
        if self.bias is not None:
            params.append(self.bias)
        return params
    
    def __str__(self) -> str:
        return "conv 2d - total params: {} - kernel: {}, stride: {}, padding: {}".format(
                                                                                    self.kernel_size[0] * self.kernel_size[1],
                                                                                    self.kernel_size,
                                                                                    self.stride, self.padding)
