from mytorch import Tensor, Dependency
from mytorch.layer import Layer

import numpy as np

class MaxPool2d(Layer):
    def __init__(self, in_channels, out_channels, kernel_size=(1, 1), stride=(1, 1), padding=(1, 1)) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass for 2D max pooling.

        Assumes input shape is (N, C, H, W).
        Applies padding, then sliding window max with given kernel_size and stride.
        """
        x_data = x.data
        if x_data.ndim != 4:
            raise ValueError(f"MaxPool2d expected input of shape (N, C, H, W), got {x_data.shape}")

        N, C, H, W = x_data.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding

        # Pad spatial dimensions (H, W) with very low values so they don't affect max
        if ph > 0 or pw > 0:
            pad_value = x_data.min() if x_data.size > 0 else 0.0
            padded = np.pad(x_data, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant", constant_values=pad_value)
        else:
            padded = x_data

        H_p, W_p = padded.shape[2], padded.shape[3]
        out_h = (H_p - kh) // sh + 1
        out_w = (W_p - kw) // sw + 1

        out_data = np.zeros((N, C, out_h, out_w), dtype=padded.dtype)
        # mask to store positions of maxima for backward
        mask = np.zeros_like(padded, dtype=bool)

        for n in range(N):
            for c in range(C):
                for i in range(out_h):
                    hs = i * sh
                    for j in range(out_w):
                        ws = j * sw
                        window = padded[n, c, hs:hs + kh, ws:ws + kw]
                        max_val = window.max()
                        out_data[n, c, i, j] = max_val
                        # record positions of maxima
                        max_mask = (window == max_val)
                        mask[n, c, hs:hs + kh, ws:ws + kw] |= max_mask

        requires_grad = x.requires_grad
        if requires_grad:
            def grad_fn(grad: np.ndarray) -> np.ndarray:
                """Backward pass for max pooling.

                Each input position that was a maximum in its pooling window
                receives the gradient of the corresponding output element.
                """
                grad_padded = np.zeros_like(padded)

                for n in range(N):
                    for c in range(C):
                        for i in range(out_h):
                            hs = i * sh
                            for j in range(out_w):
                                ws = j * sw
                                # gradient from output at (n,c,i,j)
                                g = grad[n, c, i, j]
                                # distribute only to positions that were maxima
                                window_mask = mask[n, c, hs:hs + kh, ws:ws + kw]
                                grad_padded[n, c, hs:hs + kh, ws:ws + kw] += g * window_mask

                # remove padding
                if ph > 0 or pw > 0:
                    return grad_padded[:, :, ph:ph + H, pw:pw + W]
                else:
                    return grad_padded

            depends_on = [Dependency(x, grad_fn)]
        else:
            depends_on = []

        return Tensor(data=out_data, requires_grad=requires_grad, depends_on=depends_on)
    
    def __str__(self) -> str:
        return "max pool 2d - kernel: {}, stride: {}, padding: {}".format(self.kernel_size, self.stride, self.padding)
