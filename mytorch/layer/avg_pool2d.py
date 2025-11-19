from mytorch import Tensor, Dependency
from mytorch.layer import Layer

import numpy as np

class AvgPool2d(Layer):
    def __init__(self, in_channels, out_channels, kernel_size=(1, 1), stride=(1, 1), padding=(1, 1)) -> None:
        super()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass for 2D average pooling.

        Assumes input shape is (N, C, H, W).
        Applies padding, then sliding window average with given kernel_size and stride.
        """
        data = x.data
        if data.ndim != 4:
            raise ValueError(f"AvgPool2d expected input of shape (N, C, H, W), got {data.shape}")

        N, C, H, W = data.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding

        # Pad spatial dimensions (H, W)
        if ph > 0 or pw > 0:
            padded = np.pad(data, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant")
        else:
            padded = data

        H_p, W_p = padded.shape[2], padded.shape[3]
        out_h = (H_p - kh) // sh + 1
        out_w = (W_p - kw) // sw + 1

        out_data = np.zeros((N, C, out_h, out_w), dtype=padded.dtype)

        # Compute average pooling
        for n in range(N):
            for c in range(C):
                for i in range(out_h):
                    hs = i * sh
                    for j in range(out_w):
                        ws = j * sw
                        window = padded[n, c, hs:hs + kh, ws:ws + kw]
                        out_data[n, c, i, j] = window.mean()

        requires_grad = x.requires_grad
        if requires_grad:
            def grad_fn(grad: np.ndarray) -> np.ndarray:
                """Backward pass for average pooling.

                Distributes each output gradient equally over its receptive field.
                """
                grad_padded = np.zeros_like(padded)
                scale = 1.0 / (kh * kw)

                for n in range(N):
                    for c in range(C):
                        for i in range(out_h):
                            hs = i * sh
                            for j in range(out_w):
                                ws = j * sw
                                grad_padded[n, c, hs:hs + kh, ws:ws + kw] += grad[n, c, i, j] * scale

                # Remove padding
                if ph > 0 or pw > 0:
                    return grad_padded[:, :, ph:ph + H, pw:pw + W]
                else:
                    return grad_padded

            depends_on = [Dependency(x, grad_fn)]
        else:
            depends_on = []

        return Tensor(data=out_data, requires_grad=requires_grad, depends_on=depends_on)
    
    def __str__(self) -> str:
        return "avg pool 2d - kernel: {}, stride: {}, padding: {}".format(self.kernel_size, self.stride, self.padding)
