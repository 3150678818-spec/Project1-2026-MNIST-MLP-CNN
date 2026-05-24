from abc import abstractmethod
import numpy as np


class Layer():
    def __init__(self) -> None:
        self.optimizable = True

    @abstractmethod
    def forward(self, *args, **kwargs):
        pass

    @abstractmethod
    def backward(self, *args, **kwargs):
        pass


class Linear(Layer):
    """Fully-connected layer: Y = XW + b."""
    def __init__(self, in_dim, out_dim, initialize_method=None, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        if initialize_method is None:
            self.W = np.random.randn(in_dim, out_dim) * np.sqrt(2.0 / in_dim)
            self.b = np.zeros((1, out_dim))
        else:
            self.W = initialize_method(size=(in_dim, out_dim))
            self.b = initialize_method(size=(1, out_dim))
        self.grads = {'W': np.zeros_like(self.W), 'b': np.zeros_like(self.b)}
        self.input = None
        self.params = {'W': self.W, 'b': self.b}
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        self.input = X
        return X @ self.params['W'] + self.params['b']

    def backward(self, grad: np.ndarray):
        batch_size = max(1, grad.shape[0])
        self.grads['W'] = self.input.T @ grad / batch_size
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True) / batch_size
        return grad @ self.params['W'].T

    def clear_grad(self):
        self.grads = {'W': np.zeros_like(self.params['W']), 'b': np.zeros_like(self.params['b'])}


class conv2D(Layer):
    """A simple 2D convolutional layer implemented in NumPy."""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 initialize_method=None, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        self.stride = stride
        self.padding = padding
        if initialize_method is None:
            scale = np.sqrt(2.0 / (in_channels * self.kernel_size * self.kernel_size))
            self.W = np.random.randn(out_channels, in_channels, self.kernel_size, self.kernel_size) * scale
            self.b = np.zeros((1, out_channels, 1, 1))
        else:
            self.W = initialize_method(size=(out_channels, in_channels, self.kernel_size, self.kernel_size))
            self.b = initialize_method(size=(1, out_channels, 1, 1))
        self.params = {'W': self.W, 'b': self.b}
        self.grads = {'W': np.zeros_like(self.W), 'b': np.zeros_like(self.b)}
        self.input = None
        self.input_padded = None
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        self.input = X
        N, C, H, W = X.shape
        K, S, P = self.kernel_size, self.stride, self.padding
        assert C == self.in_channels
        Xp = np.pad(X, ((0, 0), (0, 0), (P, P), (P, P)), mode='constant') if P > 0 else X
        self.input_padded = Xp
        H_out = (Xp.shape[2] - K) // S + 1
        W_out = (Xp.shape[3] - K) // S + 1
        out = np.zeros((N, self.out_channels, H_out, W_out))
        for i in range(H_out):
            hs = i * S
            for j in range(W_out):
                ws = j * S
                patch = Xp[:, :, hs:hs + K, ws:ws + K]
                out[:, :, i, j] = np.tensordot(patch, self.params['W'], axes=([1, 2, 3], [1, 2, 3]))
        out += self.params['b']
        return out

    def backward(self, grads):
        Xp = self.input_padded
        N, C, Hp, Wp = Xp.shape
        K, S, P = self.kernel_size, self.stride, self.padding
        _, _, H_out, W_out = grads.shape
        dXp = np.zeros_like(Xp)
        dW = np.zeros_like(self.params['W'])
        db = np.sum(grads, axis=(0, 2, 3), keepdims=True).transpose(0, 1, 2, 3)
        for i in range(H_out):
            hs = i * S
            for j in range(W_out):
                ws = j * S
                patch = Xp[:, :, hs:hs + K, ws:ws + K]
                g = grads[:, :, i, j]
                dW += np.tensordot(g, patch, axes=([0], [0]))
                dXp[:, :, hs:hs + K, ws:ws + K] += np.tensordot(g, self.params['W'], axes=([1], [0]))
        batch_size = max(1, N)
        self.grads['W'] = dW / batch_size
        self.grads['b'] = db / batch_size
        return dXp[:, :, P:-P, P:-P] if P > 0 else dXp

    def clear_grad(self):
        self.grads = {'W': np.zeros_like(self.params['W']), 'b': np.zeros_like(self.params['b'])}


class ReLU(Layer):
    def __init__(self) -> None:
        super().__init__()
        self.input = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        return np.maximum(0, X)

    def backward(self, grads):
        return grads * (self.input > 0)


class Flatten(Layer):
    def __init__(self) -> None:
        super().__init__()
        self.input_shape = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input_shape = X.shape
        return X.reshape(X.shape[0], -1)

    def backward(self, grads):
        return grads.reshape(self.input_shape)


class MaxPool2D(Layer):
    def __init__(self, kernel_size=2, stride=2) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.input = None
        self.max_index = None
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        N, C, H, W = X.shape
        K, S = self.kernel_size, self.stride
        H_out = (H - K) // S + 1
        W_out = (W - K) // S + 1
        out = np.zeros((N, C, H_out, W_out))
        self.max_index = np.zeros((N, C, H_out, W_out, 2), dtype=np.int32)
        for i in range(H_out):
            hs = i * S
            for j in range(W_out):
                ws = j * S
                patch = X[:, :, hs:hs + K, ws:ws + K]
                flat_idx = np.argmax(patch.reshape(N, C, -1), axis=2)
                out[:, :, i, j] = np.max(patch, axis=(2, 3))
                self.max_index[:, :, i, j, 0] = hs + flat_idx // K
                self.max_index[:, :, i, j, 1] = ws + flat_idx % K
        return out

    def backward(self, grads):
        dX = np.zeros_like(self.input)
        N, C, H_out, W_out = grads.shape
        for n in range(N):
            for c in range(C):
                for i in range(H_out):
                    for j in range(W_out):
                        h, w = self.max_index[n, c, i, j]
                        dX[n, c, h, w] += grads[n, c, i, j]
        return dX


class Dropout(Layer):
    def __init__(self, p=0.5) -> None:
        super().__init__()
        self.p = p
        self.mask = None
        self.training = True
        self.optimizable = False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        if not self.training or self.p <= 0:
            return X
        self.mask = (np.random.rand(*X.shape) > self.p).astype(X.dtype) / (1.0 - self.p)
        return X * self.mask

    def backward(self, grads):
        if not self.training or self.p <= 0:
            return grads
        return grads * self.mask


class MultiCrossEntropyLoss(Layer):
    """Multi-class cross entropy with an internal softmax."""
    def __init__(self, model=None, max_classes=10) -> None:
        super().__init__()
        self.model = model
        self.max_classes = max_classes
        self.has_softmax = True
        self.predicts = None
        self.labels = None
        self.probs = None
        self.grads = None
        self.optimizable = False

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)

    def forward(self, predicts, labels):
        self.predicts = predicts
        self.labels = labels.astype(int)
        n = predicts.shape[0]
        self.probs = softmax(predicts) if self.has_softmax else predicts
        eps = 1e-12
        return -np.mean(np.log(self.probs[np.arange(n), self.labels] + eps))

    def backward(self):
        n = self.predicts.shape[0]
        self.grads = self.probs.copy()
        self.grads[np.arange(n), self.labels] -= 1
        if self.model is not None:
            return self.model.backward(self.grads)
        return self.grads

    def cancel_soft_max(self):
        self.has_softmax = False
        return self


class L2Regularization(Layer):
    pass


def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition
