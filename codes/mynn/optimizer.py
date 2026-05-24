from abc import abstractmethod
import numpy as np


class Optimizer:
    def __init__(self, init_lr, model) -> None:
        self.init_lr = init_lr
        self.model = model

    @abstractmethod
    def step(self):
        pass


class SGD(Optimizer):
    def __init__(self, init_lr, model):
        super().__init__(init_lr, model)

    def step(self):
        for layer in self.model.layers:
            if layer.optimizable:
                for key in layer.params.keys():
                    grad = layer.grads[key]
                    if layer.weight_decay and key == 'W':
                        grad = grad + layer.weight_decay_lambda * layer.params[key]
                    layer.params[key] = layer.params[key] - self.init_lr * grad


class MomentGD(Optimizer):
    def __init__(self, init_lr, model, mu=0.9):
        super().__init__(init_lr, model)
        self.mu = mu
        self.velocities = {}
        for li, layer in enumerate(self.model.layers):
            if layer.optimizable:
                for key, val in layer.params.items():
                    self.velocities[(li, key)] = np.zeros_like(val)

    def step(self):
        for li, layer in enumerate(self.model.layers):
            if layer.optimizable:
                for key in layer.params.keys():
                    grad = layer.grads[key]
                    if layer.weight_decay and key == 'W':
                        grad = grad + layer.weight_decay_lambda * layer.params[key]
                    self.velocities[(li, key)] = self.mu * self.velocities[(li, key)] - self.init_lr * grad
                    layer.params[key] = layer.params[key] + self.velocities[(li, key)]
