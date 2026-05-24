from .op import *
import pickle


class Model_MLP(Layer):
    """A multi-layer perceptron model."""
    def __init__(self, size_list=None, act_func=None, lambda_list=None, dropout_p=0.0):
        super().__init__()
        self.size_list = size_list
        self.act_func = act_func
        self.dropout_p = dropout_p
        self.layers = []
        if size_list is not None and act_func is not None:
            for i in range(len(size_list) - 1):
                wd = lambda_list is not None and i < len(lambda_list)
                lam = lambda_list[i] if wd else 1e-8
                layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1], weight_decay=wd, weight_decay_lambda=lam)
                self.layers.append(layer)
                if i < len(size_list) - 2:
                    if act_func == 'Logistic':
                        raise NotImplementedError
                    elif act_func == 'ReLU':
                        self.layers.append(ReLU())
                    if dropout_p and dropout_p > 0:
                        self.layers.append(Dropout(dropout_p))

    def __call__(self, X):
        return self.forward(X)

    def train(self):
        for layer in self.layers:
            if hasattr(layer, 'training'):
                layer.training = True

    def eval(self):
        for layer in self.layers:
            if hasattr(layer, 'training'):
                layer.training = False

    def forward(self, X):
        assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet.'
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        self.size_list = param_list[0]
        self.act_func = param_list[1]
        self.dropout_p = param_list[2].get('dropout_p', 0.0) if isinstance(param_list[2], dict) else 0.0
        param_start = 3 if isinstance(param_list[2], dict) else 2
        self.layers = []
        k = 0
        for i in range(len(self.size_list) - 1):
            layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
            saved = param_list[param_start + k]
            k += 1
            layer.W = saved['W']
            layer.b = saved['b']
            layer.params['W'] = layer.W
            layer.params['b'] = layer.b
            layer.weight_decay = saved.get('weight_decay', False)
            layer.weight_decay_lambda = saved.get('lambda', 1e-8)
            self.layers.append(layer)
            if i < len(self.size_list) - 2:
                self.layers.append(ReLU())
                if self.dropout_p and self.dropout_p > 0:
                    self.layers.append(Dropout(self.dropout_p))

    def save_model(self, save_path):
        param_list = [self.size_list, self.act_func, {'type': 'MLP', 'dropout_p': self.dropout_p}]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W': layer.params['W'], 'b': layer.params['b'],
                                   'weight_decay': layer.weight_decay, 'lambda': layer.weight_decay_lambda})
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)


class Model_CNN(Layer):
    """A compact CNN for MNIST using the custom conv2D operator."""
    def __init__(self, num_classes=10, lambda_list=None):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_list = lambda_list
        wd = lambda_list is not None
        lam0 = lambda_list[0] if wd and len(lambda_list) > 0 else 1e-8
        lam1 = lambda_list[1] if wd and len(lambda_list) > 1 else 1e-8
        self.layers = [
            conv2D(1, 4, kernel_size=3, stride=1, padding=1, weight_decay=wd, weight_decay_lambda=lam0),
            ReLU(),
            MaxPool2D(kernel_size=2, stride=2),
            Flatten(),
            Linear(4 * 14 * 14, num_classes, weight_decay=wd, weight_decay_lambda=lam1)
        ]

    def __call__(self, X):
        return self.forward(X)

    def train(self):
        for layer in self.layers:
            if hasattr(layer, 'training'):
                layer.training = True

    def eval(self):
        for layer in self.layers:
            if hasattr(layer, 'training'):
                layer.training = False

    def forward(self, X):
        if X.ndim == 2:
            X = X.reshape(X.shape[0], 1, 28, 28)
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            saved = pickle.load(f)
        self.num_classes = saved[0].get('num_classes', 10)
        self.__init__(num_classes=self.num_classes)
        k = 1
        for layer in self.layers:
            if layer.optimizable:
                layer.W = saved[k]['W']
                layer.b = saved[k]['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                layer.weight_decay = saved[k].get('weight_decay', False)
                layer.weight_decay_lambda = saved[k].get('lambda', 1e-8)
                k += 1

    def save_model(self, save_path):
        param_list = [{'type': 'CNN', 'num_classes': self.num_classes}]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W': layer.params['W'], 'b': layer.params['b'],
                                   'weight_decay': layer.weight_decay, 'lambda': layer.weight_decay_lambda})
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)
