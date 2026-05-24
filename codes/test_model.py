import sys
from pathlib import Path
from struct import unpack
import gzip
import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import mynn as nn


def load_test():
    data = BASE / 'dataset' / 'MNIST'
    with gzip.open(data / 't10k-images-idx3-ubyte.gz', 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        test_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28 * 28).astype(np.float32) / 255.0
    with gzip.open(data / 't10k-labels-idx1-ubyte.gz', 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        test_labs = np.frombuffer(f.read(), dtype=np.uint8)
    return test_imgs, test_labs


def evaluate(model_path=None, model_type='mlp'):
    if model_path is None:
        model_path = BASE / 'outputs' / 'models' / ('cnn_sgd' if model_type == 'cnn' else 'mlp_sgd') / 'best_model.pickle'
    if model_type == 'cnn':
        model = nn.models.Model_CNN()
    else:
        model = nn.models.Model_MLP()
    model.load_model(str(model_path))
    X, y = load_test()
    logits = model(X[:1000])
    print('accuracy on first 1000 test samples:', nn.metric.accuracy(logits, y[:1000]))


if __name__ == '__main__':
    evaluate(model_type='mlp')
