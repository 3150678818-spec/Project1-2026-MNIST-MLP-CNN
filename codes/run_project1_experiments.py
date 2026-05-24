import os
import sys
import json
import gzip
import pickle
from pathlib import Path
from struct import unpack

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import mynn as nn

np.random.seed(309)
DATA = BASE / 'dataset' / 'MNIST'
OUT = BASE / 'outputs'
FIG = OUT / 'figures'
MODELS = OUT / 'models'
for p in [OUT, FIG, MODELS]:
    p.mkdir(parents=True, exist_ok=True)


def load_mnist():
    with gzip.open(DATA / 'train-images-idx3-ubyte.gz', 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        train_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28 * 28)
    with gzip.open(DATA / 'train-labels-idx1-ubyte.gz', 'rb') as f:
        magic, num_lab = unpack('>2I', f.read(8))
        train_labs = np.frombuffer(f.read(), dtype=np.uint8)
    with gzip.open(DATA / 't10k-images-idx3-ubyte.gz', 'rb') as f:
        magic, numt, rows, cols = unpack('>4I', f.read(16))
        test_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(numt, 28 * 28)
    with gzip.open(DATA / 't10k-labels-idx1-ubyte.gz', 'rb') as f:
        magic, numt_lab = unpack('>2I', f.read(8))
        test_labs = np.frombuffer(f.read(), dtype=np.uint8)
    train_imgs = train_imgs.astype(np.float32) / 255.0
    test_imgs = test_imgs.astype(np.float32) / 255.0
    idx = np.random.permutation(np.arange(train_imgs.shape[0]))
    valid_idx, train_idx = idx[:10000], idx[10000:]
    return (train_imgs[train_idx], train_labs[train_idx]), (train_imgs[valid_idx], train_labs[valid_idx]), (test_imgs, test_labs)


def subset(data, n):
    X, y = data
    return X[:n].copy(), y[:n].copy()


def train_eval(name, model, optimizer_cls, lr, train_set, valid_set, test_set, epochs=3, batch_size=64, scheduler=None, opt_kwargs=None):
    opt_kwargs = opt_kwargs or {}
    optimizer = optimizer_cls(init_lr=lr, model=model, **opt_kwargs)
    if scheduler == 'multistep':
        sch = nn.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[120, 240], gamma=0.5)
    else:
        sch = None
    loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=10)
    runner = nn.runner.RunnerM(model, optimizer, nn.metric.accuracy, loss_fn, batch_size=batch_size, scheduler=sch)
    save_dir = MODELS / name
    runner.train(train_set, valid_set, num_epochs=epochs, log_iters=10**9, save_dir=str(save_dir), eval_every=20)
    valid_acc, valid_loss = runner.evaluate(valid_set)
    test_acc, test_loss = runner.evaluate(test_set)
    hist = {
        'epoch_train_loss': runner.epoch_train_loss,
        'epoch_train_acc': runner.epoch_train_scores,
        'epoch_valid_loss': runner.epoch_dev_loss,
        'epoch_valid_acc': runner.epoch_dev_scores,
        'valid_acc': float(valid_acc), 'valid_loss': float(valid_loss),
        'test_acc': float(test_acc), 'test_loss': float(test_loss),
        'best_valid_acc': float(runner.best_score),
        'model_path': str(save_dir / 'best_model.pickle')
    }
    with open(OUT / f'{name}_history.json', 'w', encoding='utf-8') as f:
        json.dump(hist, f, indent=2)
    return runner, hist


def confusion_matrix(model, data):
    X, y = data
    pred_all = []
    for start in range(0, X.shape[0], 256):
        pred_all.append(np.argmax(model(X[start:start+256]), axis=-1))
    pred = np.concatenate(pred_all)
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(y, pred):
        cm[int(t), int(p)] += 1
    return cm, pred


def add_gaussian_noise(X, sigma=0.2):
    return np.clip(X + np.random.normal(0, sigma, X.shape), 0, 1).astype(np.float32)


def plot_learning(histories):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name, h in histories.items():
        ax[0].plot(h['epoch_train_loss'], marker='o', label=f'{name} train')
        ax[0].plot(h['epoch_valid_loss'], marker='s', label=f'{name} valid')
        ax[1].plot(h['epoch_train_acc'], marker='o', label=f'{name} train')
        ax[1].plot(h['epoch_valid_acc'], marker='s', label=f'{name} valid')
    ax[0].set_title('Learning Curve: Loss')
    ax[0].set_xlabel('Epoch')
    ax[0].set_ylabel('Cross-entropy')
    ax[1].set_title('Learning Curve: Accuracy')
    ax[1].set_xlabel('Epoch')
    ax[1].set_ylabel('Accuracy')
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / 'learning_curves.png', dpi=200)
    plt.close(fig)


def plot_confusion(cm):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_title('CNN Confusion Matrix on Test Set')
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG / 'cnn_confusion_matrix.png', dpi=200)
    plt.close(fig)


def plot_kernels(model):
    conv = model.layers[0]
    W = conv.params['W']
    fig, axes = plt.subplots(1, W.shape[0], figsize=(2 * W.shape[0], 2))
    if W.shape[0] == 1:
        axes = [axes]
    for k, ax in enumerate(axes):
        ax.imshow(W[k, 0], cmap='gray')
        ax.set_title(f'Kernel {k}')
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG / 'cnn_kernels.png', dpi=200)
    plt.close(fig)


def main():
    train_set, valid_set, test_set = load_mnist()
    # Full NumPy CNN is slow; these controlled subsets keep the project reproducible on CPU.
    train_small = subset(train_set, 2000)
    valid_small = subset(valid_set, 500)
    test_small = subset(test_set, 1000)

    results = {}
    histories = {}
    mlp = nn.models.Model_MLP([784, 128, 10], 'ReLU', [1e-4, 1e-4])
    _, h = train_eval('mlp_sgd', mlp, nn.optimizer.SGD, 0.08, train_small, valid_small, test_small, epochs=3, batch_size=64, scheduler='multistep')
    results['MLP baseline'] = h; histories['MLP'] = h

    cnn = nn.models.Model_CNN(num_classes=10, lambda_list=[1e-4, 1e-4])
    _, h = train_eval('cnn_sgd', cnn, nn.optimizer.SGD, 0.05, train_small, valid_small, test_small, epochs=3, batch_size=64, scheduler='multistep')
    results['CNN baseline'] = h; histories['CNN'] = h

    # Additional direction 1: optimization with momentum.
    mlp_m = nn.models.Model_MLP([784, 128, 10], 'ReLU', [1e-4, 1e-4])
    _, h = train_eval('mlp_momentum', mlp_m, nn.optimizer.MomentGD, 0.03, train_small, valid_small, test_small, epochs=3, batch_size=64, opt_kwargs={'mu': 0.9})
    results['MLP + Momentum'] = h

    # Additional direction 2: robustness analysis under Gaussian noise.
    noisy_test = (add_gaussian_noise(test_small[0], sigma=0.20), test_small[1])
    clean_acc, clean_loss = nn.runner.RunnerM(cnn, nn.optimizer.SGD(0.0, cnn), nn.metric.accuracy, nn.op.MultiCrossEntropyLoss(model=cnn), batch_size=64).evaluate(test_small)
    noisy_acc, noisy_loss = nn.runner.RunnerM(cnn, nn.optimizer.SGD(0.0, cnn), nn.metric.accuracy, nn.op.MultiCrossEntropyLoss(model=cnn), batch_size=64).evaluate(noisy_test)
    results['CNN robustness Gaussian noise'] = {'clean_test_acc': float(clean_acc), 'noisy_test_acc': float(noisy_acc), 'sigma': 0.20}

    cm, pred = confusion_matrix(cnn, test_small)
    np.savetxt(OUT / 'cnn_confusion_matrix.csv', cm, fmt='%d', delimiter=',')
    plot_learning(histories)
    plot_confusion(cm)
    plot_kernels(cnn)

    with open(OUT / 'results_summary.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
