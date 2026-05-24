import numpy as np
import os
from tqdm import tqdm


class RunnerM():
    """Train, evaluate, save and load NumPy models."""
    def __init__(self, model, optimizer, metric, loss_fn, batch_size=32, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metric = metric
        self.scheduler = scheduler
        self.batch_size = batch_size
        self.train_scores = []
        self.dev_scores = []
        self.train_loss = []
        self.dev_loss = []
        self.epoch_train_scores = []
        self.epoch_dev_scores = []
        self.epoch_train_loss = []
        self.epoch_dev_loss = []

    def train(self, train_set, dev_set, **kwargs):
        num_epochs = kwargs.get("num_epochs", 0)
        log_iters = kwargs.get("log_iters", 100)
        save_dir = kwargs.get("save_dir", "best_model")
        eval_every = kwargs.get("eval_every", None)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
        best_score = 0
        X_full, y_full = train_set
        steps_per_epoch = int(np.ceil(X_full.shape[0] / self.batch_size))
        if eval_every is None:
            eval_every = max(1, steps_per_epoch // 4)
        for epoch in range(num_epochs):
            if hasattr(self.model, 'train'):
                self.model.train()
            idx = np.random.permutation(np.arange(X_full.shape[0]))
            X, y = X_full[idx], y_full[idx]
            epoch_losses, epoch_scores = [], []
            for iteration in range(steps_per_epoch):
                train_X = X[iteration * self.batch_size: (iteration + 1) * self.batch_size]
                train_y = y[iteration * self.batch_size: (iteration + 1) * self.batch_size]
                if train_X.shape[0] == 0:
                    continue
                logits = self.model(train_X)
                trn_loss = self.loss_fn(logits, train_y)
                trn_score = self.metric(logits, train_y)
                self.train_loss.append(trn_loss)
                self.train_scores.append(trn_score)
                epoch_losses.append(trn_loss)
                epoch_scores.append(trn_score)
                self.loss_fn.backward()
                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                if (iteration % eval_every == 0) or (iteration == steps_per_epoch - 1):
                    dev_score, dev_loss = self.evaluate(dev_set)
                    self.dev_scores.append(dev_score)
                    self.dev_loss.append(dev_loss)
                    if iteration % log_iters == 0 or iteration == steps_per_epoch - 1:
                        print(f"epoch: {epoch}, iteration: {iteration}")
                        print(f"[Train] loss: {trn_loss:.4f}, score: {trn_score:.4f}")
                        print(f"[Dev] loss: {dev_loss:.4f}, score: {dev_score:.4f}")
            dev_score, dev_loss = self.evaluate(dev_set)
            self.epoch_train_loss.append(float(np.mean(epoch_losses)))
            self.epoch_train_scores.append(float(np.mean(epoch_scores)))
            self.epoch_dev_scores.append(float(dev_score))
            self.epoch_dev_loss.append(float(dev_loss))
            if dev_score > best_score:
                save_path = os.path.join(save_dir, 'best_model.pickle')
                self.save_model(save_path)
                print(f"best accuracy performance has been updated: {best_score:.5f} --> {dev_score:.5f}")
                best_score = dev_score
        self.best_score = best_score

    def evaluate(self, data_set, batch_size=None):
        X, y = data_set
        bs = batch_size or max(self.batch_size, 256)
        if hasattr(self.model, 'eval'):
            self.model.eval()
        losses, correct, total = [], 0, 0
        for start in range(0, X.shape[0], bs):
            bx = X[start:start + bs]
            by = y[start:start + bs]
            logits = self.model(bx)
            losses.append(self.loss_fn(logits, by) * bx.shape[0])
            pred = np.argmax(logits, axis=-1)
            correct += int((pred == by).sum())
            total += bx.shape[0]
        if hasattr(self.model, 'train'):
            self.model.train()
        return correct / total, float(np.sum(losses) / total)

    def save_model(self, save_path):
        self.model.save_model(save_path)
