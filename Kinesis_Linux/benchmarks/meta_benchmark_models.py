"""Shared channel-major wrist features and probabilistic classifiers."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODELS = ("rf", "lda", "svm", "cnn")
HUDGINS = ("mean_absolute_value", "waveform_length", "zero_crossings", "slope_sign_changes")
FEATURES = {"base": ("mean_absolute_value", "rms", "waveform_length"), "hudgins": HUDGINS,
            "tdar": HUDGINS + ("ar1", "ar2", "ar3", "ar4")}


def extract_window(samples, features, threshold, adjacent=None, nominal=None):
    w = np.asarray(samples, dtype=float)
    w = w - w.mean(axis=0)
    delta = np.diff(w, axis=0)
    if adjacent is None:
        adjacent = np.ones(len(delta), dtype=bool)
    if nominal is None:
        nominal = len(w)
    mav = np.abs(w).mean(axis=0)
    wl = np.abs(delta[adjacent]).mean(axis=0) * (nominal - 1)
    if features == "base":
        return np.column_stack((mav, np.sqrt(np.square(w).mean(axis=0)), wl)).ravel()
    crossings = (w[1:] * w[:-1] < 0) & (np.abs(delta) >= threshold)
    turns = ((delta[1:] * delta[:-1] < 0) &
             (np.maximum(np.abs(delta[1:]), np.abs(delta[:-1])) >= threshold))
    columns = [mav, wl, crossings[adjacent].mean(axis=0)*(nominal-1),
               turns[adjacent[1:] & adjacent[:-1]].mean(axis=0)*(nominal-2)]
    if features == "tdar":
        valid = adjacent[:-3] & adjacent[1:-2] & adjacent[2:-1] & adjacent[3:]
        history = np.stack([w[4-lag:len(w)-lag] for lag in range(1, 5)], axis=-1)[valid]
        target = w[4:][valid]
        columns.extend(np.array([np.linalg.lstsq(history[:, c], target[:, c], rcond=None)[0]
                                 for c in range(w.shape[1])]).T)
    return np.column_stack(columns).ravel()


class ChannelCNN:
    """One circular convolution over channel neighborhoods, then a dense softmax."""
    def __init__(self, seed):
        self.seed = seed

    def patches(self, x):
        channels = self.scaler.transform(x).reshape(len(x), 8, -1)
        return np.concatenate([np.roll(channels, k, axis=1) for k in (-1, 0, 1)], axis=2)

    def weights(self, theta):
        n = len(self.classes_)
        end = self.width * 8
        return (theta[:end].reshape(self.width, 8), theta[end:end+8],
                theta[end+8:-n].reshape(64, n), theta[-n:])

    def fit(self, x, y):
        self.scaler = StandardScaler().fit(x)
        self.n_features_in_ = x.shape[1]
        self.classes_, indices = np.unique(y, return_inverse=True)
        n = len(self.classes_)
        target = np.eye(n)[indices]
        patches = self.patches(x)
        self.width = patches.shape[2]
        rng = np.random.default_rng(self.seed)
        initial = np.r_[rng.normal(0, self.width**-.5, self.width*8), np.zeros(8),
                        rng.normal(0, 64**-.5, 64*n), np.zeros(n)]

        def loss(theta):
            kernel, bias, dense, offset = self.weights(theta)
            hidden = np.tanh(patches @ kernel + bias)
            flat = hidden.reshape(len(x), -1)
            logits = flat @ dense + offset
            value = (logsumexp(logits, axis=1) - logits[np.arange(len(x)), indices]).mean()
            error = (softmax(logits, axis=1) - target) / len(x)
            dh = (error @ dense.T).reshape(hidden.shape) * (1-hidden**2)
            dk = patches.reshape(-1, self.width).T @ dh.reshape(-1, 8)
            gradient = np.r_[(dk+.001*kernel).ravel(), dh.sum((0, 1)),
                             (flat.T@error+.001*dense).ravel(), error.sum(0)]
            return value + .0005*((kernel**2).sum()+(dense**2).sum()), gradient

        result = minimize(loss, initial, jac=True, method="L-BFGS-B", options={"maxiter": 300})
        if not np.isfinite(result.fun):
            raise ValueError("Nonfinite CNN loss")
        self.theta = result.x
        return self

    def predict_proba(self, x):
        kernel, bias, dense, offset = self.weights(self.theta)
        hidden = np.tanh(self.patches(x) @ kernel + bias)
        return softmax(hidden.reshape(len(x), -1) @ dense + offset, axis=1)


def fit_model(trials, name, seed, jobs=1):
    labels = np.asarray([label for label, _ in trials])
    lengths = [len(rows) for _, rows in trials]
    x = np.concatenate([rows for _, rows in trials])
    y = np.repeat(labels, lengths)
    if name == "rf":
        model = RandomForestClassifier(n_estimators=250, min_samples_leaf=2,
                                      class_weight="balanced_subsample", random_state=seed, n_jobs=jobs)
    elif name == "lda":
        model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    elif name == "svm":
        folds = min(5, np.unique(labels, return_counts=True)[1].min())
        if folds < 2:
            raise ValueError("SVM calibration requires two training trials per gesture")
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        trial = np.repeat(np.arange(len(labels)), lengths)
        splits = [(np.flatnonzero(np.isin(trial, a)), np.flatnonzero(np.isin(trial, b)))
                  for a, b in splitter.split(labels, labels)]
        model = CalibratedClassifierCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")),
                                       cv=splits, method="sigmoid", ensemble=False)
    elif name == "cnn":
        model = ChannelCNN(seed)
    else:
        raise ValueError(f"Unknown model {name}")
    return model.fit(x, y)
