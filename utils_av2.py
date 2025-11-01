
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def minmax_scale(X):

    xmin = np.min(X, axis=1, keepdims=True)
    xmax = np.max(X, axis=1, keepdims=True)
    denom = np.where((xmax - xmin) == 0, 1.0, (xmax - xmin))
    Xn = (X - xmin) / denom
    Xn = Xn * 2.0 - 1.0 
    return Xn, {'xmin': xmin, 'xmax': xmax}

def apply_minmax(X, params):
    xmin = params['xmin']
    xmax = params['xmax']
    denom = np.where((xmax - xmin) == 0, 1.0, (xmax - xmin))
    Xn = (X - xmin) / denom
    Xn = Xn * 2.0 - 1.0
    return Xn


def confusion_matrix_binary(y_true, y_pred, pos_label=1):
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    TP = np.sum((y_true == pos_label) & (y_pred == pos_label))
    TN = np.sum((y_true != pos_label) & (y_pred != pos_label))
    FP = np.sum((y_true != pos_label) & (y_pred == pos_label))
    FN = np.sum((y_true == pos_label) & (y_pred != pos_label))
    return int(TP), int(TN), int(FP), int(FN)

def accuracy(y_true, y_pred, pos_label=1):
    TP, TN, FP, FN = confusion_matrix_binary(y_true, y_pred, pos_label)
    total = TP + TN + FP + FN
    return (TP + TN) / max(total, 1)

def sensitivity(y_true, y_pred, pos_label=1): 
    TP, TN, FP, FN = confusion_matrix_binary(y_true, y_pred, pos_label)
    return TP / max((TP + FN), 1)

def specificity(y_true, y_pred, pos_label=1):
    TP, TN, FP, FN = confusion_matrix_binary(y_true, y_pred, pos_label)
    return TN / max((TN + FP), 1)

def precision(y_true, y_pred, pos_label=1):
    TP, TN, FP, FN = confusion_matrix_binary(y_true, y_pred, pos_label)
    return TP / max((TP + FP), 1)

def f1_score(y_true, y_pred, pos_label=1):
    p = precision(y_true, y_pred, pos_label)
    r = sensitivity(y_true, y_pred, pos_label)
    if (p + r) == 0:
        return 0.0
    return 2 * p * r / (p + r)

def confusion_matrix_multiclass(y_true_idx, y_pred_idx, C):
    M = np.zeros((C, C), dtype=int)
    for t, p in zip(y_true_idx, y_pred_idx):
        M[t, p] += 1
    return M


def plot_confusion_heatmap(M, title="Matriz de Confusão", xticklabels=None, yticklabels=None):
    plt.figure()
    ax = sns.heatmap(M, annot=True, fmt="d", cbar=True, xticklabels=xticklabels, yticklabels=yticklabels)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Verdadeiro")
    plt.title(title)
    plt.tight_layout()

def plot_learning_curve(values, title="Curva de Aprendizagem"):
    plt.figure()
    plt.plot(values)
    plt.grid()
    plt.title(title)
    plt.xlabel("Época")
    plt.ylabel("Erro/Perda")
    plt.tight_layout()

def train_test_split(X, Y, test_ratio=0.2, seed=None):
    N = X.shape[1]
    idx = np.arange(N)
    if seed is not None:
        np.random.seed(seed)
    np.random.shuffle(idx)
    n_test = int(np.floor(test_ratio * N))
    idx_test = idx[:n_test]
    idx_train = idx[n_test:]
    X_tr, X_te = X[:, idx_train], X[:, idx_test]
    Y_tr, Y_te = Y[:, idx_train], Y[:, idx_test]
    return X_tr, X_te, Y_tr, Y_te, idx_train, idx_test
