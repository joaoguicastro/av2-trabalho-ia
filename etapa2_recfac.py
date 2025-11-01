import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns

from neural_network import Perceptron, ADALINE, MLP, RBFNet
from utils_av2 import (
    minmax_scale, apply_minmax, train_test_split,
    confusion_matrix_multiclass, plot_confusion_heatmap, plot_learning_curve
)

PASTA_RECFAC = "RecFac"
ALTURA, LARGURA = 30, 30
RODADAS = 10
DIVISAO_TESTE = 0.2

HP = {
    "perceptron": dict(learning_rate=1e-2, max_epoch=200),
    "adaline": dict(learning_rate=5e-3, max_epoch=1500, tol=1e-5),
    "mlp": dict(hidden_layers=(64,), n_out=20, activation='tanh', learning_rate=1e-3, max_epoch=800),
    "rbf": dict(n_centers=100, sigma=None, learning_rate=1e-2, max_epoch=800),
}

def codificar_bipolar(indices, total_classes):
    Y = -np.ones((total_classes, indices.size))
    Y[indices, np.arange(indices.size)] = 1.0
    return Y

def carregar_imagens(diretorio, h, w):
    classes = sorted([d for d in os.listdir(diretorio) if os.path.isdir(os.path.join(diretorio, d))])
    lista_X, lista_y = [], []

    for idx, nome_classe in enumerate(classes):
        pasta = os.path.join(diretorio, nome_classe)
        imagens = [f for f in os.listdir(pasta) if f.lower().endswith(('.pgm', '.jpg', '.png', '.jpeg', '.bmp'))]

        for arquivo in imagens:
            img = cv2.imread(os.path.join(pasta, arquivo), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img_red = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            vetor = img_red.flatten().astype(np.float32) / 255.0
            lista_X.append(vetor)
            lista_y.append(idx)

    X = np.array(lista_X).T
    y = np.array(lista_y, dtype=int)
    return X, y, classes

def treinar_ovr(modelo_classe, X_treino, y_treino, X_teste, y_teste, total_classes, **params):
    scores = np.zeros((total_classes, X_teste.shape[1]))
    for c in range(total_classes):
        y_bin = np.where(y_treino == c, 1, -1).reshape(1, -1)
        modelo = modelo_classe(X_treino, y_bin, **params, plot=False)
        modelo.fit()
        scores[c, :] = modelo.predict(X_teste).reshape(-1)
    y_pred = np.argmax(scores, axis=0)
    acuracia = np.mean(y_pred == y_teste)
    return y_pred, acuracia

def rodar_experimentos(X, y, total_classes):
    acc_per, acc_ada, acc_mlp, acc_rbf = [], [], [], []
    historico = []

    for rodada in range(RODADAS):
        progresso = int((rodada + 1) / RODADAS * 100)
        print(f"⏳ Rodada {rodada + 1}/{RODADAS} — {progresso}% concluído")

        X_tr, X_te, y_tr, y_te, _, _ = train_test_split(X, y.reshape(1, -1),
                                                        test_ratio=DIVISAO_TESTE, seed=rodada)
        y_tr = y_tr.reshape(-1)
        y_te = y_te.reshape(-1)

        Xn_tr, params = minmax_scale(X_tr)
        Xn_te = apply_minmax(X_te, params)
        Y_tr = codificar_bipolar(y_tr, total_classes)

        y_pred_per, acc_p = treinar_ovr(Perceptron, Xn_tr, y_tr, Xn_te, y_te, total_classes, **HP["perceptron"])
        acc_per.append(acc_p)

        y_pred_ada, acc_a = treinar_ovr(ADALINE, Xn_tr, y_tr, Xn_te, y_te, total_classes, **HP["adaline"])
        acc_ada.append(acc_a)

        mlp = MLP(p_in=Xn_tr.shape[0], **HP["mlp"])
        mlp.fit(Xn_tr, Y_tr)
        y_pred_mlp = mlp.predict(Xn_te, bipolar=True).reshape(-1)
        acc_mlp.append(np.mean(y_pred_mlp == y_te))

        rbf = RBFNet(**HP["rbf"])
        rbf.fit(Xn_tr, Y_tr)
        y_pred_rbf = rbf.predict(Xn_te, bipolar=True).reshape(-1)
        acc_rbf.append(np.mean(y_pred_rbf == y_te))

        historico.append(dict(
            y_te=y_te,
            y_pred_per=y_pred_per,
            y_pred_ada=y_pred_ada,
            y_pred_mlp=y_pred_mlp,
            y_pred_rbf=y_pred_rbf,
            mlp=mlp,
            rbf=rbf
        ))

    return np.array(acc_per), np.array(acc_ada), np.array(acc_mlp), np.array(acc_rbf), historico

def main():
    print("Iniciando carregamento das imagens...")
    X, y, classes = carregar_imagens(PASTA_RECFAC, ALTURA, LARGURA)
    print(f"Imagens carregadas: X={X.shape}, N amostras={X.shape[1]}, Classes={len(classes)}")

    print("\nIniciando treinamento das redes...")
    acc_per, acc_ada, acc_mlp, acc_rbf, historico = rodar_experimentos(X, y, total_classes=len(classes))

    def exibir_resultados(nome, arr):
        print(f"{nome}: mean={arr.mean():.4f}, std={arr.std():.4f}, max={arr.max():.4f}, min={arr.min():.4f}")

    print("\n--- RESULTADOS FINAIS ---")
    exibir_resultados("Perceptron", acc_per)
    exibir_resultados("ADALINE", acc_ada)
    exibir_resultados("MLP", acc_mlp)
    exibir_resultados("RBF", acc_rbf)

    melhores = dict(
        per=np.argmax(acc_per), ada=np.argmax(acc_ada),
        mlp=np.argmax(acc_mlp), rbf=np.argmax(acc_rbf)
    )
    piores = dict(
        per=np.argmin(acc_per), ada=np.argmin(acc_ada),
        mlp=np.argmin(acc_mlp), rbf=np.argmin(acc_rbf)
    )

    total_classes = len(classes)

    for chave, nome_modelo in [("per", "Perceptron"), ("ada", "ADALINE"), ("mlp", "MLP"), ("rbf", "RBF")]:
        M_best = confusion_matrix_multiclass(historico[melhores[chave]]["y_te"], historico[melhores[chave]][f"y_pred_{chave}"], total_classes)
        M_worst = confusion_matrix_multiclass(historico[piores[chave]]["y_te"], historico[piores[chave]][f"y_pred_{chave}"], total_classes)

        plot_confusion_heatmap(M_best,  title=f"{nome_modelo} — Melhor Rodada (Acurácia)",  xticklabels=classes, yticklabels=classes)
        plot_confusion_heatmap(M_worst, title=f"{nome_modelo} — Pior Rodada (Acurácia)",    xticklabels=classes, yticklabels=classes)

        if chave in ["mlp", "rbf"]:
            plot_learning_curve(historico[melhores[chave]][chave].hist_loss,  title=f"Curva — {nome_modelo} (melhor)")
            plot_learning_curve(historico[piores[chave]][chave].hist_loss,   title=f"Curva — {nome_modelo} (pior)")

    plt.show()

if __name__ == "__main__":
    main()
