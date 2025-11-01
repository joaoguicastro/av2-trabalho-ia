import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from neural_network import Perceptron, ADALINE, MLP, RBFNet
from utils_av2 import (
    minmax_scale, apply_minmax, train_test_split,
    accuracy, sensitivity, specificity, precision, f1_score,
    confusion_matrix_binary, plot_confusion_heatmap, plot_learning_curve
)

ARQUIVO_CSV = "spiral_d.csv"
RODADAS = 500
DIVISAO_TESTE = 0.2
ROTULO_POSITIVO = 1

HP = {
    "perceptron": dict(learning_rate=1e-2, max_epoch=200),
    "adaline": dict(learning_rate=5e-3, max_epoch=2000, tol=1e-5),
    "mlp_under": dict(hidden_layers=(4,), n_out=1, activation='tanh', learning_rate=5e-3, max_epoch=1000),
    "mlp_over": dict(hidden_layers=(32, 16), n_out=1, activation='tanh', learning_rate=1e-3, max_epoch=1500),
    "rbf_under": dict(n_centers=10, sigma=None, learning_rate=1e-2, max_epoch=1000),
    "rbf_over": dict(n_centers=80, sigma=None, learning_rate=5e-3, max_epoch=1500),
}

def carregar_spiral(caminho_csv):
    dados = np.loadtxt(caminho_csv, delimiter=',')
    X = dados[:, :2].T
    y = dados[:, 2].reshape(-1, 1)
    return X, y

def grafico_inicial(X, y):
    plt.figure()
    plt.scatter(X[0, y[:, 0] == 1], X[1, y[:, 0] == 1], marker='s', s=30, label='+1')
    plt.scatter(X[0, y[:, 0] == -1], X[1, y[:, 0] == -1], marker='o', s=30, label='-1')
    plt.legend()
    plt.title("Dispersão inicial - spiral_d")
    plt.tight_layout()

def avaliar_binario(y_real, y_pred):
    return dict(
        accuracy=accuracy(y_real, y_pred, ROTULO_POSITIVO),
        sensitivity=sensitivity(y_real, y_pred, ROTULO_POSITIVO),
        specificity=specificity(y_real, y_pred, ROTULO_POSITIVO),
        precision=precision(y_real, y_pred, ROTULO_POSITIVO),
        f1=f1_score(y_real, y_pred, ROTULO_POSITIVO),
    )

def executar_rodada(X, y, config_mlp, config_rbf, seed=None):
    X_treino, X_teste, y_treino, y_teste, _, _ = train_test_split(X, y.T, test_ratio=DIVISAO_TESTE, seed=seed)
    Xn_treino, params = minmax_scale(X_treino)
    Xn_teste = apply_minmax(X_teste, params)

    perceptron = Perceptron(Xn_treino, y_treino.T, **HP["perceptron"], plot=False)
    perceptron.fit()
    y_pred_per = perceptron.predict(Xn_teste).reshape(-1, 1)
    met_per = avaliar_binario(y_teste.T, y_pred_per)

    adaline = ADALINE(Xn_treino, y_treino.T, **HP["adaline"], plot=False)
    adaline.fit()
    y_pred_ada = adaline.predict(Xn_teste).reshape(-1, 1)
    met_ada = avaliar_binario(y_teste.T, y_pred_ada)

    mlp = MLP(p_in=Xn_treino.shape[0], **config_mlp)
    mlp.fit(Xn_treino, y_treino)
    y_pred_mlp = mlp.predict(Xn_teste, bipolar=True).reshape(-1, 1)
    met_mlp = avaliar_binario(y_teste.T, y_pred_mlp)

    rbf = RBFNet(**config_rbf)
    rbf.fit(Xn_treino, y_treino)
    y_pred_rbf = rbf.predict(Xn_teste, bipolar=True).reshape(-1, 1)
    met_rbf = avaliar_binario(y_teste.T, y_pred_rbf)

    return (met_per, met_ada, met_mlp, met_rbf), dict(per=perceptron, ada=adaline, mlp=mlp, rbf=rbf)

def monte_carlo(X, y):
    metricas = ["accuracy", "sensitivity", "specificity", "precision", "f1"]
    resultados_under = {m: {"per": [], "ada": [], "mlp": [], "rbf": []} for m in metricas}
    resultados_over  = {m: {"per": [], "ada": [], "mlp": [], "rbf": []} for m in metricas}
    modelos_under, modelos_over = [], []

    for r in range(RODADAS):
        res, modelos = executar_rodada(X, y, HP["mlp_under"], HP["rbf_under"], seed=r)
        modelos_under.append(modelos)
        met_per, met_ada, met_mlp, met_rbf = res
        for m in metricas:
            resultados_under[m]["per"].append(met_per[m])
            resultados_under[m]["ada"].append(met_ada[m])
            resultados_under[m]["mlp"].append(met_mlp[m])
            resultados_under[m]["rbf"].append(met_rbf[m])

    for r in range(RODADAS):
        res, modelos = executar_rodada(X, y, HP["mlp_over"], HP["rbf_over"], seed=r + 10000)
        modelos_over.append(modelos)
        met_per, met_ada, met_mlp, met_rbf = res
        for m in metricas:
            resultados_over[m]["per"].append(met_per[m])
            resultados_over[m]["ada"].append(met_ada[m])
            resultados_over[m]["mlp"].append(met_mlp[m])
            resultados_over[m]["rbf"].append(met_rbf[m])

    return resultados_under, resultados_over, modelos_under, modelos_over

def resumo(resultados, rotulo="UNDER"):
    metricas = list(resultados.keys())
    modelos = ["per", "ada", "mlp", "rbf"]
    print(f"\nResumo {rotulo}:")
    for met in metricas:
        print(f"[{met}]")
        for mod in modelos:
            arr = np.array(resultados[met][mod])
            print(f"  {mod}: mean={np.mean(arr):.4f}, std={np.std(arr):.4f}, "
                  f"max={np.max(arr):.4f}, min={np.min(arr):.4f}")

def main():
    X, y = carregar_spiral(ARQUIVO_CSV)
    grafico_inicial(X, y)
    plt.show(block=False)

    resultados_under, resultados_over, modelos_under, modelos_over = monte_carlo(X, y)
    resumo(resultados_under, "UNDER")
    resumo(resultados_over, "OVER")

    met = "accuracy"
    arr = np.array(resultados_under[met]["mlp"])
    melhor = np.argmax(arr)
    pior = np.argmin(arr)
    print(f"\nMelhor rodada (UNDER/MLP): {melhor} — {arr[melhor]:.4f}")
    print(f"Pior rodada (UNDER/MLP):   {pior} — {arr[pior]:.4f}")

if __name__ == "__main__":
    main()
