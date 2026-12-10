import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    root_mean_squared_error,
    r2_score,
    mean_absolute_percentage_error
)
from sklearn.preprocessing import StandardScaler   

#Carregar os dados e trabalhar neles:
dados = pd.read_csv("pm25_diário.csv")
dados['data'] = pd.to_datetime(dados['data'])

variaveis = [
    "temp",
    "ur",
    "pres",
    "vel_vento",
    "dir_vento",
    "rad",
    "chuva",
    "alt_cl",
    "dia_semana",
    "dia_juliano",
    "tempo_unix"
]

dados = dados.dropna(subset= ["mp25"]) # A0
dados = dados.sort_values(by="data") # Vamos querer prever o futuro através do passado ou melhorar a capacidade de generalização?
X = dados[variaveis].copy() # nosso input x
y = dados["mp25"] # nosso output y

#Tratamentos
X["dir_vento_sen"] = X["dir_vento"].apply(lambda x: np.sin(np.radians(x))) #A1
X["dir_vento_cos"] = X["dir_vento"].apply(lambda x: np.cos(np.radians(x)))

X["dia_semana_sen"] = X["dia_semana"].apply(lambda x: np.sin(2 * np.pi * x / 7)) #A2
X["dia_semana_cos"] = X["dia_semana"].apply(lambda x: np.cos(2 * np.pi * x / 7))

X["dia_juliano_sen"] = X["dia_juliano"].apply(lambda x: np.sin(2 * np.pi * x / 365))
X["dia_juliano_cos"] = X["dia_juliano"].apply(lambda x: np.cos(2 * np.pi * x / 365))

X = X.drop(columns=["dir_vento", "dia_semana", "dia_juliano"])


#treino/teste
X_train, X_test, y_train, y_test = train_test_split( #A3
    X,
    y,
    test_size=0.25,
    shuffle=False
)

#Modelo linear
modelo_linear = Pipeline([
    ("imputacao", SimpleImputer()), #A5
    ("padronizacao", StandardScaler()), #A4
    ("regressao", LinearRegression())
])


modelo_linear.fit(X_train, y_train)
previsoes_linear = modelo_linear.predict(X_test)

r2 = r2_score(y_test, previsoes_linear)
rmse = root_mean_squared_error(y_test, previsoes_linear)
mape = 100 * mean_absolute_percentage_error(y_test, previsoes_linear)
print(f'Regressão Linear -> R² = {r2:.2f} | RMSE = {rmse:.2f} µg/m³ | MAPE = {mape:.1f}%')

def plotar_resultadosReta(y_test, previsoes_linear):#Plota os resultados da previsão contra os valores reais.
    plt.figure(figsize=(8, 6))

    plt.scatter(y_test, previsoes_linear, alpha=0.5)

    limite_min = min(y_test.min(), previsoes_linear.min())
    limite_max = max(y_test.max(), previsoes_linear.max())

    plt.plot(
        [limite_min, limite_max],
        [limite_min, limite_max],
        color="red",
        linestyle="--",
        label="Reta de previsão"
    )

    plt.xlabel("Valores reais de MP2,5 (µg/m³)")
    plt.ylabel("Valores previstos de MP2,5 (µg/m³)")
    plt.title("Valores reais vs. previstos")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plotar_resultadosSerieTemporal():
    datas_teste = dados.loc[y_test.index, "data"]

    plt.figure(figsize=(12, 5))
    plt.plot(datas_teste, y_test, label="Real", alpha=0.8)
    plt.plot(datas_teste, previsoes_linear, label="Previsto (Linear)", linestyle="--", alpha=0.9)

    plt.xlabel("Data")
    plt.ylabel("MP2,5 (µg/m³)")
    plt.title("Série temporal: valores reais vs. previstos")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


plotar_resultadosReta(y_test, previsoes_linear)
plotar_resultadosSerieTemporal()