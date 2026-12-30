# Exercícios de Cálculo Numérico

Este repositório contém dois exercícios Python sobre análise de dados ambientais. Os scripts carregam séries temporais de concentração de poluentes e utilizam modelos de regressão para estimar valores a partir de variáveis meteorológicas ou de outros poluentes.

## Estrutura

- `A.py`: modelo diário de regressão linear para concentração de MP2,5;
- `B.py`: modelo horário baseado em Ridge e validação em blocos contíguos;
- `pm25_diário.csv`: dados meteorológicos e concentrações diárias de MP2,5;
- `poluentes_horário.csv`: dados horários de vários poluentes;
- `B_Alternativo`: variante ou saída relacionada ao exercício principal.

## `A.py`

O script realiza:

- leitura do arquivo diário;
- conversão da data;
- remoção de registros sem MP2,5;
- codificação cíclica de vento, dia da semana e dia juliano;
- imputação de valores ausentes;
- padronização das variáveis;
- divisão cronológica entre treino e teste;
- cálculo de R², RMSE e MAPE;
- geração de gráficos de dispersão e série temporal.

## `B.py`

O script constrói modelos separados para O3, NO, NO2, MP2,5, MP10 e CO. Ele usa atributos poluentes correlacionados, componentes cíclicas de hora e dia da semana, Ridge com padronização e validação em blocos horários para lidar com falhas consecutivas nos dados.

Ao final, apresenta uma tabela de métricas e reconstrói o arquivo com os valores estimados para as falhas reais.

## Tecnologias

- Python;
- pandas;
- NumPy;
- scikit-learn;
- Matplotlib;
- arquivos CSV.

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pandas numpy scikit-learn matplotlib
```

## Execução

O diretório atual deve conter os arquivos CSV referenciados pelos scripts:

```bash
python3 A.py
python3 B.py
```
