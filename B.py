import sys
import warnings
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    r2_score,
    root_mean_squared_error,
    mean_absolute_percentage_error,
)

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

RANDOM_STATE = 42
TEMPO_HORA = ["hora_sen1", "hora_cos1", "hora_sen2", "hora_cos2"]
TEMPO_SEMANA = ["dia_sem_sen", "dia_sem_cos"]

# Configuração final de cada poluente (no e no2 excluídos mutuamente pois falham juntos)
CONFIG_POLUENTES = {
    "o3":   {"pol_pred": ["no", "no2", "mp25"],         "tempo": TEMPO_HORA,                "usar_log": False},
    "no":   {"pol_pred": ["o3", "mp25", "mp10", "co"],  "tempo": TEMPO_HORA,                "usar_log": True},
    "no2":  {"pol_pred": ["o3", "mp10", "co"],          "tempo": TEMPO_HORA + TEMPO_SEMANA, "usar_log": False},
    "mp25": {"pol_pred": ["o3", "no", "mp10", "co"],    "tempo": TEMPO_HORA + TEMPO_SEMANA, "usar_log": True},
    "mp10": {"pol_pred": ["no2", "mp25", "co"],         "tempo": TEMPO_HORA,                "usar_log": True},
    "co":   {"pol_pred": ["no", "no2", "mp25", "mp10"], "tempo": TEMPO_HORA,                "usar_log": False},
}


def avaliar_metricas(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    mask_pos = y_true > 0
    mape = 100.0 * mean_absolute_percentage_error(y_true[mask_pos], y_pred[mask_pos])
    return r2, rmse, mape


def comprimentos_blocos_na(serie):
    na = serie.isna()
    blocos = (na != na.shift()).cumsum()
    return serie[na].groupby(blocos[na]).size().tolist()


def criar_mascara_blocos(valid_row, comprimentos, frac_val=0.20, seed=42):
    rng = np.random.default_rng(seed)
    n = len(valid_row)
    mask = np.zeros(n, dtype=bool)
    alvo_n = int(frac_val * valid_row.sum())
    tentativas = 0
    while mask.sum() < alvo_n and tentativas < 15000:
        tentativas += 1
        L = int(rng.choice(comprimentos))
        s = int(rng.integers(1, n - L - 1))
        if valid_row[s - 1 : s + L + 1].all() and not mask[s - 1 : s + L + 1].any():
            mask[s : s + L] = True
    return mask


def montar_X(df_base, pol_pred, tempo_cols, usar_log):
    X_df = df_base[pol_pred + tempo_cols].copy()
    if usar_log:
        for p in pol_pred:
            X_df[p] = np.log1p(np.clip(X_df[p], 0, None))
    return X_df


def transformar_y(y, usar_log):
    return np.log1p(np.clip(y, 0, None)) if usar_log else y.astype(float)


def reverter_y(y_t, usar_log):
    return np.clip(np.expm1(y_t), 0, None) if usar_log else np.clip(y_t, 0, None)


def escolher_alpha_ridge(X_tr, y_tr_orig, dias_tr, usar_log):
    alphas = np.logspace(-2, 3, 26)
    y_t = transformar_y(y_tr_orig, usar_log)
    splits = list(GroupKFold(n_splits=5).split(X_tr, y_t, dias_tr))

    melhor_alpha, melhor_rmse = 1.0, np.inf
    for alpha in alphas:
        rmses = []
        for ti, vi in splits:
            pipe = Pipeline([("padronizacao", StandardScaler()), ("ridge", Ridge(alpha=float(alpha)))])
            pipe.fit(X_tr[ti], y_t[ti])
            pred = reverter_y(pipe.predict(X_tr[vi]), usar_log)
            rmses.append(root_mean_squared_error(y_tr_orig[vi], pred))
        rmse_medio = float(np.mean(rmses))
        if rmse_medio < melhor_rmse:
            melhor_rmse = rmse_medio
            melhor_alpha = float(alpha)
    return melhor_alpha


def escolher_peso_residual(X_df, y_full, tr_mask, alpha, usar_log, comprimentos, seed=100):
    pesos = [0.0, 0.25, 0.50, 0.75, 1.0]
    rmses_w = {w: [] for w in pesos}
    ok_x = X_df.notna().all(axis=1).values
    y_full_t = transformar_y(y_full, usar_log)

    for rep in range(5):
        iv = criar_mascara_blocos(tr_mask, comprimentos, frac_val=0.18, seed=seed + rep)
        it = tr_mask & (~iv)
        if iv.sum() < 15:
            continue

        pipe = Pipeline([("padronizacao", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
        pipe.fit(X_df.loc[it].values, y_full_t[it])

        pred_t = np.full(len(X_df), np.nan)
        pred_t[ok_x] = pipe.predict(X_df.loc[ok_x].values)

        resid = pd.Series(np.nan, index=X_df.index)
        resid.iloc[it] = y_full_t[it] - pred_t[it]
        resid_int = np.nan_to_num(resid.interpolate(method="time", limit=6).values[iv], nan=0.0)

        for w in pesos:
            pred_orig = reverter_y(pred_t[iv] + w * resid_int, usar_log)
            rmses_w[w].append(root_mean_squared_error(y_full[iv], pred_orig))

    medias = {w: float(np.mean(v)) for w, v in rmses_w.items() if v}
    return min(medias, key=medias.get)


def main():
    # 1. Carregar dados e criar variáveis cíclicas de hora e dia da semana
    dados = pd.read_csv("poluentes_horário.csv", parse_dates=["data"], index_col="data").sort_index()
    poluentes = list(dados.columns)

    horas = dados.index.hour.values
    dia_sem = dados.index.day_of_week.values
    tempo = pd.DataFrame({
        "hora_sen1": np.sin(2 * np.pi * horas / 24.0),
        "hora_cos1": np.cos(2 * np.pi * horas / 24.0),
        "hora_sen2": np.sin(4 * np.pi * horas / 24.0),
        "hora_cos2": np.cos(4 * np.pi * horas / 24.0),
        "dia_sem_sen": np.sin(2 * np.pi * dia_sem / 7.0),
        "dia_sem_cos": np.cos(2 * np.pi * dia_sem / 7.0),
    }, index=dados.index)
    df = pd.concat([dados, tempo], axis=1)

    # 2. Validação em blocos contíguos (1–6h)
    blocos_reais = {c: comprimentos_blocos_na(dados[c]) for c in poluentes}
    valid_no_no2 = df[poluentes].notna().all(axis=1).values
    mask_val_no_no2 = criar_mascara_blocos(valid_no_no2, blocos_reais["no"], frac_val=0.20, seed=RANDOM_STATE)
    dias = df.index.date

    resultados = []
    hiperparams = {}

    for idx, alvo in enumerate(poluentes):
        cfg = CONFIG_POLUENTES[alvo]
        pol_pred, tempo_cols, usar_log = cfg["pol_pred"], cfg["tempo"], cfg["usar_log"]

        X_df = montar_X(df, pol_pred, tempo_cols, usar_log)
        y_full = df[alvo].values
        valid_row = df[[alvo] + pol_pred].notna().all(axis=1).values

        val_mask = (
            mask_val_no_no2.copy()
            if alvo in ("no", "no2")
            else criar_mascara_blocos(valid_row, blocos_reais[alvo], frac_val=0.20, seed=RANDOM_STATE + idx + 1)
        )
        tr_mask = valid_row & (~val_mask)

        alpha_star = escolher_alpha_ridge(X_df.loc[tr_mask].values, y_full[tr_mask], dias[tr_mask], usar_log)
        w_star = escolher_peso_residual(X_df, y_full, tr_mask, alpha_star, usar_log, blocos_reais[alvo], seed=200 + idx * 10)
        hiperparams[alvo] = (alpha_star, w_star)

        y_tr_t = transformar_y(y_full[tr_mask], usar_log)
        pipe = Pipeline([("padronizacao", StandardScaler()), ("ridge", Ridge(alpha=alpha_star))])
        pipe.fit(X_df.loc[tr_mask].values, y_tr_t)

        ok_x = X_df.notna().all(axis=1).values
        pred_t = np.full(len(df), np.nan)
        pred_t[ok_x] = pipe.predict(X_df.loc[ok_x].values)

        resid = pd.Series(np.nan, index=df.index)
        resid.iloc[tr_mask] = y_tr_t - pred_t[tr_mask]
        resid_int = np.nan_to_num(resid.interpolate(method="time", limit=6).values[val_mask], nan=0.0)

        pred_val = reverter_y(pred_t[val_mask] + w_star * resid_int, usar_log)
        r2, rmse, mape = avaliar_metricas(y_full[val_mask], pred_val)

        resultados.append({
            "Poluente": alvo,
            "R²": round(r2, 3),
            "RMSE (µg/m³)": round(rmse, 2),
            "MAPE (%)": round(mape, 1),
        })

    print("=== Resultados na Validação (Blocos 1–6h) ===")
    print(pd.DataFrame(resultados).to_string(index=False))

    # 3. Reconstrução final das falhas reais e exportação do CSV
    df_rec = dados.copy()
    todas_tempo = TEMPO_HORA + TEMPO_SEMANA

    for alvo in poluentes:
        cfg = CONFIG_POLUENTES[alvo]
        pol_pred, tempo_cols, usar_log = cfg["pol_pred"], cfg["tempo"], cfg["usar_log"]
        alpha, w_star = hiperparams[alvo]
        outros_perm = [p for p in poluentes if p not in ("no", "no2")] if alvo in ("no", "no2") else [p for p in poluentes if p != alvo]

        X_df = montar_X(df, pol_pred, tempo_cols, usar_log)
        y_full_t = transformar_y(df[alvo].values, usar_log)
        mask_fit = df[[alvo] + pol_pred].notna().all(axis=1).values

        pipe_main = Pipeline([("padronizacao", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
        pipe_main.fit(X_df.loc[mask_fit].values, y_full_t[mask_fit])

        ok_main = X_df.notna().all(axis=1).values
        pred_t = np.full(len(df), np.nan)
        pred_t[ok_main] = pipe_main.predict(X_df.loc[ok_main].values)

        resid = pd.Series(np.nan, index=df.index)
        resid.iloc[mask_fit] = y_full_t[mask_fit] - pred_t[mask_fit]
        resid_int = resid.interpolate(method="time", limit=6).values

        cache_fb = {}
        for i_row in np.where(dados[alvo].isna().values)[0]:
            if ok_main[i_row]:
                r_val = 0.0 if np.isnan(resid_int[i_row]) else resid_int[i_row]
                val = float(reverter_y(np.array([pred_t[i_row] + w_star * r_val]), usar_log)[0])
            else:
                pol_disp = tuple(p for p in outros_perm if pd.notna(df.iloc[i_row][p]))
                if pol_disp not in cache_fb:
                    X_fb = montar_X(df, list(pol_disp), todas_tempo, usar_log)
                    m_fb = df[[alvo] + list(pol_disp)].notna().all(axis=1).values
                    p_fb = Pipeline([("padronizacao", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
                    p_fb.fit(X_fb.loc[m_fb].values, y_full_t[m_fb])
                    ok_fb = X_fb.notna().all(axis=1).values
                    pr_fb = np.full(len(df), np.nan)
                    pr_fb[ok_fb] = p_fb.predict(X_fb.loc[ok_fb].values)
                    res_fb = pd.Series(np.nan, index=df.index)
                    res_fb.iloc[m_fb] = y_full_t[m_fb] - pr_fb[m_fb]
                    cache_fb[pol_disp] = (pr_fb, res_fb.interpolate(method="time", limit=6).values)
                pr_fb, res_fb_int = cache_fb[pol_disp]
                r_val = 0.0 if np.isnan(res_fb_int[i_row]) else res_fb_int[i_row]
                val = float(reverter_y(np.array([pr_fb[i_row] + w_star * r_val]), usar_log)[0])
            df_rec.iloc[i_row, df_rec.columns.get_loc(alvo)] = round(val, 2)

    assert int(df_rec.isna().sum().sum()) == 0 and (df_rec.values >= 0).all()
    df_rec.to_csv("poluentes_horário_reconstruido.csv", encoding="utf-8")
    print("\nArquivo salvo com 0 NaNs: poluentes_horário_reconstruido.csv")


if __name__ == "__main__":
    main()
