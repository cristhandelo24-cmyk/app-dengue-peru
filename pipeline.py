"""Pipeline del proyecto (misma lógica que el notebook dengue_avance3 de Databricks, en pandas).

Bronze -> Silver -> Gold -> pronóstico Ridge vs Baseline Naive.
"""
import io
import numpy as np
import pandas as pd

COLUMNAS_CDC = ["departamento", "provincia", "distrito", "localidad", "enfermedad", "ano", "semana",
                "diagnostic", "diresa", "ubigeo", "localcod", "edad", "tipo_edad", "sexo"]
COLS_DUP = ["anio", "semana", "ubigeo", "edad", "tipo_edad", "sexo", "dx"]
EXCLUIR_ML = ["03", "04", "18"]          # Apurímac, Arequipa y Moquegua: muy pocos casos
NUM = ["casos", "lag_1", "lag_2", "lag_4", "ma_4", "sem_sin", "sem_cos"]


# ---------------- Bronze ----------------
def leer_dengue(archivo) -> pd.DataFrame:
    """Lee el CSV del CDC (separador ';', UTF-8) y valida que tenga las 14 columnas esperadas."""
    raw = pd.read_csv(archivo, sep=";", dtype=str, encoding="utf-8-sig")
    raw.columns = [c.strip().lower() for c in raw.columns]
    faltan = [c for c in COLUMNAS_CDC if c not in raw.columns]
    if faltan:
        raise ValueError(f"El archivo no tiene el formato del CDC. Faltan columnas: {', '.join(faltan)}")
    return raw


def leer_poblacion(archivo) -> pd.DataFrame:
    """Lee el cuadro del INEI (CSV derivado del XLSX) y devuelve población departamental 2018-2026."""
    anios = list(range(2018, 2027))
    pdf = pd.read_csv(archivo, header=None, skiprows=6, usecols=range(11), dtype=str, encoding="utf-8",
                      names=["ubigeo", "nombre"] + [f"p{y}" for y in anios])

    def a_num(x):
        if pd.isna(x):
            return np.nan
        t = str(x).replace(".", "").replace(",", "").replace(" ", "")
        return float(t) if t.isdigit() else np.nan

    for y in anios:
        pdf[f"p{y}"] = pdf[f"p{y}"].map(a_num)
    pdf["ubigeo"] = pdf["ubigeo"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
    pdf = pdf[pdf["ubigeo"].str.fullmatch(r"\d{6}")]
    dist = pdf[~pdf["ubigeo"].str.endswith("00")]
    largo = dist.melt(id_vars="ubigeo", value_vars=[f"p{y}" for y in anios], var_name="anio", value_name="poblacion")
    largo["anio"] = largo["anio"].str[1:].astype(int)
    largo = largo[largo["poblacion"] > 0]
    largo["cod_dep"] = largo["ubigeo"].str[:2]
    return largo.groupby(["cod_dep", "anio"], as_index=False)["poblacion"].sum()


# ---------------- Silver ----------------
def construir_silver(raw: pd.DataFrame, anio_ini: int, anio_fin: int):
    s = pd.DataFrame({
        "anio": pd.to_numeric(raw["ano"], errors="coerce"),
        "semana": pd.to_numeric(raw["semana"], errors="coerce"),
        "departamento": raw["departamento"].str.strip().str.upper(),
        "ubigeo": raw["ubigeo"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6),
        "edad": pd.to_numeric(raw["edad"], errors="coerce"),
        "tipo_edad": raw["tipo_edad"].str.strip().str.upper(),
        "sexo": raw["sexo"].str.strip().str.upper(),
        "dx": raw["diagnostic"].str.strip().str.upper(),
    })
    s["edad_anios"] = np.select([s.tipo_edad == "A", s.tipo_edad == "M", s.tipo_edad == "D"],
                                [s.edad, s.edad / 12, s.edad / 365], np.nan)
    n_bronze = len(s)
    per = s[s["anio"].between(anio_ini, anio_fin)].copy()
    ok_sem = per["semana"].between(1, 53)
    ok_ubi = per["ubigeo"].str.fullmatch(r"(0[1-9]|1[0-9]|2[0-5])\d{4}")
    silver = per[ok_sem & ok_ubi].copy()
    silver["cod_dep"] = silver["ubigeo"].str[:2]
    ok_edad = silver["edad_anios"].between(0, 110)
    silver.loc[~ok_edad, "edad_anios"] = np.nan
    silver["grupo_edad"] = np.select(
        [silver.edad_anios.isna(), silver.edad_anios < 12, silver.edad_anios < 18, silver.edad_anios < 30,
         silver.edad_anios < 60], ["Sin dato", "0-11", "12-17", "18-29", "30-59"], "60+")
    silver["diagnostico"] = silver["dx"].map({"A97.0": "Dengue sin signos de alarma",
                                              "A97.1": "Dengue con signos de alarma",
                                              "A97.2": "Dengue grave"}).fillna("No clasificado")
    rawp = raw.loc[per.index]
    calidad = pd.DataFrame([
        ("Registros cargados (Bronze)", n_bronze),
        (f"Fuera del periodo {anio_ini}-{anio_fin}", n_bronze - len(per)),
        ("Semana epidemiológica inválida", int((~ok_sem).sum())),
        ("Ubigeo inválido", int((~ok_ubi.fillna(False)).sum())),
        ("Registros en Silver", len(silver)),
        ("Edad nula o fuera de 0-110 años (se conserva el caso)", int((~ok_edad).sum())),
        ("Coinciden en 7 atributos clave", int(len(silver) - len(silver.drop_duplicates(COLS_DUP)))),
        ("Idénticos en todas las columnas", int(len(rawp) - len(rawp.drop_duplicates()))),
    ], columns=["control", "registros"])
    return silver, calidad


# ---------------- Gold ----------------
def construir_gold(silver: pd.DataFrame, pob: pd.DataFrame):
    nombres = silver.groupby("cod_dep")["departamento"].agg(lambda x: x.mode()[0])
    deps = sorted(silver["cod_dep"].unique())
    anios = sorted(silver["anio"].unique())
    grid = pd.MultiIndex.from_product([deps, anios], names=["cod_dep", "anio"]).to_frame(index=False)
    c = silver.groupby(["cod_dep", "anio"]).size().rename("casos").reset_index()
    anual = grid.merge(c, how="left").fillna({"casos": 0}).merge(pob, on=["cod_dep", "anio"], how="left")
    anual["departamento"] = anual["cod_dep"].map(nombres)
    anual["incidencia_100k"] = (anual["casos"] * 1e5 / anual["poblacion"]).round(2)
    anual = anual.sort_values(["cod_dep", "anio"])
    prev = anual.groupby("cod_dep")["casos"].shift(1)
    anual["variacion_pct"] = np.where(prev > 0, ((anual["casos"] - prev) / prev * 100).round(1), np.nan)

    maxsem = silver.groupby("anio")["semana"].max()
    cal = pd.concat([pd.DataFrame({"cod_dep": d, "anio": a, "semana": range(1, int(maxsem[a]) + 1)})
                     for d in deps for a in anios])
    cw = silver.groupby(["cod_dep", "anio", "semana"]).size().rename("casos").reset_index()
    semanal = (cal.merge(cw, how="left").fillna({"casos": 0})
               .sort_values(["cod_dep", "anio", "semana"]).reset_index(drop=True))
    semanal["departamento"] = semanal["cod_dep"].map(nombres)
    pers = (semanal.assign(pos=semanal.casos > 0)
            .groupby(["cod_dep", "anio"], as_index=False)["pos"].sum()
            .rename(columns={"pos": "semanas_con_casos"}))
    anual = anual.merge(pers, on=["cod_dep", "anio"])
    return anual, semanal


def ranking(anual: pd.DataFrame, anio: int, pesos=(0.40, 0.35, 0.25)):
    """Ranking exploratorio: percentiles CUME_DIST de incidencia, variación y persistencia."""
    rk = anual[anual["anio"] == anio].copy()

    def cume(x):
        return x.apply(lambda v: (x <= v).sum() / len(x))

    rk["pr_inc"] = cume(rk["incidencia_100k"])
    calc = rk["variacion_pct"].notna()
    rk["pr_var"] = 0.0
    if calc.any():
        rk.loc[calc, "pr_var"] = cume(rk.loc[calc, "variacion_pct"])
    rk["pr_per"] = cume(rk["semanas_con_casos"])
    rk["puntaje"] = (pesos[0] * rk.pr_inc + pesos[1] * rk.pr_var + pesos[2] * rk.pr_per).round(3)
    rk["nivel"] = np.where(rk.puntaje >= 0.67, "Alta", np.where(rk.puntaje >= 0.33, "Media", "Baja"))
    return rk.sort_values("puntaje", ascending=False)[
        ["departamento", "casos", "incidencia_100k", "variacion_pct", "semanas_con_casos", "puntaje", "nivel"]]


# ---------------- Pronóstico ----------------
def metricas(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return {"MAE": float(np.mean(np.abs(y - p))), "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
            "WAPE (%)": float(np.abs(y - p).sum() / y.sum() * 100) if y.sum() > 0 else np.nan}


def pronostico(semanal: pd.DataFrame, anio_prueba: int, alpha: float = 0.1):
    """Ridge (alpha 0,1) entrenado con los años anteriores a anio_prueba-1, comparado con Baseline Naive."""
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    df = semanal[~semanal["cod_dep"].isin(EXCLUIR_ML)].sort_values(["cod_dep", "anio", "semana"]).reset_index(drop=True)
    g = df.groupby("cod_dep")["casos"]
    df["lag_1"], df["lag_2"], df["lag_4"] = g.shift(1), g.shift(2), g.shift(4)
    df["ma_4"] = g.transform(lambda x: x.rolling(4).mean())
    df["sem_sin"] = np.sin(2 * np.pi * df["semana"] / 52)
    df["sem_cos"] = np.cos(2 * np.pi * df["semana"] / 52)
    df["target"] = g.shift(-1)
    df["anio_target"] = df.groupby("cod_dep")["anio"].shift(-1)
    f = df.dropna(subset=["lag_1", "lag_2", "lag_4", "ma_4", "target", "anio_target"])
    tr = f[f["anio_target"] <= anio_prueba - 2]       # p. ej. prueba 2024 -> entrenamiento hasta 2022
    te = f[f["anio_target"] == anio_prueba]
    if len(tr) == 0 or len(te) == 0:
        raise ValueError("No hay suficientes años para entrenar y probar el modelo.")
    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["cod_dep"])])
    modelo = Pipeline([("pre", pre), ("m", Ridge(alpha=alpha))]).fit(tr[NUM + ["cod_dep"]], tr["target"])
    te = te.copy()
    te["ridge"] = np.clip(modelo.predict(te[NUM + ["cod_dep"]]), 0, None)
    te["naive"] = te["casos"]
    te["semana_pronosticada"] = np.where(te["semana"] >= 52, 1, te["semana"] + 1)
    res = pd.DataFrame([{"modelo": "Ridge", **metricas(te.target, te.ridge)},
                        {"modelo": "Baseline Naive", **metricas(te.target, te.naive)}]).round(3)
    return res, te
