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
    """Lee el CSV del CDC (separador ';' o ',', UTF-8) y valida que tenga las columnas esperadas."""
    # El CDC publicó el archivo 2000-2024 con ';' y el 2000-2025 con ',' (y la columna extra tipo_dx)
    if hasattr(archivo, "read"):
        inicio = archivo.read(4096); archivo.seek(0)
        if isinstance(inicio, bytes):
            inicio = inicio.decode("utf-8-sig", errors="ignore")
    else:
        with open(archivo, encoding="utf-8-sig", errors="ignore") as fh:
            inicio = fh.read(4096)
    cabecera = inicio.splitlines()[0] if inicio else ""
    sep = ";" if cabecera.count(";") > cabecera.count(",") else ","
    raw = pd.read_csv(archivo, sep=sep, dtype=str, encoding="utf-8-sig")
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


# ---------------- Fase 2, paso 1: pronóstico a h semanas con rango de error ----------------
def _features(semanal: pd.DataFrame, h: int) -> pd.DataFrame:
    """Mismas variables del Avance 3; objetivo = casos de la semana t+h."""
    df = semanal[~semanal["cod_dep"].isin(EXCLUIR_ML)].sort_values(["cod_dep", "anio", "semana"]).reset_index(drop=True)
    df["t"] = df.groupby("cod_dep").cumcount()
    g = df.groupby("cod_dep")["casos"]
    df["lag_1"], df["lag_2"], df["lag_4"] = g.shift(1), g.shift(2), g.shift(4)
    df["ma_4"] = g.transform(lambda x: x.rolling(4).mean())
    df["sem_sin"] = np.sin(2 * np.pi * df["semana"] / 52)
    df["sem_cos"] = np.cos(2 * np.pi * df["semana"] / 52)
    gd = df.groupby("cod_dep")
    df["target"] = g.shift(-h)
    df["anio_target"] = gd["anio"].shift(-h)
    df["semana_target"] = gd["semana"].shift(-h)
    return df


def _ajustar_ridge(tr: pd.DataFrame, alpha: float = 0.1):
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["cod_dep"])])
    return Pipeline([("pre", pre), ("m", Ridge(alpha=alpha))]).fit(tr[NUM + ["cod_dep"]], tr["target"])


def _cuantiles_moviles(hist_t: np.ndarray, hist_res: np.ndarray, t0: int, ventana: int, nivel: float):
    """Cuantiles de los errores (escala log) de las últimas `ventana` semanas ya conocidas en t0."""
    m = (hist_t <= t0) & (hist_t > t0 - ventana)
    r = hist_res[m] if m.sum() >= 20 else hist_res[hist_t <= t0]
    a = (1 - nivel) / 2
    return np.quantile(r, [a, 1 - a])


def pronostico_rango(semanal: pd.DataFrame, anio_prueba: int, h: int = 1, nivel: float = 0.80,
                     ventana: int = 26, alpha: float = 0.1):
    """Ridge a h semanas + rango (conformal móvil en escala log). Entrena hasta anio_prueba-2;
    los errores del año anterior y de las semanas ya conocidas del año de prueba definen el rango."""
    df = _features(semanal, h)
    f = df.dropna(subset=["lag_1", "lag_2", "lag_4", "ma_4", "target", "anio_target"]).copy()
    tr = f[f["anio_target"] <= anio_prueba - 2]
    cal = f[f["anio_target"] == anio_prueba - 1].copy()
    te = f[f["anio_target"] == anio_prueba].copy()
    if len(tr) == 0 or len(cal) == 0 or len(te) == 0:
        raise ValueError("Se necesitan al menos tres años (entrenamiento, calibración y prueba).")
    modelo = _ajustar_ridge(tr, alpha)
    for x in (cal, te):
        x["ridge"] = np.clip(modelo.predict(x[NUM + ["cod_dep"]]), 0, None)
        x["res"] = np.log1p(x["target"]) - np.log1p(x["ridge"])
    hist = pd.concat([cal, te])
    hist_t, hist_res = (hist["t"] + h).to_numpy(), hist["res"].to_numpy()
    q = np.array([_cuantiles_moviles(hist_t, hist_res, t0, ventana, nivel) for t0 in te["t"].to_numpy()])
    te["limite_inf"] = np.clip(np.expm1(np.log1p(te["ridge"]) + q[:, 0]), 0, None)
    te["limite_sup"] = np.expm1(np.log1p(te["ridge"]) + q[:, 1])
    te["naive"] = te["casos"]
    dentro = (te["target"] >= te["limite_inf"]) & (te["target"] <= te["limite_sup"])
    res = pd.DataFrame([
        {"modelo": "Ridge", **metricas(te.target, te.ridge),
         f"cobertura rango {int(nivel * 100)} % (%)": float(dentro.mean() * 100)},
        {"modelo": "Baseline Naive", **metricas(te.target, te.naive),
         f"cobertura rango {int(nivel * 100)} % (%)": np.nan},
    ]).round(3)
    return res, te


def pronostico_proximas(semanal: pd.DataFrame, horizontes=(1, 2), nivel: float = 0.80,
                        ventana: int = 26, alpha: float = 0.1) -> pd.DataFrame:
    """Pronóstico operativo desde la última semana con datos, por departamento, con rango.
    Entrena con todos los años menos el último; el último año se usa para medir el error reciente."""
    ultimo = int(semanal["anio"].max())
    sem_ult = int(semanal.loc[semanal["anio"] == ultimo, "semana"].max())
    salida = []
    for h in horizontes:
        df = _features(semanal, h)
        f = df.dropna(subset=["lag_1", "lag_2", "lag_4", "ma_4", "target", "anio_target"]).copy()
        tr = f[f["anio_target"] <= ultimo - 1]
        cal = f[f["anio_target"] == ultimo].copy()
        if len(tr) == 0 or len(cal) == 0:
            raise ValueError("Se necesitan al menos dos años de datos para el pronóstico de las próximas semanas.")
        modelo = _ajustar_ridge(tr, alpha)
        cal["res"] = np.log1p(cal["target"]) - np.log1p(np.clip(modelo.predict(cal[NUM + ["cod_dep"]]), 0, None))
        ql, qh = _cuantiles_moviles((cal["t"] + h).to_numpy(), cal["res"].to_numpy(),
                                    int(cal["t"].max() + h), ventana, nivel)
        actual = df[(df["anio"] == ultimo) & (df["semana"] == sem_ult)].dropna(subset=["lag_1", "lag_2", "lag_4", "ma_4"])
        p = np.clip(modelo.predict(actual[NUM + ["cod_dep"]]), 0, None)
        salida.append(pd.DataFrame({
            "departamento": actual["departamento"].values, "horizonte_semanas": h,
            "ultima_semana_con_datos": f"{ultimo}-S{sem_ult:02d}", "casos_ultima_semana": actual["casos"].values,
            "pronostico": p.round(0), "limite_inf": np.clip(np.expm1(np.log1p(p) + ql), 0, None).round(0),
            "limite_sup": np.expm1(np.log1p(p) + qh).round(0)}))
    return pd.concat(salida).sort_values(["horizonte_semanas", "pronostico"], ascending=[True, False])


# ---------------------------------------------------------------------------
# Ejemplo de clima (prueba de concepto; NO se usa en el pronóstico)
# ---------------------------------------------------------------------------
# Ciudad de referencia por código de departamento (ubigeo). Donde la capital está en
# la sierra se usa una ciudad de selva o costa con dengue del mismo departamento.
CIUDADES_CLIMA = {
    "01": ("Bagua", -5.64, -78.53), "02": ("Chimbote", -9.07, -78.59),
    "03": ("Abancay", -13.63, -72.88), "04": ("Arequipa", -16.40, -71.54),
    "05": ("Ayacucho", -13.16, -74.22), "06": ("Jaén", -5.71, -78.81),
    "07": ("Callao", -12.05, -77.12), "08": ("Quillabamba", -12.86, -72.69),
    "10": ("Tingo María", -9.30, -76.00), "11": ("Ica", -14.07, -75.73),
    "12": ("La Merced", -11.05, -75.33), "13": ("Trujillo", -8.11, -79.03),
    "14": ("Chiclayo", -6.77, -79.84), "15": ("Lima", -12.05, -77.04),
    "16": ("Iquitos", -3.75, -73.25), "17": ("Puerto Maldonado", -12.59, -69.19),
    "18": ("Moquegua", -17.19, -70.94), "19": ("Oxapampa", -10.58, -75.40),
    "20": ("Piura", -5.19, -80.63), "21": ("Puno", -15.84, -70.02),
    "22": ("Tarapoto", -6.49, -76.37), "24": ("Tumbes", -3.57, -80.45),
    "25": ("Pucallpa", -8.38, -74.55),
}


def clima_semanal(lat: float, lon: float, anio: int) -> pd.DataFrame:
    """Descarga el clima diario de un año (ERA5, vía la API gratuita de Open-Meteo) y lo
    resume por semana: lluvia total (mm) y temperatura media (°C).
    La semana se aproxima como bloques de 7 días desde el 1 de enero (no es la semana
    epidemiológica exacta del MINSA)."""
    import json
    import urllib.request
    url = ("https://archive-api.open-meteo.com/v1/archive"
           f"?latitude={lat}&longitude={lon}&start_date={anio}-01-01&end_date={anio}-12-31"
           "&daily=precipitation_sum,temperature_2m_mean&timezone=America%2FLima")
    with urllib.request.urlopen(url, timeout=30) as r:
        d = json.load(r)["daily"]
    dia = pd.DataFrame({"fecha": pd.to_datetime(d["time"]),
                        "lluvia_mm": d["precipitation_sum"],
                        "temp_c": d["temperature_2m_mean"]})
    dia["semana"] = ((dia["fecha"].dt.dayofyear - 1) // 7 + 1).clip(upper=52)
    return (dia.groupby("semana", as_index=False)
               .agg(lluvia_mm=("lluvia_mm", "sum"), temp_c=("temp_c", "mean"))
               .round(1))


def correlacion_rezagos(casos_clima: pd.DataFrame, max_rezago: int = 8) -> pd.DataFrame:
    """Correlación entre los casos de una semana y la lluvia / temperatura de k semanas antes.
    Un valor alto con rezago de varias semanas sugiere que el clima "anticipa" los casos."""
    filas = []
    for k in range(max_rezago + 1):
        filas.append({"semanas_antes": k,
                      "corr_lluvia": casos_clima["casos"].corr(casos_clima["lluvia_mm"].shift(k)),
                      "corr_temperatura": casos_clima["casos"].corr(casos_clima["temp_c"].shift(k))})
    return pd.DataFrame(filas).round(2)
