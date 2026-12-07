"""App: Dengue Perú — indicadores y pronóstico exploratorio.

Ejecutar:  streamlit run app.py
"""
from pathlib import Path
import pandas as pd
import streamlit as st

import pipeline as pl

_BASE = Path(__file__).parent
# Busca el CSV de población en data/ o en la raíz del repositorio
POB_DEFECTO = next((p for p in [_BASE / "data" / "poblacion_inei_2018_2026.csv", _BASE / "poblacion_inei_2018_2026.csv"]
                    if p.exists()), None)

st.set_page_config(page_title="Dengue Perú: indicadores y pronóstico", layout="wide")
st.title("Dengue en el Perú: indicadores y pronóstico exploratorio")
st.caption("Proyecto de Tutoría (Tecsup, C28-A). Los resultados describen casos notificados; "
           "no son una clasificación oficial de riesgo ni sustituyen la evaluación de las autoridades sanitarias.")

with st.sidebar:
    st.header("1. Datos")
    f_dengue = st.file_uploader("CSV de vigilancia de dengue (formato CDC Perú)", type=["csv"])
    f_pob = st.file_uploader("CSV de población INEI (opcional)", type=["csv"])
    st.header("2. Periodo")
    anio_ini, anio_fin = st.slider("Años a analizar", 2000, 2030, (2018, 2024))

if f_dengue is None:
    st.info("Sube el archivo de vigilancia de dengue para ver los resultados. "
            "Acepta el archivo 2000–2024 y el nuevo 2000–2025 del CDC Perú.")
    st.stop()


@st.cache_data(show_spinner="Procesando datos…")
def procesar(bytes_dengue, bytes_pob, a0, a1):
    import io
    if not bytes_pob and POB_DEFECTO is None:
        raise ValueError("No se encontró el CSV de población del INEI en el repositorio. "
                         "Súbelo en la barra lateral (campo 'CSV de población INEI').")
    raw = pl.leer_dengue(io.BytesIO(bytes_dengue))
    pob = pl.leer_poblacion(io.BytesIO(bytes_pob) if bytes_pob else POB_DEFECTO)
    silver, calidad = pl.construir_silver(raw, a0, a1)
    anual, semanal = pl.construir_gold(silver, pob)
    return silver, calidad, anual, semanal


try:
    silver, calidad, anual, semanal = procesar(f_dengue.getvalue(), f_pob.getvalue() if f_pob else None,
                                               anio_ini, anio_fin)
except ValueError as e:
    st.error(str(e))
    st.stop()

t1, t2, t3, t4, t5, t6 = st.tabs(["Calidad", "Evolución", "Departamentos", "Ranking", "Pronóstico",
                                  "Clima (ejemplo)"])

with t1:
    st.subheader("Controles de calidad")
    st.dataframe(calidad, hide_index=True, width="stretch")
    st.caption("Los registros coincidentes no se eliminan: la fuente no tiene un identificador único de caso.")

with t2:
    nac = anual.groupby("anio", as_index=False).agg(casos=("casos", "sum"), poblacion=("poblacion", "sum"))
    nac["incidencia_100k"] = (nac.casos * 1e5 / nac.poblacion).round(2)
    nac["variacion_pct"] = (nac.casos.pct_change() * 100).round(1)
    c1, c2 = st.columns(2)
    c1.metric("Casos notificados en el periodo", f"{int(nac.casos.sum()):,}".replace(",", " "))
    c2.metric(f"Incidencia {int(nac.anio.max())} (por 100 000 hab.)", f"{nac.incidencia_100k.iloc[-1]:,.2f}")
    st.bar_chart(nac.set_index("anio")["casos"])
    st.dataframe(nac, hide_index=True, width="stretch")
    nw = semanal.groupby(["anio", "semana"], as_index=False)["casos"].sum()
    nw["periodo"] = nw["anio"].astype(str) + "-S" + nw["semana"].astype(str).str.zfill(2)
    st.line_chart(nw.set_index("periodo")["casos"])

with t3:
    anio_sel = st.selectbox("Año", sorted(anual.anio.unique(), reverse=True))
    vista = (anual[anual.anio == anio_sel]
             [["departamento", "casos", "poblacion", "incidencia_100k", "variacion_pct", "semanas_con_casos"]]
             .sort_values("incidencia_100k", ascending=False))
    st.dataframe(vista, hide_index=True, width="stretch")
    dep = st.selectbox("Departamento", sorted(semanal.departamento.unique()))
    serie = semanal[(semanal.departamento == dep) & (semanal.anio == anio_sel)]
    st.line_chart(serie.set_index("semana")["casos"])

with t4:
    anio_rk = st.selectbox("Año del ranking", sorted(anual.anio.unique(), reverse=True), key="rk")
    st.dataframe(pl.ranking(anual, anio_rk), hide_index=True, width="stretch")
    st.caption("Puntaje = 0,40 incidencia + 0,35 variación interanual + 0,25 persistencia (percentiles). "
               "Alta ≥ 0,67; Media ≥ 0,33; Baja < 0,33.")

with t5:
    anios = sorted(anual.anio.unique())
    if len(anios) < 3:
        st.warning("Se necesitan al menos tres años para entrenar, calibrar y probar el pronóstico.")
    else:
        st.subheader("Próximas semanas")
        try:
            prox = pl.pronostico_proximas(semanal)
            st.caption(f"Desde la última semana con datos ({prox.ultima_semana_con_datos.iloc[0]}). "
                       "Rango del 80 %: en la prueba histórica, el valor real cayó dentro del rango "
                       "en la mayoría de semanas (ver validación abajo).")
            h_sel = st.radio("Horizonte", [1, 2], horizontal=True,
                             format_func=lambda h: f"{h} semana" + ("s" if h > 1 else ""))
            st.dataframe(prox[prox.horizonte_semanas == h_sel]
                         .drop(columns=["horizonte_semanas", "ultima_semana_con_datos"])
                         .rename(columns={"casos_ultima_semana": "casos última semana",
                                          "pronostico": "pronóstico", "limite_inf": "mínimo (80 %)",
                                          "limite_sup": "máximo (80 %)"}),
                         hide_index=True, width="stretch")
        except ValueError as e:
            st.error(str(e))

        st.subheader("Validación con años anteriores")
        c1, c2 = st.columns(2)
        anio_p = c1.selectbox("Año de prueba", anios[2:][::-1])
        h_val = c2.selectbox("Semanas de anticipación", [1, 2], key="hval")
        try:
            res, te = pl.pronostico_rango(semanal, int(anio_p), h=int(h_val))
            st.dataframe(res, hide_index=True)
            st.caption("Cobertura = % de semanas en que el valor real cayó dentro del rango del 80 %. "
                       "Lo ideal es que se acerque a 80 %.")
            dep_p = st.selectbox("Departamento", sorted(te.departamento.unique()), key="dp")
            d = (te[te.departamento == dep_p].set_index("semana_target")
                 [["target", "ridge", "limite_inf", "limite_sup", "naive"]]
                 .rename(columns={"target": "Real", "ridge": "Ridge", "limite_inf": "Mínimo (80 %)",
                                  "limite_sup": "Máximo (80 %)", "naive": "Baseline Naive"}))
            st.line_chart(d)
            st.download_button("Descargar pronósticos (CSV)",
                               te[["departamento", "anio_target", "semana_target", "target", "naive", "ridge",
                                   "limite_inf", "limite_sup"]]
                               .to_csv(index=False).encode("utf-8-sig"), "pronosticos.csv", "text/csv")
        except ValueError as e:
            st.error(str(e))


# ---------------------------------------------------------------------------
# Pestaña 6: ejemplo de clima (prueba de concepto; el pronóstico NO usa clima)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Descargando clima de Open-Meteo…")
def clima(lat, lon, anio):
    return pl.clima_semanal(lat, lon, anio)


with t6:
    st.subheader("Ejemplo: ¿la lluvia anticipa los casos de dengue?")
    st.caption("Prueba de concepto. El clima viene de ERA5 (Open-Meteo, gratuito) para una ciudad de "
               "referencia del departamento. El pronóstico de la pestaña anterior todavía NO usa clima.")
    semanal["cod2"] = semanal["cod_dep"].astype(str).str.zfill(2)
    deps_clima = (semanal[semanal["cod2"].isin(pl.CIUDADES_CLIMA)]
                  .drop_duplicates("cod2").set_index("cod2")["departamento"].sort_values())
    c1, c2 = st.columns(2)
    nombre = c1.selectbox("Departamento", list(deps_clima.values),
                          index=list(deps_clima.values).index("PIURA") if "PIURA" in deps_clima.values else 0,
                          key="clima_dep")
    cod = deps_clima[deps_clima == nombre].index[0]
    anios_c = sorted(semanal["anio"].unique(), reverse=True)
    anio_c = c2.selectbox("Año", anios_c, index=anios_c.index(2023) if 2023 in anios_c else 0, key="clima_anio")
    ciudad, lat, lon = pl.CIUDADES_CLIMA[cod]
    try:
        cl = clima(lat, lon, int(anio_c))
    except Exception as e:
        st.warning(f"No se pudo descargar el clima en este momento ({type(e).__name__}). Inténtalo de nuevo.")
        st.stop()
    casos_dep = semanal[(semanal["cod2"] == cod) & (semanal["anio"] == anio_c)][["semana", "casos"]]
    df = casos_dep.merge(cl, on="semana", how="inner")
    st.markdown(f"**Ciudad de referencia:** {ciudad}")
    st.line_chart(df.set_index("semana")[["casos"]], y_label="Casos por semana")
    st.bar_chart(df.set_index("semana")[["lluvia_mm"]], y_label="Lluvia (mm por semana)")
    st.line_chart(df.set_index("semana")[["temp_c"]], y_label="Temperatura media (°C)")
    corr = pl.correlacion_rezagos(df)
    st.markdown("**Correlación entre los casos y el clima de semanas anteriores**")
    st.dataframe(corr.rename(columns={"semanas_antes": "clima de hace (semanas)",
                                      "corr_lluvia": "correlación con lluvia",
                                      "corr_temperatura": "correlación con temperatura"}),
                 hide_index=True)
    mejor = corr.loc[corr["corr_lluvia"].abs().idxmax()]
    st.info(f"En {nombre.title()} ({anio_c}), la lluvia se relaciona más con los casos "
            f"{int(mejor.semanas_antes)} semanas después (correlación {mejor.corr_lluvia:+.2f}). "
            "Correlación no es causa: es una pista para probar el clima en el modelo.")
