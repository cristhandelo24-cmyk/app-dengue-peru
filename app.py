"""App: Dengue Perú — indicadores y pronóstico exploratorio.

Ejecutar:  streamlit run app.py
"""
from pathlib import Path
import pandas as pd
import streamlit as st

import pipeline as pl

POB_DEFECTO = Path(__file__).parent / "data" / "poblacion_inei_2018_2026.csv"

st.set_page_config(page_title="Dengue Perú: indicadores y pronóstico", layout="wide")
st.title("Dengue en el Perú: indicadores y pronóstico exploratorio")
st.caption("Proyecto de Tutoría (Tecsup, C28-A). Los resultados describen casos notificados; "
           "no son una clasificación oficial de riesgo ni sustituyen la evaluación de las autoridades sanitarias.")

with st.sidebar:
    st.header("1. Datos")
    f_dengue = st.file_uploader("CSV de vigilancia de dengue (formato CDC Perú, separador ';')", type=["csv"])
    f_pob = st.file_uploader("CSV de población INEI (opcional)", type=["csv"])
    st.header("2. Periodo")
    anio_ini, anio_fin = st.slider("Años a analizar", 2000, 2030, (2018, 2024))

if f_dengue is None:
    st.info("Sube el archivo de vigilancia de dengue para ver los resultados. "
            "Debe tener las 14 columnas del conjunto de datos abiertos del CDC Perú.")
    st.stop()


@st.cache_data(show_spinner="Procesando datos…")
def procesar(bytes_dengue, bytes_pob, a0, a1):
    import io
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

t1, t2, t3, t4, t5 = st.tabs(["Calidad", "Evolución", "Departamentos", "Ranking", "Pronóstico"])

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
        st.warning("Se necesitan al menos tres años para entrenar, validar y probar el pronóstico.")
    else:
        anio_p = st.selectbox("Año de prueba", anios[2:][::-1])
        try:
            res, te = pl.pronostico(semanal, int(anio_p))
            st.dataframe(res, hide_index=True)
            dep_p = st.selectbox("Departamento", sorted(te.departamento.unique()), key="dp")
            d = te[te.departamento == dep_p].set_index("semana_pronosticada")[["target", "naive", "ridge"]]
            st.line_chart(d.rename(columns={"target": "Real", "naive": "Baseline Naive", "ridge": "Ridge"}))
            st.download_button("Descargar pronósticos (CSV)",
                               te[["departamento", "anio_target", "semana_pronosticada", "target", "naive", "ridge"]]
                               .to_csv(index=False).encode("utf-8-sig"), "pronosticos.csv", "text/csv")
        except ValueError as e:
            st.error(str(e))
