# App Dengue Perú: indicadores y pronóstico exploratorio

Prototipo del proyecto de Tutoría (Tecsup, C28-A). Reproduce en pandas la lógica del notebook
`dengue_avance3` de Databricks (Bronze → Silver → Gold → Ridge vs. Baseline Naive).

## Uso local
```bash
pip install -r requirements.txt
streamlit run app.py
```
1. Sube el CSV de vigilancia de dengue del CDC Perú (separador `;`, 14 columnas).
2. (Opcional) Sube el CSV de población del INEI; si no, se usa `data/poblacion_inei_2018_2026.csv`.
3. Revisa las pestañas: Calidad, Evolución, Departamentos, Ranking y Pronóstico.

## Despliegue
Subir esta carpeta a un repositorio de GitHub y desplegarla en Streamlit Community Cloud
(archivo principal: `app.py`). No subir el CSV de casos al repositorio.

## Verificación
Con el archivo 2000–2024 y el periodo 2018–2024 la app reproduce las cifras del informe:
704 097 registros, incidencia 2024 = 815,23 por 100 000 hab., Ridge WAPE = 16,584 % y
Naive WAPE = 20,745 % en la prueba 2024.
