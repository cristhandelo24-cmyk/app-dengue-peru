# App Dengue Perú: indicadores y pronóstico exploratorio

Prototipo del proyecto de Tutoría (Tecsup, C28-A). Reproduce en pandas la lógica del notebook
`dengue_avance3` de Databricks (Bronze → Silver → Gold → Ridge vs. Baseline Naive) y agrega
la Fase 2, paso 1: pronóstico a 1 y 2 semanas con rango de error del 80 %.

## Enlaces
- App: https://4npxxdhdacsnclcqs63cus.streamlit.app/
- Página web del proyecto: https://cristhandelo24-cmyk.github.io/app-dengue-peru/ (código en `docs/index.html`)

## Uso local
```bash
pip install -r requirements.txt
streamlit run app.py
```
1. Sube el CSV de vigilancia de dengue del CDC Perú. Acepta el archivo 2000–2024 (separador `;`)
   y el 2000–2025 (separador `,`, con la columna `tipo_dx`).
2. (Opcional) Sube el CSV de población del INEI; si no, se usa `data/poblacion_inei_2018_2026.csv`.
3. Revisa las pestañas: Calidad, Evolución, Departamentos, Ranking y Pronóstico.

## Pronóstico con rango (Fase 2, paso 1)
- Mismo Ridge del Avance 3 (rezagos 1, 2 y 4, media móvil de 4 semanas, estacionalidad, departamento).
- Horizontes de 1 y 2 semanas (un modelo directo por horizonte).
- Rango del 80 %: método conformal en escala logarítmica, con los errores de las últimas 26 semanas
  ya conocidas (se adapta al tamaño de cada departamento).
- La pestaña Pronóstico muestra las próximas semanas por departamento y una validación por año
  con la cobertura del rango (% de semanas en que el valor real cayó dentro del rango).

| Horizonte | Año de prueba | WAPE Ridge | WAPE Naive | Cobertura del rango 80 % |
|---|---|---|---|---|
| 1 semana | 2023 | 17,5 % | 20,4 % | 81,2 % |
| 1 semana | 2024 | 16,6 % | 20,7 % | 75,6 % |
| 2 semanas | 2023 | 27,7 % | 33,8 % | 80,2 % |
| 2 semanas | 2024 | 27,8 % | 36,4 % | 71,9 % |

## Despliegue
Repositorio de GitHub desplegado en Streamlit Community Cloud (archivo principal: `app.py`).
No subir el CSV de casos al repositorio.

## Verificación
Con el archivo 2000–2024 y el periodo 2018–2024 la app reproduce las cifras del informe:
704 097 registros, incidencia 2024 = 815,23 por 100 000 hab., Ridge WAPE = 16,584 % y
Naive WAPE = 20,745 % en la prueba 2024.
