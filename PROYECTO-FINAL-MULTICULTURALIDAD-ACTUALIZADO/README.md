# Vitalidad de las lenguas indígenas de México · Multiculturalidad

Trabajo final de la categoría **Multiculturalidad**. El tablero muestra cómo cambió el número de hablantes de **67 lenguas indígenas** entre 2010 y 2020, agrupa las lenguas en perfiles según su estructura demográfica, estima con un Random Forest cuáles perdieron hablantes entre 2015 y 2020 y permite pedir a Groq propuestas de fortalecimiento lingüístico. También genera un reporte PDF por lengua.

## Datos

Las tablas provienen de la base **Población de habla indígena** del INALI en datos.gob.mx (datos censales de INEGI) y están en la carpeta `datos/`.

| Archivo | Contenido | Uso |
| --- | --- | --- |
| `pob_indigena_comparativo_censos.csv` | Hablantes de 3 años y más por lengua: Censo 2010, Encuesta Intercensal 2015 y Censo 2020 | Trayectoria y variable objetivo |
| `pob_ind_gedad.csv` | Hablantes por grupo de edad (2020) y familia lingüística | % de 3 a 14 años y de 60 años o más |
| `pob_ind_habesp.csv` | Condición de habla española por sexo | % que no habla español |
| `pob_ind_alf.csv` | Saber leer y escribir por sexo | % que no sabe leer ni escribir |
| `pob_ind_esc2.csv` / `pob_ind_esc.csv` | Escolaridad y asistencia escolar | % sin escolaridad |
| `pob_ind_ent_len.csv` / `pob_ind_ent.csv` | Hablantes por entidad y lengua; totales por entidad | Dispersión territorial y gráficas |
| `plan_apertura_inali.csv` | Plan de apertura de datos del INALI | Descripción de los recursos |

Las lenguas se cruzan por un nombre normalizado (sin acentos, apóstrofos ni espacios), porque el saltillo se escribe distinto entre tablas. Las 67 lenguas del comparativo aparecen en todas las tablas; las filas «no especificado», «otras lenguas indígenas de América» y las «insuficientemente especificadas» no se analizan. El total de hablantes de 2020 (7 328 967) coincide entre la tabla por edad y el comparativo.

[Población de habla indígena (datos.gob.mx)](https://www.datos.gob.mx/dataset/poblacion_habla_indigena) · [INALI en datos.gob.mx](https://www.datos.gob.mx/organization/inali) · [Catálogo de las Lenguas Indígenas Nacionales](https://www.inali.gob.mx/clin-inali/)

## Modelos

**Variable a explicar:** `disminuye` = 1 si los hablantes de 2020 son menos que los de 2015 (26 de 67 lenguas).

**Variables de entrada:** % de hablantes de 3 a 14 años, % de 60 años o más, % que no habla español, % que no sabe leer ni escribir, % sin escolaridad, tamaño en 2015 (log10), número de entidades donde se habla y % de hablantes en su entidad principal.

1. **Perfiles de vitalidad (K-means, 4 grupos).** Usa solo las cinco variables demográficas, sin ver la variable `disminuye`. Después se comprueba cuántas lenguas de cada perfil perdieron hablantes.
2. **Random Forest.** Clasifica si una lengua disminuyó (300 árboles, profundidad máxima 4). Se compara con una regresión logística y con la clase mayoritaria.

## Validación

Con 67 observaciones no hay una prueba temporal separada. Se usó **validación cruzada estratificada de 5 pliegues repetida 20 veces**; el preprocesamiento no usa información de la variable objetivo.

| Métrica | Random Forest | Regresión logística | Clase mayoritaria |
| --- | ---: | ---: | ---: |
| Accuracy | 59.8 % (± 11.1) | 63.1 % (± 11.2) | 61.2 % |
| Accuracy balanceada | 58.9 % | 64.1 % | 50.0 % |
| F1 macro | 0.572 | 0.617 | – |
| AUC | 0.641 | 0.683 | 0.500 |

| Perfil | Lenguas | Disminuyen | % que disminuye | Mediana de hablantes 2020 |
| --- | ---: | ---: | ---: | ---: |
| 1 · Muy envejecida | 10 | 5 | 50.0 % | 282 |
| 2 · Envejecida | 24 | 13 | 54.2 % | 1 742 |
| 3 · Intermedia | 19 | 7 | 36.8 % | 17 274 |
| 4 · Joven y numerosa | 14 | 1 | 7.1 % | 63 608 |

## Limitaciones

- El Random Forest **no supera de forma clara** a la clase mayoritaria y tiene una variación grande entre particiones. Es un apoyo exploratorio. Los perfiles de vitalidad son el resultado más sólido: casi ninguna lengua del perfil joven disminuye.
- La estructura por edad, el alfabetismo y la escolaridad solo existen para 2020. El modelo describe qué perfil acompaña a una disminución observada y no predice el futuro.
- Se probaron 3 y 4 grupos de K-means y se eligieron 4. Es una decisión exploratoria.
- Los censos de 2010, 2015 y 2020 pueden diferir en metodología y en clasificación de lenguas. Algunas cifras de lenguas muy pequeñas cambian de forma abrupta (por ejemplo, el awakateko pasa de 1 997 a 17 hablantes entre 2010 y 2015), y esos casos conviene revisarlos antes de interpretarlos.
- La probabilidad del modelo sirve para priorizar revisiones y no para decidir políticas sin validación con las comunidades.

## Ejecutar en Windows

Abre PowerShell desde la carpeta extraída, fuera de OneDrive.

```powershell
python -m pip install -r requirements.txt
python entrenar.py
python -m streamlit run app.py
```

El ZIP ya incluye `modelo_lenguas.pkl`, `metricas.json` y `predicciones_lenguas.csv`. Ejecuta `entrenar.py` para repetir la evaluación y generar la evidencia de consola.

## Configurar Groq

Copia `.streamlit/secrets.example.toml` a `.streamlit/secrets.toml` y pega tu [clave de Groq](https://console.groq.com/keys).

```toml
GROQ_API_KEY = ""
```

La app lee `st.secrets["GROQ_API_KEY"]`, lista los modelos activos y elige uno compatible. Sin clave, o si Groq falla, el resto del tablero sigue funcionando. El archivo real de secretos está excluido de Git.

## Personalizar la portada

En `datos.py`, edita el diccionario `PORTADA` (autores, materia, docente, institución y fecha; cada autor va en la lista `autores`). Se usa en la sección «Acerca de» y en la portada del PDF.

## Publicar

1. Crea un repositorio en GitHub, sube los archivos a la rama `main` y comprueba que se incluyan `.gitignore`, `.streamlit/config.toml` y la carpeta `datos/`. No subas `.streamlit/secrets.toml`.
2. En [Streamlit Community Cloud](https://share.streamlit.io/) elige **Create app**, el repositorio, la rama `main` y el archivo `app.py`.
3. En **Advanced settings** pega `GROQ_API_KEY = "tu_clave"` en **Secrets** y selecciona **Deploy**.
4. Abre la URL y prueba una lengua (por ejemplo, **Maya**) y el botón de Groq.
5. Entrega las URL del repositorio y de la app, y usa `GUION_4_MINUTOS.md` para la demo.
