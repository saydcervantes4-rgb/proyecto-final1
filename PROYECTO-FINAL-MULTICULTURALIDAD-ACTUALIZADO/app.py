import json

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from groq import APIError, APIStatusError, Groq

from datos import (CARPETA, CLASES, ETIQUETAS, FUENTE, FUENTE_CLIN, FUENTE_DATASET, PORTADA, VARIABLES,
                   edades, entidades_totales, por_entidad, tabla_lenguas)
from reporte import generar_pdf

COLORES = ["#8A3B12", "#C7692B", "#E2A66B", "#4C7A64"]
PRIORIDAD_MODELOS = {"llama-3.1-8b-instant": 0, "llama-3.3-70b-versatile": 1, "openai/gpt-oss-20b": 2}
NO_CHAT = ("whisper", "tts", "guard", "embed", "orpheus", "playai", "moderation")
AREAS = {
    "Educación bilingüe e intercultural": "transmisión de la lengua en escuelas y hogares",
    "Salud y servicios con interpretación": "acceso a servicios de salud y atención en la lengua",
    "Justicia y trámites en lengua indígena": "acceso a trámites e intérpretes y traductores",
    "Medios, tecnología y espacios públicos": "presencia de la lengua en medios, internet y espacios comunitarios",
}
PROMPT = """
Eres analista de políticas lingüísticas en México. Propón acciones preliminares para
fortalecer una lengua indígena a partir de datos del Censo 2020 y de una clasificación
estadística de su estructura demográfica.
Escribe en español, en 300 a 500 palabras y sin tablas ni introducción.
Usa exactamente estos tres encabezados Markdown de nivel 3:
### Prioridad inmediata
### Acción a mediano plazo
### Seguimiento e impacto social
Escribe un párrafo breve por encabezado. En cada uno señala una acción viable,
un posible responsable, las personas beneficiadas y una forma de medir el avance.
Las acciones deben construirse con las comunidades hablantes y respetar su decisión.
Menciona qué datos locales se necesitan validar. Propón diagnósticos y pilotos sujetos
a evidencia. Evita atribuir a la lengua o a sus comunidades carencias, nombres de
instituciones, presupuestos o metas numéricas que no aparezcan en la solicitud.
Los indicadores pueden expresarse como magnitudes por medir. Trata las cifras y la
probabilidad como insumos históricos para priorizar la revisión, no como un pronóstico.
"""

VISTAS = ["Lengua", "Panorama nacional", "Simulador", "Validación del modelo", "Propuestas con Groq"]
SECCIONES = ["Tablero", "Acerca de"]
VERSION = "6 dic 2026 · v7"
VISTAS_CON_LENGUA = ("Lengua", "Simulador", "Propuestas con Groq")

st.set_page_config(page_title="Vitalidad de lenguas indígenas", page_icon="🗣️", layout="wide")


@st.cache_data
def cargar_datos():
    datos = tabla_lenguas().merge(pd.read_csv(CARPETA / "predicciones_lenguas.csv")[["k", "perfil", "prob_disminuye"]], on="k")
    metricas = json.loads((CARPETA / "metricas.json").read_text(encoding="utf-8"))
    return datos.sort_values("pob_2020", ascending=False).reset_index(drop=True), metricas


@st.cache_resource
def cargar_modelo():
    return joblib.load(CARPETA / "modelo_lenguas.pkl")


@st.cache_data
def edades_cache(k):
    return edades(k)


@st.cache_data
def entidades_cache(k):
    return por_entidad(k)


@st.cache_data
def totales_cache():
    return entidades_totales()


@st.cache_data
def pdf_cache(k, propuesta, area, modelo):
    datos, metricas = cargar_datos()
    fila = datos[datos["k"] == k].iloc[0]
    return generar_pdf(fila.to_dict(), edades_cache(k), metricas, propuesta=propuesta, area=area, modelo_usado=modelo)


def consultar_groq(clave, solicitud):
    with Groq(api_key=clave, timeout=20, max_retries=0) as cliente:
        candidatos = [m.id for m in cliente.models.list().data
                      if getattr(m, "active", True) and not any(p in m.id.lower() for p in NO_CHAT)]
        candidatos.sort(key=lambda nombre: (PRIORIDAD_MODELOS.get(nombre, 3), nombre))
        for identificador in candidatos:
            try:
                respuesta = cliente.chat.completions.create(
                    model=identificador,
                    messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": solicitud}],
                    temperature=0.2, max_completion_tokens=1600)
            except APIStatusError as error:
                if error.status_code in (400, 403, 404, 422):
                    continue
                raise
            if not respuesta.choices:
                continue
            opcion = respuesta.choices[0]
            if getattr(opcion, "finish_reason", None) == "length":
                continue
            texto = opcion.message.content
            if texto and texto.strip():
                return texto.strip(), identificador
    raise RuntimeError("Groq no devolvió una propuesta completa con los modelos disponibles.")


def solicitud_para(fila, area):
    cambio = fila["cambio_2015_2020"]
    return (f"Lengua: {fila['lengua']} (familia {fila['familia']}). Área solicitada: {area}, enfocada en {AREAS[area]}.\n"
            f"Hablantes de 3 años y más: {fila['pob_2015']:,.0f} en 2015 y {fila['pob_2020']:,.0f} en 2020 ({cambio:+.1f} %).\n"
            f"Perfil demográfico estimado: {fila['perfil']}. Probabilidad de disminución estimada por el modelo: "
            f"{fila['prob_disminuye'] * 100:.0f} %.\n"
            f"Hablantes de 3 a 14 años: {fila['pct_ninos']:.1f} %. De 60 años o más: {fila['pct_mayores']:.1f} %. "
            f"Sin hablar español: {fila['pct_sin_espanol']:.1f} %. Sin saber leer ni escribir: {fila['pct_no_alfabetas']:.1f} %.\n"
            f"Entidad principal: {fila['entidad_principal']} ({fila['conc_entidad_top']:.0f} % de los hablantes); "
            f"presente en {int(fila['n_entidades'])} entidades.")


def grafica_barras(df, x, y, titulo, color=COLORES[0], orden=None):
    return (alt.Chart(df).mark_bar(color=color).encode(
        x=alt.X(f"{x}:N", sort=orden, title=None), y=alt.Y(f"{y}:Q", title=titulo),
        tooltip=[x, alt.Tooltip(f"{y}:Q", format=",.0f")]).properties(height=280))


def seccion_acerca(metricas):
    st.title(PORTADA["titulo"])
    autores = "\n".join(f"- {nombre}" for nombre in PORTADA["autores"])
    st.markdown(f"**Autores**\n\n{autores}\n\n"
                f"**Materia:** {PORTADA['materia']}\n\n"
                f"**Docente:** {PORTADA['docente']}\n\n"
                f"**Institución:** {PORTADA['institucion']}\n\n"
                f"**Fecha:** {PORTADA['fecha']}")
    st.header("Objetivo")
    st.write("Mostrar cómo cambió el número de hablantes de 67 lenguas indígenas de México entre 2010 y 2020, "
             "reconocer qué estructura demográfica acompaña a las lenguas que pierden hablantes y generar "
             "propuestas preliminares de fortalecimiento lingüístico para revisarlas con las comunidades.")
    st.header("Flujo de análisis")
    st.markdown("1. **Datos:** ocho tablas del INALI (Censo 2010, Encuesta Intercensal 2015 y Censo 2020) cruzadas por lengua.\n"
                "2. **Variables:** edad, español, alfabetismo, escolaridad, tamaño y dispersión territorial.\n"
                "3. **Modelos:** perfiles de vitalidad (K-means) y clasificador Random Forest de disminución 2015-2020.\n"
                "4. **Propuesta:** IA generativa (Groq) con el resultado del modelo.\n"
                "5. **Reporte:** PDF descargable de la lengua elegida.")
    st.header("Random Forest")
    st.write("Es un conjunto de muchos árboles de decisión entrenados con muestras distintas de los datos. Cada árbol vota "
             "y la proporción de votos funciona como probabilidad. Aquí estima si una lengua perdió hablantes entre 2015 y 2020.")
    st.header("IA generativa con Groq")
    st.write("Groq recibe la lengua, sus cifras, el perfil y la probabilidad, y redacta una prioridad inmediata, una acción de "
             "mediano plazo y un indicador de seguimiento. Es un borrador sujeto a validación comunitaria.")
    st.header("Fuentes y tecnologías")
    st.markdown(f"- [Población de habla indígena (INALI en datos.gob.mx)]({FUENTE_DATASET})\n- [INALI en datos.gob.mx]({FUENTE})\n"
                f"- [Catálogo de las Lenguas Indígenas Nacionales]({FUENTE_CLIN})\n- Python, pandas, scikit-learn, Streamlit, Altair, ReportLab y Groq.")


def elegir_lengua():
    """Al elegir una lengua en la lista se guarda la elección, se cierra la lista y se muestra la vista Lengua."""
    st.session_state["lengua_sel"] = st.session_state["lengua_radio"]
    st.session_state["vista"] = "Lengua"
    st.session_state["lista_abierta"] = False


def cambiar_vista(nombre):
    """Se ejecuta antes de redibujar la página, así el botón marcado es siempre el que se tocó."""
    st.session_state["vista"] = nombre
    st.session_state["lista_abierta"] = False


def tocar_lengua():
    """El botón Lengua se marca y abre o cierra la lista de lenguas."""
    ya_abierta = st.session_state.get("vista", VISTAS[0]) == "Lengua" and st.session_state.get("lista_abierta", False)
    st.session_state["lista_abierta"] = not ya_abierta
    st.session_state["vista"] = "Lengua"


def main():
    datos, metricas = cargar_datos()
    seccion = st.session_state.get("seccion", "Tablero")
    if seccion == "Acerca de":
        st.sidebar.radio("Sección", SECCIONES, key="seccion")
        st.sidebar.caption("Datos: INALI · Censos 2010 y 2020 y Encuesta Intercensal 2015 (INEGI)")
        seccion_acerca(metricas)
        return

    # Arriba: botones de vista. "Lengua" es un solo botón: al tocarlo se despliega la lista de lenguas.
    activa = st.session_state.get("vista", VISTAS[0])
    lenguas = list(datos["lengua"])
    elegida = st.session_state.get("lengua_sel", lenguas[0])
    if elegida not in lenguas:
        elegida = lenguas[0]
    abierta = st.session_state.get("lista_abierta", False)
    for nombre_vista in VISTAS:
        estilo = "primary" if activa == nombre_vista else "secondary"
        if nombre_vista == "Lengua":
            st.sidebar.button("Lengua ▴" if abierta else "Lengua ▾", key="vista_Lengua", use_container_width=True,
                              type=estilo, on_click=tocar_lengua)
            if abierta:
                with st.sidebar.container(height=320):
                    st.radio("Lenguas indígenas", lenguas, index=lenguas.index(elegida), key="lengua_radio",
                             on_change=elegir_lengua, label_visibility="collapsed")
        else:
            st.sidebar.button(nombre_vista, key=f"vista_{nombre_vista}", use_container_width=True,
                              type=estilo, on_click=cambiar_vista, args=(nombre_vista,))
    nombre = st.session_state.get("lengua_sel", elegida)
    vista = st.session_state.get("vista", VISTAS[0])

    # Abajo: la sección
    st.sidebar.divider()
    st.sidebar.radio("Sección", SECCIONES, key="seccion")
    st.sidebar.caption("Datos: INALI · Censos 2010 y 2020 y Encuesta Intercensal 2015 (INEGI)")
    st.sidebar.caption(f"Versión del tablero: {VERSION}")

    st.title("Vitalidad de las lenguas indígenas de México")
    st.caption("Estimación orientativa para priorizar dónde revisar con más detalle. No es un pronóstico.")
    fila = datos[datos["lengua"] == nombre].iloc[0]

    if vista in VISTAS_CON_LENGUA:
        # Nombre de la lengua y sus cifras juntos, en un contenedor propio de cada lengua
        with st.container(key=f"encabezado_{fila['k']}"):
            st.subheader(f"{fila['lengua']} · {str(fila['autodenominacion_censo']).strip()}")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Hablantes 2020", f"{fila['pob_2020']:,.0f}", f"{fila['cambio_2015_2020']:+.1f} % vs 2015")
            c2.metric("Familia lingüística", str(fila["familia"]).capitalize())
            c3.metric("Perfil demográfico", str(fila["perfil"]).split(" · ")[1])
            c4.metric("Prob. de disminución", f"{fila['prob_disminuye'] * 100:.0f} %")

    # El contenido de la vista va en un contenedor que se reemplaza completo en cada ejecución,
    # para que no queden elementos de la vista anterior (otra lengua u otra sección).
    sufijo = fila["k"] if vista in VISTAS_CON_LENGUA else "nacional"
    with st.container(key=f"contenido_{VISTAS.index(vista)}_{sufijo}"):
        if vista == "Lengua":
            tray = pd.DataFrame({"Año": ["2010", "2015", "2020"],
                                 "Hablantes": [fila["pob_2010"], fila["pob_2015"], fila["pob_2020"]]})
            izq, der = st.columns(2)
            izq.markdown("**Trayectoria censal**")
            izq.altair_chart(grafica_barras(tray.dropna(), "Año", "Hablantes", "Hablantes", COLORES[1]), use_container_width=True)
            if pd.isna(fila["pob_2010"]):
                izq.caption("El Censo 2010 no registra esta lengua.")
            der.markdown("**Hablantes por grupo de edad (2020)**")
            ed = edades_cache(fila["k"])
            der.altair_chart(grafica_barras(ed, "grupo", "hablantes", "Hablantes", COLORES[0], orden=list(ed["grupo"])), use_container_width=True)
            izq, der = st.columns(2)
            izq.markdown("**Indicadores sociodemográficos**")
            izq.dataframe(pd.DataFrame({"Indicador": [ETIQUETAS[k] for k in ETIQUETAS if k != "log_pob_2015"],
                                        "Valor": [f"{fila[k]:.1f}" if k != "n_entidades" else f"{int(fila[k])}" for k in ETIQUETAS if k != "log_pob_2015"]}),
                          hide_index=True, use_container_width=True)
            der.markdown("**Hablantes por entidad (2020)**")
            ent = entidades_cache(fila["k"]).head(10)
            der.altair_chart(grafica_barras(ent, "entidad_federativa", "hablantes", "Hablantes", COLORES[3], orden="-y"), use_container_width=True)
            st.info(f"En el registro observado, {fila['lengua']} {'perdió' if fila['disminuye'] else 'no perdió'} hablantes entre 2015 y 2020. "
                    "Los cambios de metodología y de clasificación entre censos pueden influir en las comparaciones.")

        if vista == "Panorama nacional":
            st.subheader("Perfiles de vitalidad")
            perfiles = pd.DataFrame(metricas["perfiles"]).rename(columns={
                "perfil": "Perfil", "lenguas": "Lenguas", "disminuyen": "Disminuyen", "pct_disminuyen": "% que disminuye",
                "mediana_hablantes_2020": "Mediana de hablantes 2020", "pct_ninos": "% 3-14 años (mediana)",
                "pct_mayores": "% 60+ años (mediana)", "pct_sin_espanol": "% sin español (mediana)"})
            st.dataframe(perfiles, hide_index=True, use_container_width=True)
            dispersion = (alt.Chart(datos).mark_circle(size=80, opacity=0.8).encode(
                x=alt.X("pct_ninos:Q", title="% de hablantes de 3 a 14 años"), y=alt.Y("pct_mayores:Q", title="% de hablantes de 60 años o más"),
                color=alt.Color("perfil:N", title="Perfil"), tooltip=["lengua", "perfil", alt.Tooltip("pob_2020:Q", format=",.0f")]).properties(height=360))
            st.altair_chart(dispersion, use_container_width=True)
            st.subheader("Hablantes de lengua indígena por entidad (2020)")
            tot = totales_cache().head(15)
            st.altair_chart(grafica_barras(tot, "entidad", "hablantes", "Hablantes", COLORES[0], orden="-y"), use_container_width=True)

        if vista == "Simulador":
            st.subheader("Simulador")
            st.write("Cambia la estructura de una lengua y observa la probabilidad de disminución del Random Forest.")
            paquete = cargar_modelo()
            valores = {}
            a, b = st.columns(2)
            valores["pct_ninos"] = a.slider(ETIQUETAS["pct_ninos"], 0.0, 40.0, float(round(fila["pct_ninos"], 1)))
            valores["pct_mayores"] = a.slider(ETIQUETAS["pct_mayores"], 0.0, 70.0, float(round(fila["pct_mayores"], 1)))
            valores["pct_sin_espanol"] = a.slider(ETIQUETAS["pct_sin_espanol"], 0.0, 35.0, float(round(fila["pct_sin_espanol"], 1)))
            valores["pct_no_alfabetas"] = b.slider(ETIQUETAS["pct_no_alfabetas"], 0.0, 40.0, float(round(fila["pct_no_alfabetas"], 1)))
            valores["pct_sin_escolaridad"] = b.slider(ETIQUETAS["pct_sin_escolaridad"], 0.0, 45.0, float(round(fila["pct_sin_escolaridad"], 1)))
            hab = b.number_input("Hablantes en 2015", min_value=10, max_value=2_000_000, value=int(fila["pob_2015"]), step=100)
            valores["log_pob_2015"] = float(np.log10(hab))
            valores["n_entidades"] = b.slider(ETIQUETAS["n_entidades"], 1, 32, int(fila["n_entidades"]))
            valores["conc_entidad_top"] = b.slider(ETIQUETAS["conc_entidad_top"], 20.0, 100.0, float(round(fila["conc_entidad_top"], 1)))
            x = pd.DataFrame([valores])[paquete["variables"]]
            prob = float(paquete["modelo"].predict_proba(x)[0, 1])
            st.metric("Probabilidad de disminución", f"{prob * 100:.0f} %")
            st.progress(min(max(prob, 0.0), 1.0))
            st.caption("Ejercicio de exploración con 67 lenguas: la probabilidad compara escenarios y no predice el futuro.")

        if vista == "Validación del modelo":
            rf, lg = metricas["random_forest"], metricas["regresion_logistica"]
            st.subheader("Validación")
            st.write(f"Con {metricas['lenguas']} lenguas ({metricas['disminuyen']} disminuyen y {metricas['no_disminuyen']} no), "
                     f"se usó {metricas['validacion']}.")
            tabla = pd.DataFrame({"Métrica": ["Accuracy", "Accuracy balanceada", "F1 macro", "AUC"],
                                  "Random Forest": [f"{rf['accuracy']:.1%}", f"{rf['accuracy_balanceada']:.1%}", f"{rf['f1_macro']:.3f}", f"{rf['auc']:.3f}"],
                                  "Regresión logística": [f"{lg['accuracy']:.1%}", f"{lg['accuracy_balanceada']:.1%}", f"{lg['f1_macro']:.3f}", f"{lg['auc']:.3f}"],
                                  "Clase mayoritaria": [f"{metricas['accuracy_mayoritaria']:.1%}", "50.0%", "-", "0.500"]})
            st.dataframe(tabla, hide_index=True, use_container_width=True)
            st.warning("El Random Forest no supera de forma clara a la clase mayoritaria. Con 67 observaciones la variación entre "
                       "particiones es grande, así que el clasificador sirve como apoyo exploratorio. Los perfiles de vitalidad "
                       "separan mejor: en el perfil más joven casi ninguna lengua disminuye.")
            m = pd.DataFrame(metricas["matriz"], index=[f"Real: {CLASES[0]}", f"Real: {CLASES[1]}"],
                             columns=[f"Pred: {CLASES[0]}", f"Pred: {CLASES[1]}"])
            izq, der = st.columns(2)
            izq.markdown("**Matriz de confusión (fuera de muestra)**")
            izq.dataframe(m, use_container_width=True)
            imp = pd.DataFrame({"Variable": [ETIQUETAS[k] for k in metricas["importancias"]], "Importancia": list(metricas["importancias"].values())})
            der.markdown("**Importancia de variables**")
            der.altair_chart(alt.Chart(imp).mark_bar(color=COLORES[0]).encode(
                y=alt.Y("Variable:N", sort="-x", title=None), x=alt.X("Importancia:Q", title=None)).properties(height=260), use_container_width=True)

        if vista == "Propuestas con Groq":
            st.subheader("Propuestas con Groq")
            area = st.selectbox("Área de acción", list(AREAS))
            llave = f"propuesta::{fila['k']}::{area}"
            if st.button("Generar propuestas con Groq", type="primary"):
                try:
                    clave_api = st.secrets["GROQ_API_KEY"]
                except Exception:
                    clave_api = ""
                if not clave_api:
                    st.error("Falta GROQ_API_KEY en los secretos de la aplicación. La clasificación y las gráficas siguen disponibles.")
                else:
                    try:
                        with st.spinner("Consultando a Groq..."):
                            texto, usado = consultar_groq(clave_api, solicitud_para(fila, area))
                        st.session_state[llave] = (texto, usado)
                        st.session_state["ultima"] = {"k": fila["k"], "area": area, "texto": texto, "modelo": usado}
                    except Exception as error:
                        st.error(f"No se pudo obtener la propuesta: {error}")
            propuesta = st.session_state.get(llave)
            if propuesta:
                st.markdown(propuesta[0])
                st.caption(f"Propuesta generada por {propuesta[1]}. Requiere validación con las comunidades y con datos locales.")


    if vista in ("Lengua", "Propuestas con Groq"):
        st.divider()
        ultima = st.session_state.get("ultima")
        con_propuesta = ultima if ultima and ultima["k"] == fila["k"] else None
        pdf = pdf_cache(fila["k"], con_propuesta["texto"] if con_propuesta else None,
                        con_propuesta["area"] if con_propuesta else None,
                        con_propuesta["modelo"] if con_propuesta else None)
        st.download_button("Descargar reporte PDF", data=pdf, file_name=f"reporte_{fila['k']}.pdf", mime="application/pdf")
        if not con_propuesta:
            st.caption("Genera una propuesta con Groq antes de descargar para incluirla en el PDF.")


main()
