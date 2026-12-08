"""Genera el reporte PDF de la lengua seleccionada con reportlab."""
import io
import re
import unicodedata

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from datos import ETIQUETAS, FUENTE, FUENTE_CLIN, FUENTE_DATASET, PORTADA

VERDE = colors.HexColor("#8A3B12")
CLARO = colors.HexColor("#F6E7DC")
ESTILOS = getSampleStyleSheet()
TITULO = ParagraphStyle("t", parent=ESTILOS["Title"], textColor=VERDE, fontSize=22, leading=26)
H1 = ParagraphStyle("h1", parent=ESTILOS["Heading2"], textColor=VERDE, spaceBefore=10, spaceAfter=4)
H3 = ParagraphStyle("h3", parent=ESTILOS["Heading3"], textColor=colors.HexColor("#5C2A0D"), spaceBefore=6, spaceAfter=2)
TEXTO = ParagraphStyle("p", parent=ESTILOS["BodyText"], fontSize=10, leading=14)
CENTRO = ParagraphStyle("c", parent=TEXTO, alignment=TA_CENTER, fontSize=12, leading=18)
PIE = ParagraphStyle("pie", parent=TEXTO, fontSize=8, leading=10, textColor=colors.grey)


def limpia(texto):
    """Reemplaza caracteres que la fuente Helvetica no dibuja (p. ej. el saltillo Ꞌ) y escapa XML."""
    texto = str(texto)
    for raro in ("\ua78b", "\ua78c", "\u02bc", "\u2018", "\u2019"):
        texto = texto.replace(raro, "'")
    texto = texto.replace("\u201c", '"').replace("\u201d", '"').replace("\u2013", "-").replace("\u2014", "-")
    texto = "".join(c if ord(c) < 256 else (unicodedata.normalize("NFKD", c).encode("ascii", "ignore").decode() or "?")
                    for c in texto)
    return texto.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _p(texto, estilo=TEXTO):
    return Paragraph(limpia(texto), estilo)


def _markdown(texto):
    """Convierte la respuesta de Groq (### encabezados + párrafos) en elementos del PDF."""
    elementos = []
    for bloque in re.split(r"\n\s*\n", texto.strip()):
        for linea in bloque.splitlines():
            linea = linea.strip()
            if not linea:
                continue
            if linea.startswith("#"):
                elementos.append(_p(linea.lstrip("#").strip(), H3))
            else:
                elementos.append(_p(re.sub(r"[*_`]", "", linea)))
    return elementos


def _barras(etiquetas, valores, ancho=15 * cm, alto=6 * cm):
    d = Drawing(ancho, alto)
    g = VerticalBarChart()
    g.x, g.y, g.width, g.height = 40, 25, ancho - 60, alto - 40
    g.data = [valores]
    g.categoryAxis.categoryNames = [limpia(e) for e in etiquetas]
    g.categoryAxis.labels.fontSize = 7
    g.valueAxis.labels.fontSize = 7
    g.valueAxis.valueMin = 0
    g.bars[0].fillColor = VERDE
    d.add(g)
    return d


def _tabla(filas, anchos=None, cabecera=True):
    t = Table([[limpia(c) for c in f] for f in filas], colWidths=anchos)
    estilo = [("FONTSIZE", (0, 0), (-1, -1), 9), ("GRID", (0, 0), (-1, -1), 0.3, colors.lightgrey),
              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, CLARO])]
    if cabecera:
        estilo += [("BACKGROUND", (0, 0), (-1, 0), VERDE), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    t.setStyle(TableStyle(estilo))
    return t


def generar_pdf(fila, edades, metricas, propuesta=None, area=None, modelo_usado=None):
    """fila: dict con una lengua (tabla_lenguas + prob_disminuye + perfil); edades: DataFrame grupo/hablantes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm, title=f"Reporte {fila['lengua']}")
    e = []
    # Portada
    e += [Spacer(1, 4 * cm), _p(PORTADA["titulo"], TITULO), Spacer(1, 0.5 * cm),
          _p(f"Reporte de la lengua: {fila['lengua']}", CENTRO), Spacer(1, 2 * cm)]
    e.append(Paragraph("<b>Autores</b>", CENTRO))
    for nombre in PORTADA["autores"]:
        e.append(_p(nombre, CENTRO))
    for etiqueta, clave_ in (("Materia", "materia"), ("Docente", "docente"), ("Institución", "institucion"), ("Fecha", "fecha")):
        e.append(Spacer(1, 0.4 * cm))
        e.append(Paragraph(f"<b>{limpia(etiqueta)}</b>", CENTRO))
        e.append(_p(PORTADA[clave_], CENTRO))
    e.append(PageBreak())

    # Resumen
    cambio = fila.get("cambio_2015_2020")
    e.append(_p("1. Resumen", H1))
    e.append(_p(
        f"{fila['lengua']} ({fila.get('autodenominacion_censo', '')}) pertenece a la familia {fila['familia']}. "
        f"El Censo 2020 registra {fila['pob_2020']:,.0f} hablantes de 3 años y más; "
        f"entre 2015 y 2020 el cambio fue de {cambio:+.1f} %. Su estructura demográfica corresponde al "
        f"{fila['perfil']}. Se habla principalmente en {fila['entidad_principal']} "
        f"({fila['conc_entidad_top']:.0f} % de sus hablantes) y está presente en {int(fila['n_entidades'])} entidades."))

    e.append(_p("2. Trayectoria censal", H1))
    anios = ["2010", "2015", "2020"]
    vals = [fila.get("pob_2010"), fila["pob_2015"], fila["pob_2020"]]
    e.append(_tabla([["Año", "Fuente", "Hablantes"]] + [
        [a, f, "sin dato" if v != v else f"{v:,.0f}"] for a, f, v in
        zip(anios, ["Censo 2010", "Encuesta Intercensal 2015", "Censo 2020"], vals)], [3 * cm, 7 * cm, 4 * cm]))
    e.append(Spacer(1, 0.3 * cm))
    e.append(_barras(anios, [0 if v != v else float(v) for v in vals]))

    e.append(_p("3. Estructura por edad (Censo 2020)", H1))
    e.append(_barras(list(edades["grupo"]), [float(v) for v in edades["hablantes"]]))
    filas = [["Indicador", "Valor"]] + [[ETIQUETAS[k], f"{fila[k]:.1f}" if k != "n_entidades" else f"{int(fila[k])}"]
                                         for k in ETIQUETAS if k != "log_pob_2015"]
    e.append(Spacer(1, 0.2 * cm))
    e.append(_tabla(filas, [11 * cm, 4 * cm]))

    e.append(_p("4. Resultado del modelo", H1))
    e.append(_p(
        f"El Random Forest asigna una probabilidad de {fila['prob_disminuye'] * 100:.0f} % a que el número de hablantes "
        f"disminuya entre 2015 y 2020 (estimada con validación cruzada, sin que la lengua participe en el entrenamiento). "
        f"En el registro censal observado, la lengua {'disminuyó' if fila['disminuye'] else 'no disminuyó'}."))
    rf, lg = metricas["random_forest"], metricas["regresion_logistica"]
    e.append(_tabla([["Métrica (validación cruzada)", "Random Forest", "Regresión logística", "Clase mayoritaria"],
                     ["Accuracy", f"{rf['accuracy']:.1%}", f"{lg['accuracy']:.1%}", f"{metricas['accuracy_mayoritaria']:.1%}"],
                     ["AUC", f"{rf['auc']:.3f}", f"{lg['auc']:.3f}", "0.500"],
                     ["F1 macro", f"{rf['f1_macro']:.3f}", f"{lg['f1_macro']:.3f}", "-"]],
                    [5.5 * cm, 3.4 * cm, 3.8 * cm, 3.4 * cm]))
    e.append(_p("Con solo 67 lenguas, el modelo no supera de forma clara a la clase mayoritaria. Se interpreta como un "
                "apoyo para priorizar la revisión, no como un pronóstico.", PIE))

    if propuesta:
        e.append(PageBreak())
        e.append(_p(f"5. Propuesta generada con Groq · {area}", H1))
        e += _markdown(propuesta)
        e.append(_p(f"Modelo: {modelo_usado}. Requiere validación con las comunidades y con datos locales.", PIE))

    e.append(_p("Fuentes", H1))
    for f in (FUENTE_DATASET, FUENTE, FUENTE_CLIN):
        e.append(_p(f, PIE))
    doc.build(e)
    return buf.getvalue()
