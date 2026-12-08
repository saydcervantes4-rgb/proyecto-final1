"""Carga, limpieza y cruce de las tablas del INALI (Población de habla indígena, censos INEGI)."""
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

CARPETA = Path(__file__).resolve().parent
DATOS = CARPETA / "datos"

FUENTE = "https://www.datos.gob.mx/organization/inali"
FUENTE_DATASET = "https://www.datos.gob.mx/dataset/poblacion_habla_indigena"
FUENTE_CLIN = "https://www.inali.gob.mx/clin-inali/"

# Datos de la portada. Para agregar otra persona, añade su nombre a la lista "autores".
PORTADA = {
    "titulo": "Vitalidad de las lenguas indígenas de México",
    "autores": ["NATALY MOROYOQUI BRAVO", "SAYD OCTAVIO CERVANTES ABOITE"],
    "materia": "COMPUTO EN LA NUBE",
    "docente": "HERRERA PALAFOX AIBLIS SUSEJ",
    "institucion": "UNIVERSIDAD AUTONOMA DE OCCIDENTE",
    "fecha": "Diciembre de 2026",
}

CLASES = {0: "Sin disminución", 1: "Disminuye"}
GRUPOS_EDAD = [
    ("03_04_anios", "3-4"), ("05_09_anios", "5-9"), ("10_014_anios", "10-14"),
    ("15_019_anios", "15-19"), ("20_24_anios", "20-24"), ("25_29_anios", "25-29"),
    ("30_34_anios", "30-34"), ("35_39_anios", "35-39"), ("40_44_anios", "40-44"),
    ("45_49_anios", "45-49"), ("50_54_anios", "50-54"), ("55_59_anios", "55-59"),
    ("60_64_anios", "60-64"), ("65_69_anios", "65-69"), ("70_74_anios", "70-74"),
    ("75_79_anios", "75-79"), ("80_84_anios", "80-84"), ("85_anios_y_mas", "85+"),
]
NINOS = ["03_04_anios", "05_09_anios", "10_014_anios"]
MAYORES = ["60_64_anios", "65_69_anios", "70_74_anios", "75_79_anios", "80_84_anios", "85_anios_y_mas"]

VARIABLES = [
    "pct_ninos", "pct_mayores", "pct_sin_espanol", "pct_no_alfabetas",
    "pct_sin_escolaridad", "log_pob_2015", "n_entidades", "conc_entidad_top",
]
ETIQUETAS = {
    "pct_ninos": "% de hablantes de 3 a 14 años",
    "pct_mayores": "% de hablantes de 60 años o más",
    "pct_sin_espanol": "% que no habla español",
    "pct_no_alfabetas": "% que no sabe leer ni escribir",
    "pct_sin_escolaridad": "% sin escolaridad",
    "log_pob_2015": "Tamaño en 2015 (log10 de hablantes)",
    "n_entidades": "Número de entidades donde se habla",
    "conc_entidad_top": "% de hablantes en su entidad principal",
}
BASE_PERFIL = ["pct_ninos", "pct_mayores", "pct_sin_espanol", "pct_no_alfabetas", "pct_sin_escolaridad"]


def clave(texto):
    """Llave de cruce: minúsculas, sin acentos y sin apóstrofos ni espacios."""
    texto = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", texto)


def _leer(nombre):
    return pd.read_csv(DATOS / nombre, encoding="utf-8-sig")


def leer_tablas():
    t = {
        "comparativo": _leer("pob_indigena_comparativo_censos.csv"),
        "edad": _leer("pob_ind_gedad.csv"),
        "espanol": _leer("pob_ind_habesp.csv"),
        "alfabetismo": _leer("pob_ind_alf.csv"),
        "escolaridad": _leer("pob_ind_esc2.csv"),
        "asistencia": _leer("pob_ind_esc.csv"),
        "entidad": _leer("pob_ind_ent.csv"),
        "ent_len": _leer("pob_ind_ent_len.csv"),
    }
    t["comparativo"]["k"] = t["comparativo"]["lengua"].map(clave)
    t["edad"]["k"] = t["edad"]["agrupacion"].map(clave)
    for nombre in ("espanol", "alfabetismo", "escolaridad"):
        t[nombre]["k"] = t[nombre]["lengua_indigena"].map(clave)
    t["asistencia"]["k"] = t["asistencia"]["lengua"].map(clave)
    t["ent_len"]["k"] = t["ent_len"]["lengua"].map(clave)
    return t


def tabla_lenguas():
    """Una fila por lengua (67): trayectoria 2010-2020, estructura demográfica y dispersión."""
    t = leer_tablas()
    comp = t["comparativo"]
    nombres = (comp.drop_duplicates("k").set_index("k")[["lengua", "autodenominacion"]]
               .rename(columns={"autodenominacion": "autodenominacion_censo"}))
    pob = comp.pivot_table(index="k", columns="anio", values="poblacion", aggfunc="first")
    pob.columns = [f"pob_{int(c)}" for c in pob.columns]

    edad = t["edad"].set_index("k")
    total = edad["hablantes_lengua_indigena"]
    out = nombres.join(pob)
    out["familia"] = edad["familia"]
    out["pct_ninos"] = edad[NINOS].sum(axis=1) / total * 100
    out["pct_mayores"] = edad[MAYORES].sum(axis=1) / total * 100

    es = t["espanol"].groupby("k")[["poblacion_habla_lengua_indigena_hombre", "poblacion_habla_lengua_indigena_mujeres",
                                      "no_habla_espanol_hombres", "no_habla_espanol_mujeres"]].sum()
    out["pct_sin_espanol"] = ((es["no_habla_espanol_hombres"] + es["no_habla_espanol_mujeres"])
                              / (es["poblacion_habla_lengua_indigena_hombre"] + es["poblacion_habla_lengua_indigena_mujeres"]) * 100)

    al = t["alfabetismo"].groupby("k")[["sabe_leer_y_escribir", "no_sabe_leer_y_escribir"]].sum()
    out["pct_no_alfabetas"] = al["no_sabe_leer_y_escribir"] / al.sum(axis=1) * 100

    cols = ["sin_escolaridad", "educacion_basica", "educacion_media_superior", "educacion_superior", "no_especificado"]
    esc = t["escolaridad"].set_index("k")[cols]
    out["pct_sin_escolaridad"] = esc["sin_escolaridad"] / esc.sum(axis=1) * 100

    el = t["ent_len"][t["ent_len"]["k"].isin(out.index)].copy()
    el["hablantes"] = el["habla_lengua_indigena_hombres"].fillna(0) + el["habla_lengua_indigena_mujeres"].fillna(0)
    por_ent = el.groupby(["k", "entidad_federativa"])["hablantes"].sum().reset_index()
    por_ent = por_ent[por_ent["hablantes"] > 0]
    out["n_entidades"] = por_ent.groupby("k").size()
    out["conc_entidad_top"] = por_ent.groupby("k")["hablantes"].max() / por_ent.groupby("k")["hablantes"].sum() * 100
    out["entidad_principal"] = por_ent.loc[por_ent.groupby("k")["hablantes"].idxmax()].set_index("k")["entidad_federativa"]

    out["log_pob_2015"] = np.log10(out["pob_2015"])
    out["cambio_2015_2020"] = (out["pob_2020"] / out["pob_2015"] - 1) * 100
    out["cambio_2010_2015"] = (out["pob_2015"] / out["pob_2010"] - 1) * 100
    out["disminuye"] = (out["pob_2020"] < out["pob_2015"]).astype(int)
    out.index.name = "k"
    return out.reset_index()


def edades(k):
    """Hablantes por grupo de edad de una lengua (censo 2020)."""
    fila = leer_tablas()["edad"].set_index("k").loc[k]
    return pd.DataFrame({"grupo": [e for _, e in GRUPOS_EDAD], "hablantes": [float(fila[c]) for c, _ in GRUPOS_EDAD]})


def por_entidad(k):
    """Hablantes de una lengua por entidad federativa (censo 2020)."""
    el = leer_tablas()["ent_len"]
    el = el[el["k"] == k].copy()
    el["hablantes"] = el["habla_lengua_indigena_hombres"].fillna(0) + el["habla_lengua_indigena_mujeres"].fillna(0)
    return (el.groupby("entidad_federativa")["hablantes"].sum().sort_values(ascending=False)
            .loc[lambda s: s > 0].reset_index())


def entidades_totales():
    ent = leer_tablas()["entidad"].copy()
    ent["hablantes"] = ent["hablantes_lengua_indigena_hombres"] + ent["hablantes_lengua_indigena_mujeres"]
    return ent[["entidad", "hablantes"]].sort_values("hablantes", ascending=False).reset_index(drop=True)
