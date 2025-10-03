# -*- coding: utf-8 -*-
"""
Pipeline:
1) Codificar p3 en 12 variables usando el LLM (sin dict_match, sin normalización).
2) Guardar .sav
"""
import json
import os
from typing import List, Dict, Any

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from base_spss import BaseDatos, ErrBDD

# =======================
# CONFIG
# =======================
INPUT_SAV = "Hammp3yP4_conV-p3.sav"
OUTPUT_SAV = "Hammp3yP4_conV-p3_codificado.sav"
BOOK_JSON = "CODS-Hamm-R5.POS.v4.json"
ROOT_NAME = "OPINIONES POSITIVAS (SUPER-NETO)"
TARGET_VAR = "p3"
NUM_VARS = 12
LLM_MODEL = "gpt-4o-mini"
BATCH_SIZE = 150

# Cargar variables del archivo .env
load_dotenv()

# Inicializar cliente con la API key
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# =======================
# HELPERS
# =======================
def chunk(lst: List[Any], n: int):
    """Divide lista en lotes de tamaño n"""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


def flatten_book(book: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Aplana el JSON de códigos en lista simple con {code, label, neto, subneto}"""
    codigos = []
    root = book.get(ROOT_NAME, {})
    for neto, subnets in root.items():
        for subneto, items in subnets.items():
            for it in items:
                codigos.append({
                    "code": int(it["code"]),
                    "label": it["label"],
                    "neto": neto,
                    "subneto": subneto
                })
    return codigos


def compact_code_list(codigos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compacta libro a pares {code, ejemplos} para ahorrar tokens."""
    return [{"code": c["code"], "ejemplos": c["label"]} for c in codigos]


# =======================
# LLM ASSIGNMENT
# =======================
def llm_assign_codes(text_batches: List[List[str]], allowed_codes: List[Dict[str, Any]], k: int) -> List[List[int]]:
    """
    Envía lotes de respuestas al LLM y obtiene códigos asignados.
    Devuelve lista de listas: cada respuesta → [codes...]
    """

    schema = {
        "type": "object",
        "properties": {
            "asignaciones": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "idx": {"type": "integer"},
                        "codes": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "maxItems": k
                        }
                    },
                    "required": ["idx", "codes"],
                    "additionalProperties": False
                }
            }
        },
        "required": ["asignaciones"],
        "additionalProperties": False
    }

    results_all: List[List[int]] = []

    for batch in text_batches:
        sys = (
            "Eres un sistema de codificación de texto. "
            "Tarea: para cada respuesta, devuelve una LISTA de códigos permitidos que mejor describen la idea.\n"
            "Reglas:\n"
            "1) SOLO usa códigos de la lista permitida.\n"
            "2) Tolera faltas ortográficas (p.ej., 'narural' ≈ 'natural').\n"
            "3) Desambiguación:\n"
            "   - si menciona 'sabor', 'sabe', 'paladar' ⇒ prioriza SABOR/Naturalidad (code 101).\n"
            "   - si menciona 'artificial', 'químicos', 'conservadores' ⇒ prioriza CALIDAD/Naturalidad percibida (code 120).\n"
            f"4) Máximo {k} códigos por respuesta.\n"
            "5) Si no aplica ninguno, devuelve []."
        )

        allowed = json.dumps(allowed_codes, ensure_ascii=False)

        user = (
                "Códigos permitidos (formato: [{code, ejemplos}]):\n" + allowed + "\n\n"
                                                                                  "Respuestas (índice: texto):\n" + "\n".join(
            f"{i}: {t}" for i, t in enumerate(batch)) + "\n\n"
                                                        "Devuelve JSON con 'asignaciones': [{idx, codes:[...] }]."
        )

        r = client.responses.create(
            model=LLM_MODEL,
            input=[
                {"role": "system", "content": sys},
                {"role": "user", "content": user}
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "Asignaciones", "schema": schema}
            }
        )

        data = json.loads(r.output_text)
        mapped = {a["idx"]: a["codes"][:k] for a in data.get("asignaciones", [])}

        for i in range(len(batch)):
            results_all.append(mapped.get(i, []))

    return results_all


# =======================
# MAIN PIPELINE
# =======================
def code_p3_with_llm(bd: BaseDatos, book_path: str, num_vars: int = NUM_VARS):
    """Codifica respuestas de p3 con el LLM usando el libro de códigos JSON"""
    with open(book_path, "r", encoding="utf-8") as f:
        book = json.load(f)

    codigos = flatten_book(book)
    allowed = compact_code_list(codigos)

    # etiquetas de valor para las variables resultantes
    eti_vals = {int(c["code"]): str(c["label"]) for c in codigos}

    # Crear variables de salida
    vars_out = []
    for i in range(1, num_vars + 1):
        name = f"P3_COD${i}"
        vars_out.append(name)
        bd.crear_var(nombre=name, eti_vals=eti_vals)

    if TARGET_VAR not in bd.df.columns:
        raise ErrBDD(f"No existe la variable [{TARGET_VAR}] en la base.")

    raw_texts = bd.df[TARGET_VAR].fillna("").astype(str).tolist()

    # Cache de textos repetidos
    cache: Dict[str, List[int]] = {}
    unique_texts: List[str] = []
    for t in raw_texts:
        if t not in cache:
            cache[t] = []
            unique_texts.append(t)

    # Clasificación en lotes
    batches = list(chunk(unique_texts, BATCH_SIZE))
    assigned_lists = llm_assign_codes(batches, allowed, num_vars)

    # Rellenar cache con resultados
    pos = 0
    for b in batches:
        for _ in b:
            cache[_] = assigned_lists[pos]
            pos += 1

    # Construcción de matriz final
    mat: List[List[float]] = []
    for t in raw_texts:
        codes = cache.get(t, [])
        row = (codes + [np.nan] * num_vars)[:num_vars]
        mat.append(row)

    # Volcado a columnas P3_COD$1..12
    mat_cols = list(zip(*mat)) if mat else [[] for _ in range(num_vars)]
    for i, var_p3 in enumerate(vars_out, start=1):
        bd.comput_vec(var_p3, np.array(mat_cols[i - 1], dtype=float))


if __name__ == "__main__":
    bd = BaseDatos(INPUT_SAV)
    code_p3_with_llm(bd, BOOK_JSON, num_vars=NUM_VARS)
    bd.guardar_bdd(OUTPUT_SAV, forzar=True)
    print(f"[OK] Base codificada guardada → {OUTPUT_SAV}")
