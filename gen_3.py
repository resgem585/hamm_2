# -*- coding: utf-8 -*-
"""
Pipeline con TOOLS + Debug tokens + Headers:
1) Codificar p3 en 12 variables usando LLM + tools (sin dict_match, sin normalización).
2) Guardar .sav (crea P3_COD$1..12 con etiquetas de valor del libro).
3) Loggear tokens por batch y guardar asignaciones a disco (JSON/CSV).
4) Loggear headers HTTP útiles: openai-processing-ms y x-request-id.
"""
import json
import os
import csv
from typing import List, Dict, Any

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from base_spss import BaseDatos, ErrBDD

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# =======================
# CONFIG
# =======================
INPUT_SAV = "db/Hamm_2025_18_03_09_27-p3-recortada.sav"
OUTPUT_SAV = "Hammp3yP4_conV-p3_codificado.sav"
BOOK_JSON = "db/CODS-Hamm-R5.POS.v6.json"
ROOT_NAME = "OPINIONES POSITIVAS (SUPER-NETO)"
TARGET_VAR = "p3"
NUM_VARS = 12
LLM_MODEL = "gpt-5-mini"
BATCH_SIZE = 150

OUT_DIR = "out"
os.makedirs(OUT_DIR, exist_ok=True)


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


def safe_usage(u) -> Dict[str, int]:
    """Extrae métricas de uso de tokens de forma segura."""
    if not u:
        return {}
    out = {}
    for k in (
            "input_tokens", "output_tokens", "total_tokens",
            "prompt_cache_hit_tokens", "prompt_cache_miss_tokens",
            "cached_input_tokens", "cached_output_tokens"
    ):
        v = getattr(u, k, None)
        if v is not None:
            out[k] = int(v)
    return out


def write_json(path: str, obj: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def save_assignments_files(all_rows_codes: List[List[int]], num_vars: int):
    """Guarda JSON y CSV con las asignaciones completas alineadas a la BDD."""
    # JSON (lista por fila)
    write_json(os.path.join(OUT_DIR, "p3_llm_asignaciones.json"), all_rows_codes)

    # CSV (columnas P3_COD$1..N)
    csv_path = os.path.join(OUT_DIR, "p3_llm_asignaciones.csv")
    headers = [f"P3_COD${i}" for i in range(1, num_vars + 1)]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for row_codes in all_rows_codes:
            row = (row_codes + [None] * num_vars)[:num_vars]
            w.writerow(row)


# =======================
# LLM ASSIGNMENT (TOOLS)
# =======================
def llm_assign_codes_with_tools(
        text_batches: List[List[str]],
        allowed_codes: List[Dict[str, Any]],
        k: int,
        model: str = LLM_MODEL
) -> List[List[int]]:
    """
    Envía lotes de respuestas al LLM y obtiene códigos asignados usando tools.
    Devuelve lista de listas: cada respuesta del batch → [codes...]
    """

    tools: Any = [
        {
            "type": "function",
            "name": "emit_asignaciones",
            "description": "Devuelve las asignaciones de códigos para cada respuesta del lote.",
            "parameters": {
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
        }
    ]

    results_all: List[List[int]] = []
    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    for b_ix, batch in enumerate(text_batches, start=1):
        sys = (
            "Eres un sistema de codificación de texto. "
            "Para cada respuesta, selecciona una LISTA de códigos permitidos que mejor describen la idea.\n"
            "Reglas:\n"
            "1) SOLO usa códigos de la lista permitida.\n"
            "2) Tolera faltas ortográficas (e.g., 'narural' ≈ 'natural').\n"
            "3) Desambiguación:\n"
            "   - si menciona 'sabor', 'sabe', 'paladar' ⇒ prioriza 101.\n"
            "   - si menciona 'artificial', 'químicos', 'conservadores' ⇒ prioriza 120.\n"
            f"4) Máximo {k} códigos por respuesta.\n"
            "5) Si no aplica ninguno, usa [].\n"
            "Devuelve el resultado llamando a la función 'emit_asignaciones'."
        )

        allowed = json.dumps(allowed_codes, ensure_ascii=False)
        user = (
                "Códigos permitidos (formato: [{code, ejemplos}]):\n" + allowed + "\n\n"
                                                                                  "Respuestas (índice: texto):\n" + "\n".join(
            f"{i}: {t}" for i, t in enumerate(batch))
        )

        # Guardamos el prompt del batch (debug)
        write_json(os.path.join(OUT_DIR, f"p3_llm_debug_batch_{b_ix:03d}_prompt.json"),
                   {"system": sys, "user": user[:100000]})

        # === Llamada principal con función forzada + headers ===
        raw = client.responses.with_raw_response.create(
            model=model,
            input=[{"role": "system", "content": sys},
                   {"role": "user", "content": user}],
            tools=tools,
        )

        processing_ms = raw.headers.get("openai-processing-ms")
        request_id = raw.headers.get("x-request-id")

        # Objeto tipado para el resto del flujo
        r = raw.parse()

        # Guardamos la respuesta cruda + headers para debug
        try:
            raw_dump = {
                "headers": dict(raw.headers),
                "body": r.model_dump() if hasattr(r, "model_dump") else None
            }
            write_json(os.path.join(OUT_DIR, f"p3_llm_debug_batch_{b_ix:03d}_raw.json"), raw_dump)
        except Exception:
            pass

        # === Tokens por batch (debug) ===
        usage = safe_usage(getattr(r, "usage", None))
        for k_tok in ("input_tokens", "output_tokens", "total_tokens"):
            totals[k_tok] = totals.get(k_tok, 0) + int(usage.get(k_tok, 0))

        # Log JSONL (incluye headers útiles)
        write_jsonl(os.path.join(OUT_DIR, "llm_usage_log.jsonl"), [{
            "batch": b_ix,
            "usage": usage,
            "headers": {
                "openai-processing-ms": processing_ms,
                "x-request-id": request_id
            }
        }])

        # === Parse robusto de asignaciones ===
        asignaciones = []

        # 1) Camino función: buscar function_call emit_asignaciones
        try:
            for item in getattr(r, "output", []):
                if getattr(item, "type", None) == "function_call" and getattr(item, "name", "") == "emit_asignaciones":
                    args_txt = getattr(item, "arguments", "{}")
                    args = json.loads(args_txt) if isinstance(args_txt, str) else (args_txt or {})
                    asignaciones = args.get("asignaciones", [])
                    break
        except Exception:
            asignaciones = []

        # 2) Fallback: JSON directo en output_text
        if not asignaciones:
            try:
                data = json.loads(getattr(r, "output_text", "") or "{}")
                asignaciones = data.get("asignaciones", [])
            except Exception:
                asignaciones = []

        # 3) Último recurso: JSON incrustado en mensajes
        if not asignaciones:
            try:
                for item in getattr(r, "output", []):
                    if getattr(item, "type", None) == "message":
                        for p in getattr(item, "content", []):
                            if getattr(p, "type", "") == "output_text":
                                txt = getattr(p, "text", "")
                                try:
                                    data = json.loads(txt)
                                    asignaciones = data.get("asignaciones", [])
                                    if asignaciones:
                                        break
                                except Exception:
                                    continue
                        if asignaciones:
                            break
            except Exception:
                pass

        # Mapeo idx->codes y append garantizado (si falta alguno, [])
        mapped = {int(a.get("idx")): list(map(int, a.get("codes", [])))[:k]
                  for a in asignaciones if isinstance(a, dict) and "idx" in a}

        for i in range(len(batch)):
            results_all.append(mapped.get(i, []))

        # Consola: resumen del batch (con headers)
        print(
            f"[Batch {b_ix}] respuestas={len(batch)}  "
            f"tokens in={usage.get('input_tokens', 0)} out={usage.get('output_tokens', 0)} tot={usage.get('total_tokens', 0)}  "
            f"processing_ms={processing_ms}  req_id={request_id}  "
            f"function_call={'sí' if asignaciones else 'no/JSON'}"
        )

    # Consola: totales
    print(f"[TOKENS] TOTAL -> in={totals.get('input_tokens', 0)}  "
          f"out={totals.get('output_tokens', 0)}  tot={totals.get('total_tokens', 0)}")
    return results_all


# =======================
# MAIN PIPELINE
# =======================
def code_p3_with_llm_tools(_bd: BaseDatos, book_path: str, num_vars: int = NUM_VARS):
    """
    Codifica respuestas de p3 con LLM+tools usando el libro de códigos JSON.
    Crea variables P3_COD$1..num_vars con etiquetas de valor = {code: label}.
    Escribe los códigos a la BDD (df interno) con bd.comput_vec(...).
    """
    # 1) Libro
    with open(book_path, "r", encoding="utf-8") as f:
        book = json.load(f)

    codigos = flatten_book(book)
    allowed = compact_code_list(codigos)

    # 2) Etiquetas de valor para las variables resultantes
    eti_vals = {int(c["code"]): str(c["label"]) for c in codigos}

    # 3) Crear variables P3_COD$1..N (todas con el catálogo completo de códigos como etiquetas)
    vars_out = []
    for i in range(1, num_vars + 1):
        name = f"P3_COD${i}"
        vars_out.append(name)
        _bd.crear_var(nombre=name, eti_vals=eti_vals)

    # 4) Verificación de variable objetivo
    if TARGET_VAR not in _bd.df.columns:
        raise ErrBDD(f"No existe la variable [{TARGET_VAR}] en la base.")

    # 5) Textos y cacheo de repetidos
    raw_texts = _bd.df[TARGET_VAR].fillna("").astype(str).tolist()
    cache: Dict[str, List[int]] = {}
    unique_texts: List[str] = []
    for t in raw_texts:
        if t not in cache:
            cache[t] = []  # reserva
            unique_texts.append(t)

    # 6) Clasificación en lotes con tools
    batches = list(chunk(unique_texts, BATCH_SIZE))
    assigned_lists = llm_assign_codes_with_tools(batches, allowed, num_vars, model=LLM_MODEL)

    # 7) Volcar resultados a cache respetando el orden original
    pos = 0
    for b in batches:
        for t in b:
            cache[t] = assigned_lists[pos]
            pos += 1

    # 8) Construir matriz final (cada fila = códigos asignados a esa respuesta)
    all_rows_codes: List[List[int]] = []
    mat: List[List[float]] = []
    for t in raw_texts:
        codes = cache.get(t, [])
        all_rows_codes.append(list(codes))  # para guardado en disco
        row = (codes + [np.nan] * num_vars)[:num_vars]
        mat.append(row)

    # Guardar asignaciones completas a disco (JSON + CSV)
    save_assignments_files(all_rows_codes, num_vars)

    # 9) Transponer y escribir columnas P3_COD$1..N en la BDD
    mat_cols = list(zip(*mat)) if mat else [[] for _ in range(num_vars)]
    for i, var_p3 in enumerate(vars_out, start=1):
        _bd.comput_vec(var_p3, np.array(mat_cols[i - 1], dtype=float))


if __name__ == "__main__":
    bd = BaseDatos(INPUT_SAV)
    code_p3_with_llm_tools(bd, BOOK_JSON, num_vars=NUM_VARS)
    bd.guardar_bdd(OUTPUT_SAV, forzar=True)
    print(f"[OK] Base codificada guardada → {OUTPUT_SAV}")
    print(f"[OK] Archivos de salida en '{OUT_DIR}': "
          f"p3_llm_asignaciones.json, p3_llm_asignaciones.csv, llm_usage_log.jsonl, p3_llm_debug_batch_*.json")
