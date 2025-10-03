# -*- coding: utf-8 -*-
"""
Cuenta tokens de p3 y estima costos con gpt-5-mini (normal vs Batch).
Opcional: prompt caching para el prefijo común del prompt.
"""
import json
from typing import List, Dict, Any

import tiktoken
from base_spss import BaseDatos

# =======================
# CONFIG (ajusta a tu gusto)
# =======================
INPUT_SAV = "db/Hamm_2025_18_03_09_27-p3.sav"
BOOK_JSON = "db/CODS-Hamm-R5.POS.v6.json"
ROOT_NAME = "OPINIONES POSITIVAS (SUPER-NETO)"
MODEL_NAME = "gpt-5-mini"

BATCH_SIZE = 150  # mismo que tu pipeline
K_MAX = 12  # máx. códigos por respuesta
AVG_OUT_TOK_PER_RESP = 12  # estimado: lista corta de enteros/JSON
USE_PROMPT_CACHING = True  # considera cacheo del prefijo común
USD_TO_MXN = 18.39  # TC aprox. (sep 28, 2025)

# Precios (por 1M tokens)
PRICE_IN_USD_PER_1M_INPUT = 0.25  # gpt-5-mini input
PRICE_OUT_USD_PER_1M_OUTPUT = 2.00  # gpt-5-mini output
BATCH_DISCOUNT = 0.50  # -50% con Batch API


# =======================
# Helpers
# =======================
def encoding_for_model_safe(model_name: str):
    try:
        return tiktoken.encoding_for_model(model_name)
    except Exception:
        # Fallback razonable para modelos GPT nuevos
        return tiktoken.get_encoding("cl100k_base")


def flatten_book(book: Dict[str, Any]) -> List[Dict[str, Any]]:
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
    return [{"code": c["code"], "ejemplos": c["label"]} for c in codigos]


def price_usd(input_tok: int, output_tok: int, per_m_input: float, per_m_output: float) -> float:
    return (input_tok / 1_000_000.0) * per_m_input + (output_tok / 1_000_000.0) * per_m_output


# =======================
# Carga datos y tokeniza
# =======================
bd = BaseDatos(INPUT_SAV)
enc = encoding_for_model_safe(MODEL_NAME)

# Respuestas
respuestas = bd.df["p3"].fillna("").astype(str).tolist()
n = len(respuestas)

# Tokens de las respuestas (lo que realmente varía por caso)
tokens_respuestas = [len(enc.encode(r)) for r in respuestas]
total_resp_tokens = sum(tokens_respuestas)

# =======================
# Tokens del overhead (prefijo común por batch)
# Replicamos (aprox) tu prompt: system + "Códigos permitidos [...]" + JSON de códigos.
# =======================
with open(BOOK_JSON, "r", encoding="utf-8") as f:
    book = json.load(f)
codigos = flatten_book(book)
allowed = compact_code_list(codigos)

# Construimos las partes "constantes" del prompt por batch:
sys_text = (
    "Eres un sistema de codificación de texto. "
    "Tarea: para cada respuesta, devuelve una LISTA de códigos permitidos que mejor describen la idea.\n"
    "Reglas:\n"
    "1) SOLO usa códigos de la lista permitida.\n"
    "2) Tolera faltas ortográficas (p.ej., 'narural' ≈ 'natural').\n"
    "3) Desambiguación:\n"
    "   - si menciona 'sabor', 'sabe', 'paladar' ⇒ prioriza SABOR/Naturalidad (code 101).\n"
    "   - si menciona 'artificial', 'químicos', 'conservadores' ⇒ prioriza CALIDAD/Naturalidad percibida (code 120).\n"
    f"4) Máximo {K_MAX} códigos por respuesta.\n"
    "5) Si no aplica ninguno, devuelve []."
)
allowed_json = json.dumps(allowed, ensure_ascii=False)
user_header = "Códigos permitidos (formato: [{code, ejemplos}]):\n" + allowed_json + "\n\nRespuestas (índice: texto):\n"

prefix_common = sys_text + "\n" + user_header  # prefijo compartido en TODOS los batches

tok_prefix_common = len(enc.encode(prefix_common))


# Parte variable por batch: líneas "i: texto"
# Calculamos batches y tokens variables por batch
def chunk(lst, size):
    for i in range(0, len(lst), size):
        yield lst[i:i + size]


batches = list(chunk(respuestas, BATCH_SIZE))
num_batches = len(batches)

tokens_variable_batches = 0
for b in batches:
    # líneas "i: texto" solo el texto cuenta (el índice aporta ~pocos tokens)
    # Medimos con el formato más realista:
    lines = "\n".join(f"{i}: {t}" for i, t in enumerate(b))
    tokens_variable_batches += len(enc.encode(lines))

# Total input tokens = respuestas + overhead fijo por batch + variable por batch
# OJO: las respuestas ya están contadas; pero en tu prompt también se incluyen dentro de "Respuestas (...)"
# Para evitar doble conteo, definimos:
# - total_input_tokens_prompt = num_batches*tok_prefix_common + tokens_variable_batches
# Esto es lo que realmente entra al modelo.
total_input_tokens_prompt = num_batches * tok_prefix_common + tokens_variable_batches

# =======================
# Prompt Caching (opcional)
# =======================
# Si el prefijo común por batch supera 1,024 tokens, la parte común por encima del umbral
# puede facturarse como "cached input" (descuento). Aquí separamos:
CACHE_THRESHOLD = 1024
cached_tokens_total = 0
non_cached_tokens_total = total_input_tokens_prompt

if USE_PROMPT_CACHING:
    cached_per_batch = max(0, tok_prefix_common - CACHE_THRESHOLD)
    cached_tokens_total = cached_per_batch * num_batches
    non_cached_tokens_total = total_input_tokens_prompt - cached_tokens_total

# =======================
# Output tokens (estimado)
# =======================
total_output_tokens = n * AVG_OUT_TOK_PER_RESP

# =======================
# Costos
# =======================
# Caso A) Normal (sin Batch). Si hay caching, separemos input normal vs cached.
# Nota: el precio de "cached input" suele ser 10% del input estándar.
CACHED_INPUT_DISCOUNT = 0.10  # 10% del precio input (referencia pública)
price_input_std = PRICE_IN_USD_PER_1M_INPUT
price_input_cached = PRICE_IN_USD_PER_1M_INPUT * CACHED_INPUT_DISCOUNT
price_output_std = PRICE_OUT_USD_PER_1M_OUTPUT

usd_normal = price_usd(non_cached_tokens_total, total_output_tokens, price_input_std, price_output_std) \
             + (cached_tokens_total / 1_000_000.0) * price_input_cached

# Caso B) Batch API (-50% input & output)
usd_batch = price_usd(non_cached_tokens_total, total_output_tokens,
                      price_input_std * (1.0 - BATCH_DISCOUNT),
                      price_output_std * (1.0 - BATCH_DISCOUNT)) \
            + (cached_tokens_total / 1_000_000.0) * (price_input_cached * (1.0 - BATCH_DISCOUNT))

mxn_normal = usd_normal * USD_TO_MXN
mxn_batch = usd_batch * USD_TO_MXN

# =======================
# Reporte
# =======================
print("========== TOKENS ==========")
print(f"Respuestas totales: {n}")
print(f"Batches: {num_batches} (BATCH_SIZE={BATCH_SIZE})")
print(f"Tokens prefijo común por batch: {tok_prefix_common}")
print(f"Tokens variables (líneas 'i: texto' en todos los batches): {tokens_variable_batches}")
print(f"TOTAL input tokens (prompt completo): {total_input_tokens_prompt:,}")
if USE_PROMPT_CACHING:
    print(f"  - De los cuales 'cached input' (sobre umbral {CACHE_THRESHOLD}): {cached_tokens_total:,}")
    print(f"  - No-cached input: {non_cached_tokens_total:,}")
print(f"TOTAL output tokens (estimado): {total_output_tokens:,}")

print("\n========== COSTO GPT-5-MINI ==========")
print(f"Precios: input ${PRICE_IN_USD_PER_1M_INPUT}/1M, output ${PRICE_OUT_USD_PER_1M_OUTPUT}/1M")
print(f"Tipo de cambio usado: 1 USD = {USD_TO_MXN} MXN")
print(f"\nEscenario NORMAL (sin Batch):")
print(f"  USD: ${usd_normal:,.4f}  |  MXN: ${mxn_normal:,.2f}")
print(f"\nEscenario BATCH API (-50%):")
print(f"  USD: ${usd_batch:,.4f}   |  MXN: ${mxn_batch:,.2f}")

print("\nNotas:")
print("- El cálculo de input usa el prompt real (prefijo común + respuestas por lote).")
print("- Ajusta AVG_OUT_TOK_PER_RESP si tu salida es más larga/corta.")
print("- Si desactivas USE_PROMPT_CACHING, todo el input se cobra a tarifa estándar.")
