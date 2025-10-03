import os, time
from dotenv import load_dotenv
from openai import OpenAI

# ======= PRECIOS Y FX (ajusta a los reales) =======
USD_TO_MXN = 18.3
PRICE_INPUT_PER_1K = 0.005  # USD / 1K tokens (input)
PRICE_OUTPUT_PER_1K = 0.015  # USD / 1K tokens (output)
PRICE_INPUT = PRICE_INPUT_PER_1K / 1000.0
PRICE_OUTPUT = PRICE_OUTPUT_PER_1K / 1000.0

MODEL = "gpt-5"
PROMPT = "Write a one-sentence bedtime story about a unicorn."


# ======= TOKEN COUNT con tiktoken =======
def get_encoder(model: str):
    try:
        import tiktoken
        # Intenta el encoding específico del modelo
        try:
            return tiktoken.encoding_for_model(model)
        except KeyError:
            # Fallback razonable para modelos nuevos
            # cl100k_base funciona bien para GPT-4/3.5; si usas modelos "o*" usa o200k_base si lo tienes.
            return tiktoken.get_encoding("cl100k_base")
    except ImportError:
        return None


def count_tokens_text(text: str, model: str) -> int:
    enc = get_encoder(model)
    if enc is None:
        return None  # tiktoken no instalado
    return len(enc.encode(text))


# ======= INIT =======
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ======= ESTIMACIÓN PREVIA (tiktoken) =======
pre_input_tokens = count_tokens_text(PROMPT, MODEL)
pre_usd_cost = (pre_input_tokens or 0) * PRICE_INPUT
pre_mxn_cost = pre_usd_cost * USD_TO_MXN

print(">>> ESTIMACIÓN PREVIA (tiktoken)")
print(f"Input tokens (estimados): {pre_input_tokens}")
print(f"Costo estimado solo prompt: USD {pre_usd_cost:.6f} | MXN {pre_mxn_cost:.2f}")

# ======= RUN con RAW HEADERS =======
start = time.time()
raw = client.responses.with_raw_response.create(
    model=MODEL,
    input=PROMPT
)
elapsed = time.time() - start
resp = raw.parse()

# ======= USAGE REAL =======
usage = getattr(resp, "usage", None)
in_tok = getattr(usage, "input_tokens", 0) if usage else 0
out_tok = getattr(usage, "output_tokens", 0) if usage else 0
tot_tok = getattr(usage, "total_tokens", 0) if usage else (in_tok + out_tok)

usd_cost = (in_tok * PRICE_INPUT) + (out_tok * PRICE_OUTPUT)
mxn_cost = usd_cost * USD_TO_MXN

headers = raw.headers or {}
org = headers.get("openai-organization")
processing_ms = headers.get("openai-processing-ms")
api_version = headers.get("openai-version")
request_id = headers.get("x-request-id")

# ======= PRINT =======
print("\n=== RESULTADO ===")
print("Texto:", getattr(resp, "output_text", "").strip())

print("\n--- TOKENS ---")
print(f"Estimado (tiktoken) input: {pre_input_tokens}")
print(f"Real API -> input: {in_tok} | output: {out_tok} | total: {tot_tok}")

print("\n--- COSTO (real con usage) ---")
print(f"USD: {usd_cost:.6f}")
print(f"MXN: {mxn_cost:.2f}  (FX={USD_TO_MXN})")
print(f"Tarifas usadas (ejemplo): in={PRICE_INPUT_PER_1K}/1K, out={PRICE_OUTPUT_PER_1K}/1K")

print("\n--- TIEMPO ---")
print(f"Local: {elapsed:.2f} s")
print(f"API Processing: {processing_ms} ms")

print("\n--- META ---")
print(f"Org: {org}")
print(f"API Version: {api_version}")
print(f"Request ID: {request_id}")
