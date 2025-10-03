import tiktoken
from base_spss import BaseDatos

# Modelo que vas a usar (gpt-5-mini)
MODEL_NAME = "gpt-5-mini"

# Cargar base de datos
bd = BaseDatos("db/Hamm_2025_18_03_09_27-p3.sav")

# Tokenizador para el modelo
enc = tiktoken.encoding_for_model(MODEL_NAME)

# Extraer respuestas de p3
respuestas = bd.df["p3"].tolist()

# Calcular tokens por cada respuesta
tokens_por_resp = [len(enc.encode(r)) for r in respuestas]

# Total tokens
total_tokens = sum(tokens_por_resp)

print(f"Total de respuestas: {len(respuestas)}")
print(f"Tokens totales: {total_tokens}")
print(f"Promedio tokens por respuesta: {total_tokens/len(respuestas):.2f}")