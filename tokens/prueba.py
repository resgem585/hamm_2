import os
from dotenv import load_dotenv
from openai import OpenAI

# Cargar variables del archivo .env
load_dotenv()

# Inicializar cliente con la API key
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Crear la respuesta
response = client.responses.create(
    model="gpt-5",
    input="Write a one-sentence bedtime story about a unicorn."
)

# Imprimir el texto de salida
print(response.output_text)
