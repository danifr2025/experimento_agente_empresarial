import os
import google.generativeai as genai
from dotenv import load_dotenv

# Cargar variables de entorno del archivo .env
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("❌ Error: No se encontró la variable GOOGLE_API_KEY en el archivo .env")
else:
    genai.configure(api_key=api_key)

    print("==================================================")
    print("🤖 MODELOS PARA CHAT Y GENERACIÓN DE TEXTO")
    print("==================================================")
    for model in genai.list_models():
        if "generateContent" in model.supported_generation_methods:
            print(f"• Nombre técnico : {model.name}")
            print(f"  Nombre visible : {model.display_name}")
            print(f"  Descripción    : {model.description}\n")

    print("==================================================")
    print("🧠 MODELOS PARA EMBEDDINGS (VECTORES)")
    print("==================================================")
    for model in genai.list_models():
        if "embedContent" in model.supported_generation_methods:
            print(f"• Nombre técnico : {model.name}")
            print(f"  Nombre visible : {model.display_name}\n")