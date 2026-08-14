from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
 
load_dotenv()
 
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore = Chroma(persist_directory="./chroma_data", embedding_function=embeddings)
 
# Obtener todos los metadatos almacenados en la base de datos
data = vectorstore.get()
sources = set()
 
for metadata in data["metadatas"]:
    if metadata and "source" in metadata:
        sources.add(metadata["source"])
 
print("--- DOCUMENTOS ALMACENADOS EN CHROMADB ---")
for src in sources:
    print(f"- {src}")