import os
import shutil
from collections import defaultdict
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

# LangChain y Gemini
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document
from langchain.chains.history_aware_retriever import create_history_aware_retriever

# Cargar variables de entorno (.env)
load_dotenv()

# Iniciar aplicación FastAPI
app = FastAPI(title="Agente Analista Empresarial")

# 1. Configuración de Modelos (El Cerebro)
llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0, max_output_tokens=8192)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# 2. Configuración de ChromaDB (Memoria a Largo Plazo en Disco Duro)
PERSIST_DIRECTORY = "./chroma_data"
vectorstore = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)

# 3. Configuración de Memoria a Corto Plazo (RAM)
historial_chat = {}

# Modelo de datos para recibir preguntas en JSON
class PreguntaRequest(BaseModel):
    sesion_id: str
    pregunta: str

@app.post("/cargar_documento")
async def cargar_documento(archivo: UploadFile = File(...)):
    """Endpoint para ingerir contratos o estatutos en PDF"""
    if not archivo.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Solo se permiten archivos PDF.")
    
    file_path = f"./{archivo.filename}"
    
    # Guardar temporalmente en el contenedor
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(archivo.file, buffer)
        
    try:
        # Ingesta y partición (Chunking) del texto
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        splits = text_splitter.split_documents(docs)

       # Generar vectores y guardar en disco duro
        vectorstore.add_documents(splits)

        # Limpieza
        os.remove(file_path)

        return {
            "mensaje": f"El documento '{archivo.filename}' ha sido procesado e indexado exitosamente.",
            "fragmentos_texto": len(splits),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _obtener_chunks_por_documento():
    """Trae TODOS los chunks guardados en Chroma y los agrupa por documento de origen
    (usando el metadata 'source' que PyPDFLoader asigna al nombre del archivo).
    Devuelve un dict: { nombre_archivo: [ (pagina, texto), ... ] } ordenado por página."""
    datos = vectorstore.get(include=["metadatas", "documents"])

    agrupado = defaultdict(list)
    for metadata, texto in zip(datos["metadatas"], datos["documents"]):
        fuente = metadata.get("source", "documento_desconocido")
        # PyPDFLoader guarda la ruta con la que se cargó el archivo (p. ej. "./contrato.pdf")
        nombre = os.path.basename(fuente)
        pagina = metadata.get("page", 0)
        agrupado[nombre].append((pagina, texto))

    # Ordenar los chunks de cada documento por número de página para que el resumen
    # respete el orden original del contrato, no el orden random en que Chroma los devuelve.
    for nombre in agrupado:
        agrupado[nombre].sort(key=lambda par: par[0])

    return agrupado


@app.get("/listar_documentos")
async def listar_documentos():
    """Devuelve la lista de documentos únicos indexados en la base vectorial,
    junto con la cantidad de fragmentos (chunks) que tiene cada uno."""
    agrupado = _obtener_chunks_por_documento()

    if not agrupado:
        return {"documentos": [], "mensaje": "No hay documentos indexados todavía."}

    return {
        "documentos": [
            {"nombre": nombre, "cantidad_fragmentos": len(chunks)}
            for nombre, chunks in agrupado.items()
        ]
    }


@app.post("/resumen_documentos")
async def resumen_documentos():
    """Genera un resumen breve de CADA documento indexado, por separado.
    A diferencia de /preguntar (que solo trae los 3 fragmentos más parecidos
    de TODA la base), aquí se recupera el contenido completo de cada documento
    y se resume de forma independiente, así se cubren todos los contratos
    cargados y no solo el que sea más "relevante" para una búsqueda genérica."""
    agrupado = _obtener_chunks_por_documento()

    if not agrupado:
        return {"resumenes": [], "mensaje": "No hay documentos indexados todavía."}

    resumen_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Eres un analista empresarial experto. A continuación se te entrega el "
         "contenido completo (o parcial, si es muy extenso) de un contrato o documento. "
         "Genera un resumen breve y profesional (máximo 5-6 líneas) que indique: "
         "de qué trata el documento, las partes involucradas si se mencionan, y "
         "los puntos clave o cláusulas más relevantes."),
        ("human", "Contenido del documento:\n\n{contenido}"),
    ])
    cadena_resumen = resumen_prompt | llm

    resultados = []
    for nombre, chunks in agrupado.items():
        contenido_completo = "\n\n".join(texto for _pagina, texto in chunks)

        # Límite de seguridad para no exceder la ventana de contexto del modelo
        # en documentos muy largos (aprox. ~120k caracteres).
        MAX_CARACTERES = 120_000
        if len(contenido_completo) > MAX_CARACTERES:
            contenido_completo = contenido_completo[:MAX_CARACTERES]

        try:
            respuesta = cadena_resumen.invoke({"contenido": contenido_completo})
            resumen_texto = respuesta.content
        except Exception as e:
            resumen_texto = f"No se pudo generar el resumen: {str(e)}"

        resultados.append({"documento": nombre, "resumen": resumen_texto})

    return {"resumenes": resultados}


@app.post("/preguntar")
async def preguntar(request: PreguntaRequest):
    """Endpoint para consultar al agente.

    NOTA DE DISEÑO: en vez de "RAG" clásico (buscar los k fragmentos más
    parecidos con embeddings), aquí se manda el contenido COMPLETO de todos
    los contratos cargados directamente al modelo. El RAG con recuperación
    de fragmentos existe para corpus gigantes donde es imposible meter todo
    el contenido en una sola llamada; para un puñado de contratos, Gemini
    tiene ventana de contexto de sobra para leerlos completos y no hay razón
    para arriesgarse a que el buscador de similitud se salte una cláusula
    relevante. Esto es exactamente lo que hace /resumen_documentos, aplicado
    aquí también a las preguntas libres."""
    agrupado = _obtener_chunks_por_documento()

    if not agrupado:
        return {"respuesta": "No hay documentos indexados todavía. Carga al menos un PDF con /cargar_documento."}

    # Armar un bloque de contexto con el contenido completo de cada documento,
    # etiquetado por nombre, para que el modelo sepa de qué contrato es cada parte.
    bloques = []
    for nombre, chunks in agrupado.items():
        contenido = "\n\n".join(texto for _pagina, texto in chunks)
        bloques.append(f"=== DOCUMENTO: {nombre} ===\n{contenido}")
    contexto_completo = "\n\n".join(bloques)

    # Límite de seguridad para no exceder la ventana de contexto del modelo
    # si llegan a cargarse muchos contratos muy extensos a la vez.
    MAX_CARACTERES = 500_000
    if len(contexto_completo) > MAX_CARACTERES:
        contexto_completo = contexto_completo[:MAX_CARACTERES]

    # Iniciar el hilo de conversación si es un usuario nuevo
    if request.sesion_id not in historial_chat:
        historial_chat[request.sesion_id] = []

    chat_history = historial_chat[request.sesion_id]

    qa_system_prompt = (
        "Eres un analista empresarial experto. A continuación se te entrega el "
        "contenido completo de todos los contratos disponibles, cada uno "
        "delimitado por '=== DOCUMENTO: nombre ==='. Usa ese contenido para "
        "responder con precisión técnica y profesional, indicando de qué "
        "contrato sacas cada dato cuando haya más de uno cargado. "
        "Si la respuesta no está en ninguno de los documentos, indica "
        "claramente que no tienes esa información.\n\n{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    cadena = qa_prompt | llm
    respuesta = cadena.invoke({
        "input": request.pregunta,
        "chat_history": chat_history,
        "context": contexto_completo,
    })
    respuesta_texto = respuesta.content

    # Aviso de diagnóstico: si la respuesta no termina en un signo de puntuación
    # normal, es probable que se haya cortado por el límite de max_output_tokens.
    if respuesta_texto and respuesta_texto.strip()[-1] not in ".!?:\"'”)":
        print(
            f"[AVISO] La respuesta para sesion_id='{request.sesion_id}' podría "
            f"haberse cortado por límite de tokens (no termina en puntuación). "
            f"Longitud: {len(respuesta_texto)} caracteres."
        )

    # Actualizar la memoria en la RAM para la próxima pregunta
    historial_chat[request.sesion_id].extend([
        HumanMessage(content=request.pregunta),
        AIMessage(content=respuesta_texto)
    ])

    return {"respuesta": respuesta_texto}
 
 
@app.post("/preguntar_rag")
async def preguntar_rag(request: PreguntaRequest):
    """Endpoint GEMELO de /preguntar, pero con RAG clásico (recuperación de
    fragmentos por similitud vectorial) en vez de mandar el contenido completo.
 
    Se deja disponible A PROPÓSITO, junto a /preguntar, para poder comparar
    en vivo las dos arquitecturas con la misma pregunta:
      - /preguntar        -> full-context: manda todos los documentos completos.
                              Ideal cuando el corpus es chico (como estos contratos).
      - /preguntar_rag     -> RAG: busca los k fragmentos más parecidos con
                              embeddings. Ideal cuando el corpus es gigante
                              (miles de documentos) y no cabe todo en una sola
                              llamada, aunque puede perderse datos puntuales
                              que no queden entre los fragmentos recuperados."""
    # MMR (Maximal Marginal Relevance): k=8 trae más fragmentos que una
    # similitud pura de k=3, y fetch_k=20 + diversidad evita que los 8
    # resultados sean variaciones casi idénticas del mismo párrafo.
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 8, "fetch_k": 20, "lambda_mult": 0.5},
    )
 
    if request.sesion_id not in historial_chat:
        historial_chat[request.sesion_id] = []
 
    chat_history = historial_chat[request.sesion_id]
 
    # Fase A: Reformular pregunta usando el historial (Memoria a Corto Plazo)
    contextualize_system_prompt = (
        "Dada la conversación previa y una pregunta reciente del usuario, "
        "reformula la pregunta para que se entienda de forma independiente. "
        "NO la respondas, solo reformúlala si es estrictamente necesario."
    )
    contextualize_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_prompt)
 
    # Fase B: Generar respuesta basada SOLO en los fragmentos recuperados
    qa_system_prompt = (
        "Eres un analista empresarial experto. Usa los fragmentos de contexto "
        "recuperados para responder con precisión técnica y profesional. "
        "Si la respuesta no está en los fragmentos, indica claramente que no "
        "tienes esa información.\n\n{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
 
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
 
    response = rag_chain.invoke({"input": request.pregunta, "chat_history": chat_history})
    respuesta_texto = response["answer"]
 
    # Los fragmentos recuperados, para que en la demo puedas MOSTRAR
    # exactamente qué pedazos de texto vio el modelo (o no vio).
    fragmentos_usados = [
        {
            "documento": os.path.basename(doc.metadata.get("source", "desconocido")),
            "pagina": doc.metadata.get("page", 0),
            "fragmento": doc.page_content[:300],
        }
        for doc in response.get("context", [])
    ]
 
    # No actualiza historial_chat (es una sesión independiente de /preguntar,
    # para no mezclar memoria entre las dos arquitecturas durante la demo).
 
    return {"respuesta": respuesta_texto, "fragmentos_recuperados": fragmentos_usados}