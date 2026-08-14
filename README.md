# Agente Analista Empresarial — RAG vs. Full-Context
 
Agente de IA basado en FastAPI + LangChain + Gemini, diseñado para cargar contratos en PDF y consultarlos en lenguaje natural. El proyecto expone **dos arquitecturas de recuperación de información en paralelo** (RAG clásico y full-context) para comparar sus ventajas y limitaciones en la práctica.
 
## Tabla de contenidos
 
- [Arquitectura](#arquitectura)
- [Requisitos previos](#requisitos-previos)
- [Instalación y ejecución](#instalación-y-ejecución)
- [Variables de entorno](#variables-de-entorno)
- [Endpoints disponibles](#endpoints-disponibles)
- [RAG vs. Full-Context: por qué existen ambos](#rag-vs-full-context-por-qué-existen-ambos)
- [Scripts auxiliares](#scripts-auxiliares)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Solución de problemas comunes](#solución-de-problemas-comunes)
## Arquitectura
 
- **Backend**: FastAPI (Python) corriendo en Docker.
- **LLM**: Google Gemini (`gemini-3.1-flash-lite`) vía `langchain-google-genai`.
- **Embeddings**: `gemini-embedding-001`.
- **Base de datos vectorial**: ChromaDB, persistida en disco (`./chroma_data`).
- **Extracción de PDF**: `pypdf` (vía `PyPDFLoader` de LangChain).
- **Memoria conversacional**: en memoria RAM (`dict` por `sesion_id`), se reinicia si el contenedor se reinicia.
## Requisitos previos
 
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) instalado y corriendo.
- Una API key de Google Gemini (obtenla en [Google AI Studio](https://aistudio.google.com/)).
- [Postman](https://www.postman.com/downloads/) (u otra herramienta similar) para probar los endpoints.
## Instalación y ejecución
 
1. Clona o descarga este repositorio.
2. Crea un archivo `.env` en la raíz del proyecto (mismo nivel que `docker-compose.yml`) con tu API key:
```
   GOOGLE_API_KEY=tu_api_key_aquí
```
3. Levanta el contenedor:
```powershell
   docker-compose up --build
```
4. La API queda disponible en `http://localhost:8000`.
Para reconstruir desde cero después de cambiar dependencias (`requirements.txt`) o si algo queda en un estado raro:
```powershell
docker-compose build --no-cache
docker-compose up
```
 
## Variables de entorno
 
| Variable | Descripción |
|---|---|
| `GOOGLE_API_KEY` | API key de Google Gemini. Requerida para el chat y los embeddings. |
 
## Endpoints disponibles
 
Todos los endpoints se prueban contra `http://localhost:8000`.
 
### `POST /cargar_documento`
Sube e indexa un PDF en la base vectorial.
 
- **Body**: `form-data`, campo `archivo` (tipo `File`), con el PDF.
- **Respuesta**:
```json
  {
    "mensaje": "El documento 'contrato.pdf' ha sido procesado e indexado exitosamente.",
    "fragmentos_texto": 12
  }
```
 
### `GET /listar_documentos`
Lista los documentos únicos indexados y cuántos fragmentos tiene cada uno.
 
- **Respuesta**:
```json
  {
    "documentos": [
      { "nombre": "contrato.pdf", "cantidad_fragmentos": 12 }
    ]
  }
```
 
### `POST /resumen_documentos`
Genera un resumen breve de **cada** documento indexado, por separado, usando su contenido completo (no fragmentos sueltos).
 
- **Body**: ninguno.
- **Respuesta**:
```json
  {
    "resumenes": [
      { "documento": "contrato.pdf", "resumen": "..." }
    ]
  }
```
 
### `POST /preguntar` — Full-Context
Responde preguntas libres mandando el **contenido completo** de todos los contratos cargados al modelo (sin buscar fragmentos por similitud).
 
- **Body**:
```json
  { "sesion_id": "sesion-01", "pregunta": "¿Cuánto dura el contrato de arriendo del lote?" }
```
- **Respuesta**:
```json
  { "respuesta": "..." }
```
- Mantiene memoria conversacional por `sesion_id`.
### `POST /preguntar_rag` — RAG clásico
Endpoint gemelo de `/preguntar`, pero usando recuperación de fragmentos por similitud vectorial (MMR, `k=8`), como en un RAG tradicional. Se mantiene para comparar ambas arquitecturas en vivo.
 
- **Body**: igual que `/preguntar`.
- **Respuesta**:
```json
  {
    "respuesta": "...",
    "fragmentos_recuperados": [
      { "documento": "contrato.pdf", "pagina": 1, "fragmento": "..." }
    ]
  }
```
- `fragmentos_recuperados` muestra exactamente qué pedazos de texto vio el modelo — útil para explicar por qué a veces el RAG se pierde un dato puntual que no cayó entre los fragmentos recuperados.
- No comparte memoria conversacional con `/preguntar` (sesión independiente), para no mezclar resultados de ambas arquitecturas durante una demo.
## RAG vs. Full-Context: por qué existen ambos
 
Este proyecto expone intencionalmente dos formas de responder preguntas, para demostrar que **la arquitectura correcta depende de la escala del corpus**, no de cuál es "mejor" en abstracto:
 
| | `/preguntar` (Full-Context) | `/preguntar_rag` (RAG) |
|---|---|---|
| Qué le llega al modelo | Todo el texto de todos los documentos | Solo los `k` fragmentos más similares a la pregunta |
| Precisión en datos puntuales | Alta — el modelo lee todo | Puede fallar si el dato no cae entre los fragmentos recuperados |
| Escala a miles de documentos | No — no cabe en la ventana de contexto | Sí — es su razón de ser |
| Cuándo usarlo | Corpus pequeño (decenas de documentos) | Corpus grande (cientos/miles de documentos) |
 
Para un puñado de contratos (el caso de este proyecto), full-context es más confiable. RAG se vuelve necesario cuando el corpus crece tanto que ya no cabe completo en una sola llamada al modelo.
 
## Scripts auxiliares
 
Estos scripts se corren **localmente**, fuera de Docker (necesitan que instales sus dependencias con `pip install -r requirements.txt` en tu máquina, o al menos `google-generativeai` para `modelos.py`):
 
- **`modelos.py`**: consulta la API de Google y lista qué modelos de chat y de embeddings están disponibles para tu API key. Útil cuando Google retira o restringe un modelo y hay que buscar el reemplazo vigente.
```powershell
  python modelos.py
```
- **`revisar_db.py`**: lista los documentos que hay actualmente en la base vectorial de Chroma (`./chroma_data`), leyendo directamente su metadata.
```powershell
  python revisar_db.py
```
 
## Estructura del proyecto
 
```
agente_expo/
├── main.py                # API FastAPI: endpoints de carga, resumen y preguntas
├── modelos.py              # Script auxiliar: lista modelos Gemini disponibles
├── revisar_db.py           # Script auxiliar: inspecciona la base vectorial
├── requirements.txt         # Dependencias Python
├── Dockerfile               # Imagen del contenedor
├── docker-compose.yml       # Orquestación del servicio
├── .env                     # Variables de entorno (NO se sube a git)
└── chroma_data/              # Base vectorial persistida (se genera en runtime, NO se sube a git)
```
 
## Solución de problemas comunes
 
- **`ModuleNotFoundError` tras agregar una dependencia nueva**: reconstruye sin caché: `docker-compose build --no-cache`.
- **Error `404 model not found` o `no longer available to new users`**: el modelo de Gemini configurado en `main.py` puede haber sido retirado o restringido por Google. Corre `python modelos.py` localmente para ver qué modelos están disponibles hoy para tu API key, y actualiza el nombre del modelo en `main.py`.
- **`docker-compose.yml: the attribute 'version' is obsolete`**: es solo una advertencia, no un error. Se puede eliminar la línea `version: '3.8'` del archivo sin afectar nada.
- **Respuestas que se cortan a mitad de una frase**: revisa `max_output_tokens` en la configuración del LLM en `main.py`; si el corte ocurre en `/preguntar_rag` y la respuesta suena "completa" pero incompleta en contenido, es más probable que sea un problema de recuperación (el fragmento relevante no fue seleccionado) que de límite de tokens — compara con `/preguntar` para confirmar.
 