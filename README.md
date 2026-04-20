Este proyecto implementa un chatbot de soporte para preguntas frecuentes usando arquitectura RAG
(Retrieval-Augmented Generation). El sistema procesa un documento de texto plano con
documentación interna de una empresa HR SaaS, lo divide en fragmentos o chunks, genera
embeddings para cada fragmento y recupera los más relevantes para responder consultas de usuarios
de forma fundamentada.
La salida principal del sistema es un JSON con exactamente estas tres claves: user_question,
system_answer y chunks_related.
Además, el proyecto incluye un evaluador opcional que puntúa la calidad de la respuesta y justifica el
resultado sin alterar el formato obligatorio de la salida principal.
Esta versión fue adaptada para funcionar con Python 3.14.3 en Windows, evitando dependencias
pesadas que suelen fallar en ese entorno cuando no hay compilador C/C++ instalado. Por eso utiliza
librería estándar de Python para lectura de archivos, manejo de JSON, cálculo de similitud y llamadas
HTTP, junto con un backend local de embeddings por hashing como fallback y una integración
opcional con OpenAI vía REST.
Objetivo
El objetivo del proyecto es construir un sistema RAG autocontenido que procese un documento de
FAQs, lo segmente en 20 o más chunks significativos, genere embeddings, almacene los chunks y sus
vectores, reciba preguntas de usuarios, recupere contexto relevante mediante búsqueda vectorial y
genere respuestas trazables basadas en ese contexto.
Estructura del proyecto
rag_faq_project_py314/
|
|-- data/
|   `-- faq_document.txt
|
|-- outputs/
|   |-- index.json
|   `-- sample_queries.json
|
|-- prompts/
|   |-- rag_system_prompt.txt
|   |-- rag_user_prompt.txt
|   |-- evaluator_system_prompt.txt
|   |-- evaluator_user_prompt.txt
|   |-- rewrite_query_prompt.txt
|   `-- strict_grounding_prompt.txt
|
|-- src/
|   |-- rag_utils.py
|   |-- build_index.py
|   |-- query.py
|   |-- evaluate_answer.py
|   `-- main.py
Página 1
|
|-- .env.example
|-- requirements.txt
`-- README.md
Requisitos
• Python 3.14.3 o compatible.
• No requiere dependencias externas obligatorias para funcionar en modo local.
• API key de OpenAI opcional si se quiere usar embeddings y generación remota.
Instalación
1. Clonar o descargar el repositorio
git clone <URL_DEL_REPOSITORIO>
cd rag_faq_project_py314
2. Crear un entorno virtual opcional
Windows
python -m venv .venv
.venv\Scripts\activate
Linux / macOS
python -m venv .venv
source .venv/bin/activate
3. Instalar dependencias
pip install -r requirements.txt
Nota: requirements.txt puede estar vacío o contener solo comentarios, porque esta versión fue preparada para
funcionar con librería estándar de Python.
Configuración
Crear un archivo .env a partir de .env.example:
OPENAI_API_KEY=tu_api_key_aqui
USE_OPENAI=false
EMBEDDING_MODEL=text-embedding-3-small
CHAT_MODEL=gpt-4.1-mini
TOP_K=3
CHUNK_SIZE=80
CHUNK_OVERLAP=20
INDEX_PATH=outputs/index.json
FAQ_PATH=data/faq_document.txt
Modos de ejecución
• USE_OPENAI=false - usa embeddings locales por hashing y respuesta heurística. No necesita
internet ni API key.
• USE_OPENAI=true - si además definís OPENAI_API_KEY, usa OpenAI vía REST para
embeddings y generación de respuesta.
Cómo ejecutar
1. Construir el índice
python src/build_index.py
Página 2
1 carga el documento fuente,
2 lo divide en chunks,
3 genera embeddings,
4 y guarda chunks + embeddings en outputs/index.json.
2. Consultar el sistema
python src/query.py "How can an employee reset a forgotten password?"
3. Consultar con evaluación opcional
python src/query.py "How can an employee reset a forgotten password?" --with_eval
Ejemplo de salida esperada
{
}
  "user_question": "How can an employee reset a forgotten password?",
  "system_answer": "If an employee forgets a password, the employee should select the 'Forgot password' link on the login page, enter the registered email address, and follow the reset instructions sent by email.",
  "chunks_related": [
    {
      "chunk_id": 2,
      "text": "If an employee forgets a password, the employee should select the 'Forgot password' link on the login page..."
    },
    {
      "chunk_id": 3,
      "text": "The system asks for the email address registered in the platform and sends a password reset email..."
    }
  ]
Importante: la salida principal obligatoria contiene únicamente user_question, system_answer y chunks_related.
La evaluación va separada para no romper la rúbrica.
Estrategia de chunking
Se utiliza chunking por tamaño con solapamiento.
El documento se divide en fragmentos de aproximadamente CHUNK_SIZE palabras y se conserva
una superposición de CHUNK_OVERLAP palabras entre chunks consecutivos. Esta estrategia permite
cubrir el 100% del documento, preservar continuidad semántica entre fragmentos vecinos y evitar
cortar instrucciones, reglas o procedimientos en puntos arbitrarios.
Método de búsqueda
El sistema utiliza una búsqueda híbrida simple: - componente vectorial, usando similitud coseno entre
el embedding de la pregunta y el embedding del chunk; - componente léxico, usando superposición de
tokens relevantes.
El score final combina ambas señales para mejorar la recuperación, especialmente en preguntas
concretas como procedimientos, errores o acciones específicas. Este enfoque satisface el requisito de
búsqueda vectorial y agrega una capa liviana de matching léxico para mejorar precisión.
Arquitectura RAG
Este proyecto implementa el flujo clásico de RAG en dos etapas: 1. Recuperación. Se buscan los
chunks más relevantes para la consulta del usuario. 2. Generación. Se arma una respuesta usando
únicamente el contexto recuperado.
Página 3
Este enfoque permite trabajar con documentación actualizable sin reentrenar el modelo, mejora la
transparencia porque expone los chunks usados y reduce alucinaciones al anclar la respuesta en
contexto real.
Organización modular
La lógica del sistema está separada en módulos con responsabilidades claras.
Funciones principales en src/rag_utils.py: - read_text_file() - split_into_chunks() 
generate_embeddings() - cosine_similarity() - hybrid_search() - generate_answer() 
evaluate_response()
Scripts principales: - src/build_index.py: pipeline de indexación - src/query.py: pipeline de consulta 
src/evaluate_answer.py: evaluador opcional - src/main.py: punto de entrada o demo rápida
Compatibilidad con Python 3.14.3
Esta versión evita librerías como numpy, scikit-learn o tiktoken, que pueden generar problemas de
instalación en Windows con Python 3.14 si no hay compilador disponible.
Por eso, el proyecto fue preparado para funcionar con librería estándar, backend local de embeddings
por hashing, cálculo manual de similitud coseno y llamadas HTTP directas si se usa OpenAI.
Entregables incluidos
El repositorio incluye: - documento fuente en data/faq_document.txt - pipeline de indexación en
src/build_index.py - pipeline de consulta en src/query.py - ejemplos en outputs/sample_queries.json 
README con instalación, configuración y uso - archivo .env.example - evaluador opcional separado
Nota final
La salida principal del sistema contiene exactamente estas tres claves: user_question, system_answer
y chunks_related.
El evaluador es opcional y se ejecuta por separado o mediante la bandera --with_eval, para no alterar
el formato obligatorio de la respuesta principal