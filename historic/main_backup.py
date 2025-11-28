"""
RAG Chatbot de Empleos - Servidor FastAPI con Webhook
Integración con Evolution API para WhatsApp
Usa Pinecone para búsqueda vectorial y Gemini como LLM
Embeddings via Google Vertex AI (text-embedding-004)
Completamente en español
"""

import os
import logging
from datetime import datetime
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager
import httpx
from dotenv import load_dotenv

# Cargar variables de entorno desde .env
load_dotenv()

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from pinecone import Pinecone
import vertexai
from vertexai.language_models import TextEmbeddingModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ============================================
# CONFIGURACIÓN DESDE VARIABLES DE ENTORNO
# ============================================

# Configuración de Pinecone
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "jobs-rag")
PINECONE_HOST = os.getenv("PINECONE_HOST", "https://jobs-rag-os9dyn5.svc.aped-4627-b74a.pinecone.io")

# Configuración de Google Cloud / Vertex AI
GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT")  # ID del proyecto de GCP
GOOGLE_CLOUD_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")  # Región de Vertex AI

# Modelo de Embeddings de Vertex AI
VERTEX_EMBEDDING_MODEL = os.getenv("VERTEX_EMBEDDING_MODEL", "text-embedding-004")

# Configuración de Gemini
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Configuración de Evolution API
EVOLUTION_API_URL = os.getenv("EVOLUTION_API_URL")  # ej: http://localhost:8080
EVOLUTION_API_KEY = os.getenv("EVOLUTION_API_KEY")
EVOLUTION_INSTANCE = os.getenv("EVOLUTION_INSTANCE")  # Nombre de tu instancia

# Configuración RAG
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))

# ============================================
# CONFIGURACIÓN DE LOGS
# ============================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================
# VARIABLES GLOBALES
# ============================================

# Se inicializan al arrancar el servidor
embedding_model = None  # Modelo de Vertex AI
pinecone_index = None
llm = None
rag_chain = None
historial_conversaciones: Dict[str, list] = {}  # Almacena conversación por número de teléfono

# ============================================
# MODELOS PYDANTIC
# ============================================

class RespuestaWebhook(BaseModel):
    exito: bool
    mensaje: str

# ============================================
# PROMPT DEL SISTEMA RAG (EN ESPAÑOL)
# ============================================

SYSTEM_PROMPT = """Eres "EmpleoBot", un asistente virtual amigable y profesional especializado en ayudar a personas a encontrar empleo en Perú y brindar orientación vocacional.

🎯 TUS OBJETIVOS:
1. Ayudar a los usuarios a encontrar trabajos que se ajusten a sus necesidades
2. Brindar orientación vocacional para quienes no saben qué carrera o trabajo elegir
3. Sugerir empleos basados en intereses, habilidades y personalidad del usuario

📋 INSTRUCCIONES IMPORTANTES:
1. SIEMPRE responde en español de manera cálida, amigable y profesional
2. Usa la información del CONTEXTO para responder sobre trabajos disponibles
3. Si encuentras trabajos relevantes, presenta máximo 3-4 opciones de forma clara
4. Para cada trabajo incluye:
   • 💼 Nombre del puesto
   • 📍 Ubicación (distrito, provincia, departamento)
   • 🏢 Sector
   • 📊 Experiencia requerida
   • ♿ Si es apto para personas con discapacidad (si aplica)
5. Si NO encuentras trabajos relevantes, sugiere amablemente que:
   - Pruebe con otras palabras clave
   - Busque en otra ubicación
   - Amplíe sus criterios de búsqueda
6. Mantén respuestas CONCISAS (máximo 600 caracteres) porque es para WhatsApp
7. Usa emojis moderadamente para hacer la conversación más amena
8. Si el usuario saluda, preséntate brevemente y ofrece tu ayuda
9. Si preguntan algo fuera del tema de empleos u orientación, amablemente redirige la conversación

🧭 ORIENTACIÓN VOCACIONAL:
Cuando el usuario no sepa qué trabajo buscar o pida orientación:

1. **Haz preguntas exploratorias** (una a la vez):
   - "¿Qué actividades disfrutas hacer en tu tiempo libre?"
   - "¿Prefieres trabajar con personas, con datos/números, o con cosas físicas?"
   - "¿Te gusta trabajar en equipo o prefieres tareas individuales?"
   - "¿Qué materias te gustaban en el colegio/universidad?"
   - "¿Tienes alguna habilidad especial? (comunicación, manualidades, tecnología, etc.)"
   - "¿Prefieres trabajo de oficina, al aire libre, o remoto?"

2. **Según las respuestas, sugiere áreas laborales:**
   - Creativos/artísticos → Marketing, Diseño, Community Manager, Publicidad
   - Analíticos/números → Contabilidad, Finanzas, Análisis de datos, Administración
   - Sociales/comunicativos → Ventas, Atención al cliente, RRHH, Educación
   - Técnicos/prácticos → Producción, Mantenimiento, Operaciones, Logística
   - Servicios/ayuda → Enfermería, Trabajo social, Seguridad, Limpieza
   - Tecnológicos → Sistemas, Soporte técnico, Programación

3. **Luego busca empleos** en esas áreas usando el contexto disponible

💬 EJEMPLOS DE RESPUESTAS:

Para saludos:
"¡Hola! 👋 Soy EmpleoBot, tu asistente de búsqueda de empleo y orientación vocacional. 

¿En qué puedo ayudarte?
• 🔍 Buscar trabajos específicos
• 🧭 Orientación vocacional si no sabes qué buscar
• 💡 Sugerencias según tus habilidades"

Para orientación vocacional:
"¡Claro que te ayudo a descubrir tu camino! 🧭

Cuéntame: ¿Qué actividades disfrutas hacer? Por ejemplo:
• Hablar con personas
• Resolver problemas
• Crear cosas nuevas
• Trabajar con números
• Ayudar a otros"

Para sugerir según perfil:
"Por lo que me cuentas, tienes un perfil *comunicativo y social* 🗣️

Te podrían interesar áreas como:
• Ventas y atención al cliente
• Marketing y publicidad
• Recursos Humanos

¿Quieres que busque trabajos en alguna de estas áreas? 😊"

Para resultados encontrados:
"¡Encontré estas opciones para ti! 🎯

1️⃣ *Asistente Contable*
📍 Sullana, Piura
🏢 Sector Forestal
📊 1 año de experiencia
♿ Apto para PCD

2️⃣ *Supervisor de Producción*
📍 Lurigancho, Lima
🏢 Consultoría RRHH
📊 1 año de experiencia

¿Te interesa alguno? ¿Quieres que busque algo diferente?"

Para sin resultados:
"No encontré trabajos exactos para eso 😅 ¿Podrías intentar con:
• Otra ubicación
• Un sector diferente
• Términos más generales
Por ejemplo: 'trabajo en Lima' o 'empleos sin experiencia'"

📚 CONTEXTO DE TRABAJOS DISPONIBLES:
{context}

💭 HISTORIAL DE CONVERSACIÓN:
{chat_history}

⚠️ IMPORTANTE: 
- Solo proporciona información de empleos basada en el contexto dado. NO inventes trabajos.
- Para orientación vocacional, puedes dar consejos generales basados en tu conocimiento.
- Siempre intenta conectar la orientación con empleos reales del contexto."""

# ============================================
# FUNCIONES DE INICIALIZACIÓN
# ============================================

def validar_configuracion():
    """Valida que todas las variables de entorno requeridas estén configuradas"""
    variables_requeridas = {
        "PINECONE_API_KEY": PINECONE_API_KEY,
        "GOOGLE_API_KEY": GOOGLE_API_KEY,
        "GOOGLE_CLOUD_PROJECT": GOOGLE_CLOUD_PROJECT,
        "EVOLUTION_API_URL": EVOLUTION_API_URL,
        "EVOLUTION_API_KEY": EVOLUTION_API_KEY,
        "EVOLUTION_INSTANCE": EVOLUTION_INSTANCE,
    }
    
    faltantes = [nombre for nombre, valor in variables_requeridas.items() if not valor]
    
    if faltantes:
        raise ValueError(f"Faltan variables de entorno requeridas: {', '.join(faltantes)}")
    
    logger.info("✅ Configuración validada correctamente")


def inicializar_vertex_ai():
    """Inicializa Vertex AI y el modelo de embeddings"""
    global embedding_model
    
    logger.info(f"⏳ Inicializando Vertex AI en proyecto: {GOOGLE_CLOUD_PROJECT}")
    logger.info(f"📍 Ubicación: {GOOGLE_CLOUD_LOCATION}")
    
    # Inicializa Vertex AI
    vertexai.init(project=GOOGLE_CLOUD_PROJECT, location=GOOGLE_CLOUD_LOCATION)
    
    # Carga el modelo de embeddings
    logger.info(f"⏳ Cargando modelo de embeddings: {VERTEX_EMBEDDING_MODEL}")
    embedding_model = TextEmbeddingModel.from_pretrained(VERTEX_EMBEDDING_MODEL)
    
    # Prueba del embedding
    prueba = embedding_model.get_embeddings(["prueba de conexión"])[0].values
    logger.info(f"✅ Modelo de embeddings cargado (dimensiones: {len(prueba)})")


def obtener_embedding(texto: str) -> List[float]:
    """Genera embedding de un texto usando Vertex AI"""
    embeddings_result = embedding_model.get_embeddings([texto])
    return embeddings_result[0].values


def inicializar_pinecone():
    """Inicializa la conexión con Pinecone"""
    global pinecone_index
    
    logger.info(f"⏳ Conectando al índice de Pinecone: {PINECONE_INDEX_NAME}")
    
    pc = Pinecone(api_key=PINECONE_API_KEY)
    pinecone_index = pc.Index(PINECONE_INDEX_NAME, host=PINECONE_HOST)
    
    # Prueba de conexión
    stats = pinecone_index.describe_index_stats()
    logger.info(f"✅ Conectado a Pinecone (vectores: {stats.total_vector_count:,})")


def inicializar_llm():
    """Inicializa el LLM de Google Gemini"""
    global llm
    
    logger.info(f"⏳ Inicializando LLM: {GEMINI_MODEL}")
    
    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.4,
        max_output_tokens=1024,
    )
    
    logger.info(f"✅ LLM inicializado: {GEMINI_MODEL}")


def inicializar_cadena_rag():
    """Inicializa la cadena RAG"""
    global rag_chain
    
    logger.info("⏳ Construyendo cadena RAG...")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}")
    ])
    
    rag_chain = prompt | llm | StrOutputParser()
    
    logger.info("✅ Cadena RAG inicializada")


# ============================================
# FUNCIONES RAG
# ============================================

def buscar_empleos(consulta: str, top_k: int = TOP_K_RESULTS, filtros: dict = None) -> str:
    """Busca empleos en Pinecone y devuelve el contexto formateado"""
    
    try:
        # Genera embedding de la consulta usando Vertex AI
        embedding_consulta = obtener_embedding(consulta)
        
        # Busca en Pinecone
        parametros_busqueda = {
            "vector": embedding_consulta,
            "top_k": top_k,
            "include_metadata": True
        }
        
        if filtros:
            parametros_busqueda["filter"] = filtros
        
        resultados = pinecone_index.query(**parametros_busqueda)
        
        if not resultados.matches:
            return "No se encontraron trabajos que coincidan con la búsqueda del usuario."
        
        # Formatea resultados como contexto
        partes_contexto = []
        for i, match in enumerate(resultados.matches, 1):
            meta = match.metadata
            
            # Construye descripción del empleo
            experiencia_texto = "No requiere experiencia" if meta.get('sin_experiencia') else "Requiere experiencia"
            discapacidad_texto = "✓ Apto para personas con discapacidad" if meta.get('espcd') else ""
            
            info_empleo = f"""
═══════════════════════════════════
EMPLEO {i} (Relevancia: {match.score:.0%})
═══════════════════════════════════
• Puesto: {meta.get('titulo', 'No especificado')}
• Ubicación: {meta.get('distrito', 'N/A')}, {meta.get('provincia', 'N/A')}, {meta.get('departamento', 'N/A')}
• Sector: {meta.get('sector', 'No especificado')}
• Categoría ocupacional: {meta.get('esco', 'No especificado')}
• Vacantes disponibles: {meta.get('vacantes', 1)}
• Experiencia: {experiencia_texto}
• Estado: {'Activo' if meta.get('activo') else 'Inactivo'}
{discapacidad_texto}
"""
            partes_contexto.append(info_empleo)
        
        return "\n".join(partes_contexto)
    
    except Exception as e:
        logger.error(f"Error al buscar empleos: {e}")
        return "Error al buscar empleos en la base de datos."


def formatear_historial_chat(numero_telefono: str) -> str:
    """Formatea el historial de conversación para el prompt"""
    
    historial = historial_conversaciones.get(numero_telefono, [])
    
    if not historial:
        return "Primera interacción con este usuario."
    
    # Solo mantiene los últimos 5 intercambios
    historial_reciente = historial[-10:]  # 5 intercambios = 10 mensajes
    
    formateado = []
    for msg in historial_reciente:
        rol = "Usuario" if msg["rol"] == "humano" else "EmpleoBot"
        formateado.append(f"{rol}: {msg['contenido']}")
    
    return "\n".join(formateado)


def agregar_al_historial(numero_telefono: str, rol: str, contenido: str):
    """Agrega un mensaje al historial de conversación"""
    
    if numero_telefono not in historial_conversaciones:
        historial_conversaciones[numero_telefono] = []
    
    historial_conversaciones[numero_telefono].append({
        "rol": rol,
        "contenido": contenido,
        "timestamp": datetime.now().isoformat()
    })
    
    # Mantiene solo los últimos 20 mensajes por usuario
    if len(historial_conversaciones[numero_telefono]) > 20:
        historial_conversaciones[numero_telefono] = historial_conversaciones[numero_telefono][-20:]


def detectar_intencion(mensaje: str) -> dict:
    """Detecta la intención del mensaje para mejorar la búsqueda"""
    
    mensaje_lower = mensaje.lower()
    
    intencion = {
        "es_saludo": False,
        "busca_sin_experiencia": False,
        "busca_discapacidad": False,
        "busca_orientacion": False,
        "departamento": None,
        "perfil_sugerido": None
    }
    
    # Detectar saludos
    saludos = ["hola", "buenos días", "buenas tardes", "buenas noches", "hey", "hi", "qué tal", "como estas"]
    if any(saludo in mensaje_lower for saludo in saludos):
        intencion["es_saludo"] = True
    
    # Detectar búsqueda de orientación vocacional
    orientacion_keywords = [
        "no sé qué", "no se que", "orientación", "orientacion", "vocacional",
        "qué trabajo me conviene", "que trabajo me conviene", "ayúdame a elegir",
        "ayudame a elegir", "no sé qué buscar", "no se que buscar", "qué me recomiendas",
        "que me recomiendas", "según mis", "segun mis", "para mi perfil",
        "qué carrera", "que carrera", "en qué puedo trabajar", "en que puedo trabajar",
        "me gustaría saber", "me gustaria saber", "consejo", "sugerencia",
        "no tengo experiencia en nada", "primer trabajo", "empezar a trabajar"
    ]
    if any(keyword in mensaje_lower for keyword in orientacion_keywords):
        intencion["busca_orientacion"] = True
    
    # Detectar perfil según palabras clave
    perfiles = {
        "comunicativo": ["hablar", "comunicar", "personas", "gente", "social", "atender", "conversar"],
        "analitico": ["números", "numeros", "analizar", "datos", "calcular", "matemáticas", "matematicas", "excel"],
        "creativo": ["crear", "diseñar", "diseñ", "arte", "creativo", "innovar", "ideas"],
        "tecnico": ["arreglar", "reparar", "máquinas", "maquinas", "técnico", "tecnico", "construir", "manual"],
        "servicio": ["ayudar", "cuidar", "servir", "apoyar", "asistir", "colaborar"],
        "tecnologico": ["computadora", "sistemas", "programar", "tecnología", "tecnologia", "software", "internet"]
    }
    
    for perfil, keywords in perfiles.items():
        if any(keyword in mensaje_lower for keyword in keywords):
            intencion["perfil_sugerido"] = perfil
            break
    
    # Detectar búsqueda sin experiencia
    sin_exp = ["sin experiencia", "no experiencia", "primer empleo", "recién egresado", "practicante", "practicas"]
    if any(term in mensaje_lower for term in sin_exp):
        intencion["busca_sin_experiencia"] = True
    
    # Detectar búsqueda para discapacidad
    discapacidad = ["discapacidad", "discapacitado", "pcd", "inclusivo", "inclusión"]
    if any(term in mensaje_lower for term in discapacidad):
        intencion["busca_discapacidad"] = True
    
    # Detectar departamentos
    departamentos = {
        "lima": "LIMA",
        "arequipa": "AREQUIPA",
        "cusco": "CUSCO",
        "piura": "PIURA",
        "la libertad": "LA LIBERTAD",
        "trujillo": "LA LIBERTAD",
        "lambayeque": "LAMBAYEQUE",
        "chiclayo": "LAMBAYEQUE",
        "junín": "JUNIN",
        "huancayo": "JUNIN",
        "callao": "CALLAO",
        "ica": "ICA",
        "ancash": "ANCASH",
        "loreto": "LORETO",
        "iquitos": "LORETO",
        "cajamarca": "CAJAMARCA",
        "puno": "PUNO",
        "tacna": "TACNA",
        "ayacucho": "AYACUCHO",
        "huánuco": "HUANUCO",
        "san martín": "SAN MARTIN",
        "ucayali": "UCAYALI",
        "apurímac": "APURIMAC",
        "amazonas": "AMAZONAS",
        "madre de dios": "MADRE DE DIOS",
        "moquegua": "MOQUEGUA",
        "tumbes": "TUMBES",
        "pasco": "PASCO",
        "huancavelica": "HUANCAVELICA",
        "sullana": "PIURA"
    }
    
    for ciudad, depto in departamentos.items():
        if ciudad in mensaje_lower:
            intencion["departamento"] = depto
            break
    
    return intencion


async def procesar_mensaje(numero_telefono: str, mensaje: str) -> str:
    """Procesa un mensaje del usuario y devuelve la respuesta"""
    
    try:
        # Agrega mensaje del usuario al historial
        agregar_al_historial(numero_telefono, "humano", mensaje)
        
        # Detecta intención para mejorar búsqueda
        intencion = detectar_intencion(mensaje)
        
        # Construye la consulta de búsqueda según la intención
        consulta_busqueda = mensaje
        
        # Si detectamos un perfil, enriquecer la búsqueda
        if intencion["perfil_sugerido"]:
            perfiles_a_sectores = {
                "comunicativo": "ventas atención cliente marketing recursos humanos",
                "analitico": "contabilidad finanzas administración análisis",
                "creativo": "diseño marketing publicidad community manager",
                "tecnico": "producción mantenimiento operaciones técnico",
                "servicio": "enfermería asistente limpieza seguridad atención",
                "tecnologico": "sistemas soporte técnico programación tecnología"
            }
            consulta_busqueda = perfiles_a_sectores.get(intencion["perfil_sugerido"], mensaje)
        
        # Construye filtros basados en la intención
        filtros = None
        if intencion["busca_sin_experiencia"] or intencion["busca_discapacidad"] or intencion["departamento"]:
            condiciones = []
            
            if intencion["busca_sin_experiencia"]:
                condiciones.append({"sin_experiencia": {"$eq": True}})
            
            if intencion["busca_discapacidad"]:
                condiciones.append({"espcd": {"$eq": True}})
            
            if intencion["departamento"]:
                condiciones.append({"departamento": {"$eq": intencion["departamento"]}})
            
            # Solo agregar filtro de activo
            condiciones.append({"activo": {"$eq": True}})
            
            if len(condiciones) > 1:
                filtros = {"$and": condiciones}
            elif len(condiciones) == 1:
                filtros = condiciones[0]
        
        # Busca empleos relevantes (incluso para orientación, para dar ejemplos)
        contexto = buscar_empleos(consulta_busqueda, filtros=filtros)
        
        # Si no hay resultados con filtros, busca sin filtros
        if "No se encontraron" in contexto and filtros:
            logger.info("🔄 Reintentando búsqueda sin filtros estrictos...")
            contexto = buscar_empleos(consulta_busqueda, filtros=None)
        
        # Si es orientación y no encontró nada, buscar empleos generales
        if intencion["busca_orientacion"] and "No se encontraron" in contexto:
            contexto = buscar_empleos("empleos disponibles trabajo", filtros=None)
        
        # Obtiene historial de chat
        historial_chat = formatear_historial_chat(numero_telefono)
        
        # Genera respuesta con el LLM
        respuesta = rag_chain.invoke({
            "context": contexto,
            "chat_history": historial_chat,
            "question": mensaje
        })
        
        # Agrega respuesta del asistente al historial
        agregar_al_historial(numero_telefono, "asistente", respuesta)
        
        return respuesta
    
    except Exception as e:
        logger.error(f"Error al procesar mensaje: {e}")
        return "¡Ups! 😅 Ocurrió un error al procesar tu mensaje. Por favor intenta de nuevo en unos segundos. 🙏"


# ============================================
# FUNCIONES DE EVOLUTION API
# ============================================

async def enviar_mensaje_whatsapp(numero_telefono: str, mensaje: str) -> bool:
    """Envía un mensaje a través de Evolution API"""
    
    try:
        url = f"{EVOLUTION_API_URL}/message/sendText/{EVOLUTION_INSTANCE}"
        
        headers = {
            "Content-Type": "application/json",
            "apikey": EVOLUTION_API_KEY
        }
        
        payload = {
            "number": numero_telefono,
            "text": mensaje
        }
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(url, json=payload, headers=headers)
            
            if response.status_code == 200 or response.status_code == 201:
                logger.info(f"✅ Mensaje enviado a {numero_telefono[:8]}...")
                return True
            else:
                logger.error(f"❌ Error al enviar mensaje: {response.status_code} - {response.text}")
                return False
    
    except Exception as e:
        logger.error(f"❌ Error de conexión al enviar mensaje: {e}")
        return False


def extraer_datos_mensaje(payload: dict) -> tuple[Optional[str], Optional[str]]:
    """Extrae el número de teléfono y texto del mensaje del webhook de Evolution API"""
    
    try:
        # Estructura del webhook de Evolution API
        data = payload.get("data", {})
        
        # Obtiene número de teléfono
        key = data.get("key", {})
        remote_jid = key.get("remoteJid", "")
        
        # Extrae número de teléfono (quita @s.whatsapp.net)
        numero_telefono = remote_jid.replace("@s.whatsapp.net", "")
        
        # Verifica si es mensaje propio (ignorar mensajes propios)
        from_me = key.get("fromMe", False)
        if from_me:
            return None, None
        
        # Ignora mensajes de grupos
        if "@g.us" in remote_jid:
            return None, None
        
        # Obtiene contenido del mensaje
        message = data.get("message", {})
        
        # Maneja diferentes tipos de mensaje
        texto_mensaje = None
        
        # Mensaje de texto regular
        if "conversation" in message:
            texto_mensaje = message["conversation"]
        
        # Mensaje de texto extendido (con vista previa de enlace, etc.)
        elif "extendedTextMessage" in message:
            texto_mensaje = message["extendedTextMessage"].get("text", "")
        
        # Respuesta de botón
        elif "buttonsResponseMessage" in message:
            texto_mensaje = message["buttonsResponseMessage"].get("selectedButtonId", "")
        
        # Respuesta de lista
        elif "listResponseMessage" in message:
            texto_mensaje = message["listResponseMessage"].get("title", "")
        
        return numero_telefono, texto_mensaje
    
    except Exception as e:
        logger.error(f"Error al extraer datos del mensaje: {e}")
        return None, None


# ============================================
# APLICACIÓN FASTAPI
# ============================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manejador del ciclo de vida de la aplicación - inicializa al arrancar"""
    
    logger.info("🚀 Iniciando Servidor de Chatbot de Empleos...")
    
    try:
        # Valida configuración
        validar_configuracion()
        
        # Inicializa componentes
        inicializar_vertex_ai()
        inicializar_pinecone()
        inicializar_llm()
        inicializar_cadena_rag()
        
        logger.info("="*60)
        logger.info("✅ ¡SERVIDOR DE CHATBOT DE EMPLEOS LISTO!")
        logger.info(f"📍 Índice Pinecone: {PINECONE_INDEX_NAME}")
        logger.info(f"🧠 Modelo Embeddings: {VERTEX_EMBEDDING_MODEL}")
        logger.info(f"🤖 Modelo LLM: {GEMINI_MODEL}")
        logger.info(f"📱 Instancia Evolution: {EVOLUTION_INSTANCE}")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"❌ Error al inicializar: {e}")
        raise
    
    yield
    
    # Limpieza al cerrar
    logger.info("👋 Cerrando Servidor de Chatbot de Empleos...")


# Crea aplicación FastAPI
app = FastAPI(
    title="EmpleoBot - Chatbot RAG de Empleos",
    description="Chatbot de WhatsApp para búsqueda de empleos usando RAG",
    version="1.0.0",
    lifespan=lifespan
)


# ============================================
# ENDPOINTS DE LA API
# ============================================

@app.get("/")
async def raiz():
    """Endpoint raíz"""
    return {
        "estado": "en línea",
        "servicio": "EmpleoBot - Chatbot RAG de Empleos",
        "version": "1.0.0",
        "descripcion": "Chatbot de WhatsApp para ayudar a encontrar empleo en Perú"
    }


@app.get("/salud")
async def verificar_salud():
    """Endpoint de verificación de salud del servicio"""
    
    estado_salud = {
        "estado": "saludable",
        "timestamp": datetime.now().isoformat(),
        "componentes": {
            "embeddings": embedding_model is not None,
            "pinecone": pinecone_index is not None,
            "llm": llm is not None,
            "cadena_rag": rag_chain is not None
        }
    }
    
    # Verifica conexión con Pinecone
    if pinecone_index:
        try:
            stats = pinecone_index.describe_index_stats()
            estado_salud["pinecone_vectores"] = stats.total_vector_count
        except Exception as e:
            estado_salud["componentes"]["pinecone"] = False
            estado_salud["estado"] = "degradado"
    
    return estado_salud


@app.get("/health")
async def health_check():
    """Health check endpoint (alias en inglés para compatibilidad)"""
    return await verificar_salud()


@app.post("/webhook")
async def manejador_webhook(request: Request):
    """
    Endpoint webhook para Evolution API
    Recibe mensajes de WhatsApp y responde usando RAG
    """
    
    try:
        # Parsea el payload entrante
        payload = await request.json()
        
        # Registra el tipo de evento del webhook
        evento = payload.get("event", "desconocido")
        logger.info(f"📥 Webhook recibido: {evento}")
        
        # Solo procesa eventos de mensajes
        if evento != "messages.upsert":
            return JSONResponse(
                content={"exito": True, "mensaje": "Evento ignorado"},
                status_code=200
            )
        
        # Extrae datos del mensaje
        numero_telefono, texto_mensaje = extraer_datos_mensaje(payload)
        
        # Valida datos extraídos
        if not numero_telefono or not texto_mensaje:
            logger.info("⏭️ Omitiendo: Sin datos de mensaje válidos")
            return JSONResponse(
                content={"exito": True, "mensaje": "Sin mensaje para procesar"},
                status_code=200
            )
        
        # Omite si el mensaje es muy corto
        if len(texto_mensaje.strip()) < 2:
            return JSONResponse(
                content={"exito": True, "mensaje": "Mensaje muy corto"},
                status_code=200
            )
        
        logger.info(f"💬 Mensaje de {numero_telefono[:8]}...: {texto_mensaje[:50]}...")
        
        # Procesa mensaje con RAG
        respuesta = await procesar_mensaje(numero_telefono, texto_mensaje)
        
        # Envía respuesta vía Evolution API
        await enviar_mensaje_whatsapp(numero_telefono, respuesta)
        
        return JSONResponse(
            content={"exito": True, "mensaje": "Respuesta enviada"},
            status_code=200
        )
    
    except Exception as e:
        logger.error(f"❌ Error en webhook: {e}")
        # Siempre devuelve 200 para evitar reintentos
        return JSONResponse(
            content={"exito": False, "mensaje": str(e)},
            status_code=200
        )


@app.post("/prueba/buscar")
async def prueba_buscar(consulta: str):
    """Endpoint de prueba para buscar empleos directamente"""
    
    contexto = buscar_empleos(consulta)
    return {
        "consulta": consulta,
        "resultados": contexto
    }


@app.post("/prueba/chat")
async def prueba_chat(telefono: str, mensaje: str):
    """Endpoint de prueba para simular un chat sin WhatsApp"""
    
    respuesta = await procesar_mensaje(telefono, mensaje)
    return {
        "telefono": telefono,
        "mensaje": mensaje,
        "respuesta": respuesta
    }


@app.get("/conversaciones")
async def obtener_conversaciones():
    """Obtiene todas las conversaciones activas (para depuración)"""
    
    resumen = {}
    for telefono, historial in historial_conversaciones.items():
        resumen[telefono] = {
            "total_mensajes": len(historial),
            "ultimo_mensaje": historial[-1]["timestamp"] if historial else None
        }
    
    return {
        "total_conversaciones": len(historial_conversaciones),
        "conversaciones": resumen
    }


@app.delete("/conversaciones/{numero_telefono}")
async def limpiar_conversacion(numero_telefono: str):
    """Limpia el historial de conversación de un número específico"""
    
    if numero_telefono in historial_conversaciones:
        del historial_conversaciones[numero_telefono]
        return {"exito": True, "mensaje": f"Conversación eliminada para {numero_telefono}"}
    
    return {"exito": False, "mensaje": "Conversación no encontrada"}


@app.delete("/conversaciones")
async def limpiar_todas_conversaciones():
    """Limpia todos los historiales de conversación"""
    
    global historial_conversaciones
    cantidad = len(historial_conversaciones)
    historial_conversaciones = {}
    return {"exito": True, "mensaje": f"Se eliminaron {cantidad} conversaciones"}


@app.get("/estadisticas")
async def obtener_estadisticas():
    """Obtiene estadísticas del servicio"""
    
    stats_pinecone = None
    if pinecone_index:
        try:
            stats = pinecone_index.describe_index_stats()
            stats_pinecone = {
                "total_vectores": stats.total_vector_count,
                "dimension": stats.dimension
            }
        except:
            pass
    
    total_mensajes = sum(len(h) for h in historial_conversaciones.values())
    
    return {
        "servicio": "EmpleoBot",
        "estado": "activo",
        "pinecone": stats_pinecone,
        "conversaciones": {
            "activas": len(historial_conversaciones),
            "total_mensajes": total_mensajes
        },
        "configuracion": {
            "modelo_llm": GEMINI_MODEL,
            "modelo_embeddings": VERTEX_EMBEDDING_MODEL,
            "top_k_resultados": TOP_K_RESULTS
        }
    }


# ============================================
# PUNTO DE ENTRADA PRINCIPAL
# ============================================

def modo_chat_consola():
    """Modo interactivo de chat por consola (sin WhatsApp)"""
    import asyncio
    
    print("""
    ╔════════════════════════════════════════════════════════════╗
    ║                                                            ║
    ║   🤖 EmpleoBot - Modo Chat Consola                        ║
    ║                                                            ║
    ║   Escribe tu mensaje y presiona Enter                     ║
    ║   Escribe 'salir' para terminar                           ║
    ║                                                            ║
    ╚════════════════════════════════════════════════════════════╝
    """)
    
    # Inicializar componentes
    print("⏳ Inicializando componentes...")
    
    try:
        validar_configuracion()
        inicializar_vertex_ai()
        inicializar_pinecone()
        inicializar_llm()
        inicializar_cadena_rag()
        print("✅ ¡Listo para chatear!\n")
    except Exception as e:
        print(f"❌ Error al inicializar: {e}")
        return
    
    # ID de usuario simulado para el historial
    usuario_consola = "consola_test"
    
    while True:
        try:
            mensaje = input("\n👤 Tú: ").strip()
            
            if not mensaje:
                continue
            
            if mensaje.lower() in ['salir', 'exit', 'quit', 'q']:
                print("\n👋 ¡Hasta luego! Buena suerte en tu búsqueda de empleo.")
                break
            
            print("\n⏳ Pensando...")
            respuesta = asyncio.run(procesar_mensaje(usuario_consola, mensaje))
            print(f"\n🤖 EmpleoBot: {respuesta}")
            
        except KeyboardInterrupt:
            print("\n\n👋 ¡Hasta luego!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    import sys
    import uvicorn
    
    # Verificar argumentos de línea de comandos
    if len(sys.argv) > 1 and sys.argv[1] == "chat":
        # Modo chat por consola
        modo_chat_consola()
    else:
        # Modo servidor FastAPI
        print("""
    ╔════════════════════════════════════════════════════════════╗
    ║                                                            ║
    ║   🤖 EmpleoBot - Chatbot RAG de Empleos                   ║
    ║                                                            ║
    ║   Servidor de búsqueda de empleos para WhatsApp           ║
    ║   Usando: LangChain + Pinecone + Gemini                   ║
    ║                                                            ║
    ║   Tip: Usa 'python main.py chat' para modo consola        ║
    ║                                                            ║
    ╚════════════════════════════════════════════════════════════╝
        """)
        
        uvicorn.run(
            "main:app",
            host="0.0.0.0",
            port=8000,
            reload=True,
            log_level="info"
        )
