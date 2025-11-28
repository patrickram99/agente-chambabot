"""
Orquestador Agente - Servidor FastAPI Principal
"""

import os
import logging
from datetime import datetime
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from vector_client import vector_client, PINECONE_INDEX_NAME, VERTEX_EMBEDDING_MODEL
from prompt_engineer import prompt_engineer
from rag_manager import rag_manager, GEMINI_MODEL
from request_handler import request_handler, EVOLUTION_INSTANCE

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT")
EVOLUTION_API_URL = os.getenv("EVOLUTION_API_URL")
EVOLUTION_API_KEY = os.getenv("EVOLUTION_API_KEY")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RespuestaWebhook(BaseModel):
    exito: bool
    mensaje: str


def validar_configuracion():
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
    
    logger.info("Configuracion validada correctamente")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Iniciando Servidor de Chatbot de Empleos...")
    
    try:
        validar_configuracion()
        
        logger.info("Inicializando Vector Client...")
        vector_client.inicializar()
        
        logger.info("Inicializando RAG Manager...")
        rag_manager.inicializar()
        
        logger.info("=" * 60)
        logger.info("SERVIDOR DE CHATBOT DE EMPLEOS LISTO!")
        logger.info(f"Indice Pinecone: {PINECONE_INDEX_NAME}")
        logger.info(f"Modelo Embeddings: {VERTEX_EMBEDDING_MODEL}")
        logger.info(f"Modelo LLM: {GEMINI_MODEL}")
        logger.info(f"Instancia Evolution: {EVOLUTION_INSTANCE}")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Error al inicializar: {e}")
        raise
    
    yield
    
    logger.info("Cerrando Servidor de Chatbot de Empleos...")


app = FastAPI(
    title="EmpleoBot - Chatbot RAG de Empleos",
    description="Chatbot de WhatsApp para busqueda de empleos usando RAG",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
async def raiz():
    return {
        "estado": "en linea",
        "servicio": "EmpleoBot - Chatbot RAG de Empleos",
        "version": "1.0.0",
        "descripcion": "Chatbot de WhatsApp para ayudar a encontrar empleo en Peru"
    }


@app.get("/salud")
async def verificar_salud():
    estado_salud = {
        "estado": "saludable",
        "timestamp": datetime.now().isoformat(),
        "componentes": {
            "vector_client": vector_client.esta_listo,
            "rag_manager": rag_manager.esta_listo
        }
    }
    
    if vector_client.esta_listo:
        stats = vector_client.obtener_estadisticas()
        if stats:
            estado_salud["pinecone_vectores"] = stats.get("total_vectores")
        else:
            estado_salud["componentes"]["vector_client"] = False
            estado_salud["estado"] = "degradado"
    
    return estado_salud


@app.get("/health")
async def health_check():
    return await verificar_salud()


@app.post("/webhook")
async def manejador_webhook(request: Request):
    try:
        payload = await request.json()
        
        evento = request_handler.obtener_tipo_evento(payload)
        logger.info(f"Webhook recibido: {evento}")
        
        if not request_handler.es_evento_mensaje(payload):
            return JSONResponse(
                content={"exito": True, "mensaje": "Evento ignorado"},
                status_code=200
            )
        
        numero_telefono, texto_mensaje = request_handler.extraer_datos_mensaje(payload)
        
        if not numero_telefono or not texto_mensaje:
            logger.info("Omitiendo: Sin datos de mensaje validos")
            return JSONResponse(
                content={"exito": True, "mensaje": "Sin mensaje para procesar"},
                status_code=200
            )
        
        if len(texto_mensaje.strip()) < 2:
            return JSONResponse(
                content={"exito": True, "mensaje": "Mensaje muy corto"},
                status_code=200
            )
        
        logger.info(f"Mensaje de {numero_telefono[:8]}...: {texto_mensaje[:50]}...")
        
        respuesta = await rag_manager.procesar_mensaje(numero_telefono, texto_mensaje)
        
        await request_handler.enviar_mensaje_whatsapp(numero_telefono, respuesta)
        
        return JSONResponse(
            content={"exito": True, "mensaje": "Respuesta enviada"},
            status_code=200
        )
    
    except Exception as e:
        logger.error(f"Error en webhook: {e}")
        return JSONResponse(
            content={"exito": False, "mensaje": str(e)},
            status_code=200
        )


@app.post("/prueba/buscar")
async def prueba_buscar(consulta: str):
    contexto = rag_manager.buscar_empleos(consulta)
    return {
        "consulta": consulta,
        "resultados": contexto
    }


@app.post("/prueba/chat")
async def prueba_chat(telefono: str, mensaje: str):
    respuesta = await rag_manager.procesar_mensaje(telefono, mensaje)
    return {
        "telefono": telefono,
        "mensaje": mensaje,
        "respuesta": respuesta
    }


@app.get("/conversaciones")
async def obtener_conversaciones():
    resumen = prompt_engineer.obtener_conversaciones()
    return {
        "total_conversaciones": prompt_engineer.total_conversaciones(),
        "conversaciones": resumen
    }


@app.delete("/conversaciones/{numero_telefono}")
async def limpiar_conversacion(numero_telefono: str):
    if prompt_engineer.limpiar_conversacion(numero_telefono):
        return {"exito": True, "mensaje": f"Conversacion eliminada para {numero_telefono}"}
    return {"exito": False, "mensaje": "Conversacion no encontrada"}


@app.delete("/conversaciones")
async def limpiar_todas_conversaciones():
    cantidad = prompt_engineer.limpiar_todas_conversaciones()
    return {"exito": True, "mensaje": f"Se eliminaron {cantidad} conversaciones"}


@app.get("/estadisticas")
async def obtener_estadisticas():
    stats_pinecone = vector_client.obtener_estadisticas()
    return {
        "servicio": "EmpleoBot",
        "estado": "activo",
        "pinecone": stats_pinecone,
        "conversaciones": {
            "activas": prompt_engineer.total_conversaciones(),
            "total_mensajes": prompt_engineer.total_mensajes()
        },
        "configuracion": {
            "modelo_llm": GEMINI_MODEL,
            "modelo_embeddings": VERTEX_EMBEDDING_MODEL
        }
    }


def modo_chat_consola():
    import asyncio
    
    print("EmpleoBot - Modo Chat Consola")
    print("Escribe tu mensaje y presiona Enter")
    print("Escribe 'salir' para terminar")
    print("-" * 40)
    
    print("Inicializando componentes...")
    
    try:
        validar_configuracion()
        vector_client.inicializar()
        rag_manager.inicializar()
        print("Listo para chatear!\n")
    except Exception as e:
        print(f"Error al inicializar: {e}")
        return
    
    usuario_consola = "consola_test"
    
    while True:
        try:
            mensaje = input("\nTu: ").strip()
            
            if not mensaje:
                continue
            
            if mensaje.lower() in ['salir', 'exit', 'quit', 'q']:
                print("\nHasta luego!")
                break
            
            print("\nPensando...")
            respuesta = asyncio.run(rag_manager.procesar_mensaje(usuario_consola, mensaje))
            print(f"\nEmpleoBot: {respuesta}")
            
        except KeyboardInterrupt:
            print("\n\nHasta luego!")
            break
        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    import sys
    import uvicorn
    
    if len(sys.argv) > 1 and sys.argv[1] == "chat":
        modo_chat_consola()
    else:
        print("EmpleoBot - Chatbot RAG de Empleos")
        print("Tip: Usa 'python main.py chat' para modo consola")
        print("-" * 40)
        
        uvicorn.run(
            "main:app",
            host="0.0.0.0",
            port=8000,
            reload=True,
            log_level="info"
        )
