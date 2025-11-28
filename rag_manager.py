"""
RAG Manager - Gestión de la cadena RAG y procesamiento de mensajes
Coordina el LLM, la búsqueda vectorial y el análisis de intención
"""

import os
import logging
from typing import Optional

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from vector_client import vector_client
from prompt_engineer import prompt_engineer
from analizador_intencion import analizador_intencion

# ============================================
# CONFIGURACIÓN
# ============================================

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

logger = logging.getLogger(__name__)


class RAGManager:
    """Gestiona la cadena RAG y el procesamiento de mensajes"""
    
    def __init__(self):
        self.llm: Optional[ChatGoogleGenerativeAI] = None
        self.rag_chain = None
        self._initialized = False
    
    def inicializar_llm(self):
        """Inicializa el LLM de Google Gemini"""
        logger.info(f"⏳ Inicializando LLM: {GEMINI_MODEL}")
        
        self.llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=0.4,
            max_output_tokens=1024,
        )
        
        logger.info(f"✅ LLM inicializado: {GEMINI_MODEL}")
    
    def inicializar_cadena_rag(self):
        """Inicializa la cadena RAG"""
        logger.info("⏳ Construyendo cadena RAG...")
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", prompt_engineer.get_system_prompt()),
            ("human", "{question}")
        ])
        
        self.rag_chain = prompt | self.llm | StrOutputParser()
        
        logger.info("✅ Cadena RAG inicializada")
    
    def inicializar(self):
        """Inicializa todos los componentes del RAG Manager"""
        if self._initialized:
            return
        
        self.inicializar_llm()
        self.inicializar_cadena_rag()
        self._initialized = True
    
    async def procesar_mensaje(self, numero_telefono: str, mensaje: str) -> str:
        """
        Procesa un mensaje del usuario y devuelve la respuesta
        
        Args:
            numero_telefono: Número de teléfono del usuario
            mensaje: Texto del mensaje
            
        Returns:
            Respuesta generada por el LLM
        """
        try:
            # Agrega mensaje del usuario al historial
            prompt_engineer.agregar_al_historial(numero_telefono, "humano", mensaje)
            
            # Detecta intención para mejorar búsqueda
            intencion = analizador_intencion.detectar_intencion(mensaje)
            
            # Construye la consulta de búsqueda según la intención
            consulta_busqueda = analizador_intencion.obtener_consulta_busqueda(mensaje, intencion)
            
            # Construye filtros basados en la intención
            filtros = analizador_intencion.construir_filtros(intencion)
            
            # Busca empleos relevantes (incluso para orientación, para dar ejemplos)
            contexto = vector_client.buscar_empleos(consulta_busqueda, filtros=filtros)
            
            # Si no hay resultados con filtros, busca sin filtros
            if "No se encontraron" in contexto and filtros:
                logger.info("🔄 Reintentando búsqueda sin filtros estrictos...")
                contexto = vector_client.buscar_empleos(consulta_busqueda, filtros=None)
            
            # Si es orientación y no encontró nada, buscar empleos generales
            if intencion.get("busca_orientacion") and "No se encontraron" in contexto:
                contexto = vector_client.buscar_empleos("empleos disponibles trabajo", filtros=None)
            
            # Obtiene historial de chat
            historial_chat = prompt_engineer.formatear_historial_chat(numero_telefono)
            
            # Genera respuesta con el LLM
            respuesta = self.rag_chain.invoke({
                "context": contexto,
                "chat_history": historial_chat,
                "question": mensaje
            })
            
            # Agrega respuesta del asistente al historial
            prompt_engineer.agregar_al_historial(numero_telefono, "asistente", respuesta)
            
            return respuesta
        
        except Exception as e:
            logger.error(f"Error al procesar mensaje: {e}")
            return "¡Ups! 😅 Ocurrió un error al procesar tu mensaje. Por favor intenta de nuevo en unos segundos. 🙏"
    
    def buscar_empleos(self, consulta: str) -> str:
        """
        Busca empleos directamente sin procesar con LLM
        
        Args:
            consulta: Texto de búsqueda
            
        Returns:
            Contexto de empleos encontrados
        """
        return vector_client.buscar_empleos(consulta)
    
    @property
    def esta_listo(self) -> bool:
        """Verifica si el RAG Manager está inicializado y listo"""
        return self.llm is not None and self.rag_chain is not None


# Instancia singleton del RAG Manager
rag_manager = RAGManager()
