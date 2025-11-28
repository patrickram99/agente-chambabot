"""
Vector Client - Cliente para búsqueda vectorial
Maneja la conexión con Pinecone y generación de embeddings con Vertex AI
"""

import os
import logging
from typing import List, Optional

from pinecone import Pinecone
import vertexai
from vertexai.language_models import TextEmbeddingModel

# ============================================
# CONFIGURACIÓN
# ============================================

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
PINECONE_HOST = os.getenv("PINECONE_HOST")

GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT")
GOOGLE_CLOUD_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
VERTEX_EMBEDDING_MODEL = os.getenv("VERTEX_EMBEDDING_MODEL", "text-embedding-004")

TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))

logger = logging.getLogger(__name__)


class VectorClient:
    """Cliente para operaciones de búsqueda vectorial"""
    
    def __init__(self):
        self.embedding_model: Optional[TextEmbeddingModel] = None
        self.pinecone_index = None
        self._initialized = False
    
    def inicializar_vertex_ai(self):
        """Inicializa Vertex AI y el modelo de embeddings"""
        logger.info(f"⏳ Inicializando Vertex AI en proyecto: {GOOGLE_CLOUD_PROJECT}")
        logger.info(f"📍 Ubicación: {GOOGLE_CLOUD_LOCATION}")
        
        # Inicializa Vertex AI
        vertexai.init(project=GOOGLE_CLOUD_PROJECT, location=GOOGLE_CLOUD_LOCATION)
        
        # Carga el modelo de embeddings
        logger.info(f"⏳ Cargando modelo de embeddings: {VERTEX_EMBEDDING_MODEL}")
        self.embedding_model = TextEmbeddingModel.from_pretrained(VERTEX_EMBEDDING_MODEL)
        
        # Prueba del embedding
        prueba = self.embedding_model.get_embeddings(["prueba de conexión"])[0].values
        logger.info(f"✅ Modelo de embeddings cargado (dimensiones: {len(prueba)})")
    
    def inicializar_pinecone(self):
        """Inicializa la conexión con Pinecone"""
        logger.info(f"⏳ Conectando al índice de Pinecone: {PINECONE_INDEX_NAME}")
        
        pc = Pinecone(api_key=PINECONE_API_KEY)
        self.pinecone_index = pc.Index(PINECONE_INDEX_NAME, host=PINECONE_HOST)
        
        # Prueba de conexión
        stats = self.pinecone_index.describe_index_stats()
        logger.info(f"✅ Conectado a Pinecone (vectores: {stats.total_vector_count:,})")
    
    def inicializar(self):
        """Inicializa todos los componentes del Vector Client"""
        if self._initialized:
            return
        
        self.inicializar_vertex_ai()
        self.inicializar_pinecone()
        self._initialized = True
    
    def obtener_embedding(self, texto: str) -> List[float]:
        """Genera embedding de un texto usando Vertex AI"""
        embeddings_result = self.embedding_model.get_embeddings([texto])
        return embeddings_result[0].values
    
    def buscar_empleos(self, consulta: str, top_k: int = TOP_K_RESULTS, filtros: dict = None) -> str:
        """Busca empleos en Pinecone y devuelve el contexto formateado"""
        
        try:
            # Genera embedding de la consulta usando Vertex AI
            embedding_consulta = self.obtener_embedding(consulta)
            
            # Busca en Pinecone
            parametros_busqueda = {
                "vector": embedding_consulta,
                "top_k": top_k,
                "include_metadata": True
            }
            
            if filtros:
                parametros_busqueda["filter"] = filtros
            
            resultados = self.pinecone_index.query(**parametros_busqueda)
            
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
    
    def obtener_estadisticas(self) -> dict:
        """Obtiene estadísticas del índice de Pinecone"""
        if not self.pinecone_index:
            return None
        
        try:
            stats = self.pinecone_index.describe_index_stats()
            return {
                "total_vectores": stats.total_vector_count,
                "dimension": stats.dimension
            }
        except Exception as e:
            logger.error(f"Error al obtener estadísticas: {e}")
            return None
    
    @property
    def esta_listo(self) -> bool:
        """Verifica si el cliente está inicializado y listo"""
        return self.embedding_model is not None and self.pinecone_index is not None


# Instancia singleton del Vector Client
vector_client = VectorClient()
