"""
Script para indexar datos de empleos en Pinecone usando Vertex AI Embeddings
Genera embeddings con text-embedding-004 y los sube al índice jobs-rag
"""

import os
import csv
import time
from typing import List, Dict, Any
from dotenv import load_dotenv

import vertexai
from vertexai.language_models import TextEmbeddingModel
from pinecone import Pinecone

# Carga variables de entorno
load_dotenv()

# ============================================
# CONFIGURACIÓN
# ============================================

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "jobs-rag")
PINECONE_HOST = os.getenv("PINECONE_HOST", "https://jobs-rag-os9dyn5.svc.aped-4627-b74a.pinecone.io")

GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT")
GOOGLE_CLOUD_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
VERTEX_EMBEDDING_MODEL = os.getenv("VERTEX_EMBEDDING_MODEL", "text-embedding-004")

CSV_FILE = "data.csv"
BATCH_SIZE = 100  # Tamaño del lote para upsert en Pinecone
EMBEDDING_BATCH_SIZE = 5  # Textos por llamada a Vertex AI (límite de API)

# ============================================
# FUNCIONES
# ============================================

def validar_configuracion():
    """Valida que las variables de entorno estén configuradas"""
    requeridas = {
        "PINECONE_API_KEY": PINECONE_API_KEY,
        "GOOGLE_CLOUD_PROJECT": GOOGLE_CLOUD_PROJECT,
    }
    faltantes = [k for k, v in requeridas.items() if not v]
    if faltantes:
        raise ValueError(f"❌ Faltan variables de entorno: {', '.join(faltantes)}")
    print("✅ Configuración validada")


def inicializar_vertex_ai() -> TextEmbeddingModel:
    """Inicializa Vertex AI y devuelve el modelo de embeddings"""
    print(f"⏳ Inicializando Vertex AI...")
    print(f"   Proyecto: {GOOGLE_CLOUD_PROJECT}")
    print(f"   Ubicación: {GOOGLE_CLOUD_LOCATION}")
    print(f"   Modelo: {VERTEX_EMBEDDING_MODEL}")
    
    vertexai.init(project=GOOGLE_CLOUD_PROJECT, location=GOOGLE_CLOUD_LOCATION)
    model = TextEmbeddingModel.from_pretrained(VERTEX_EMBEDDING_MODEL)
    
    # Prueba
    test = model.get_embeddings(["prueba"])[0].values
    print(f"✅ Vertex AI inicializado (dimensiones: {len(test)})")
    return model


def inicializar_pinecone() -> Any:
    """Inicializa conexión con Pinecone"""
    print(f"⏳ Conectando a Pinecone...")
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(PINECONE_INDEX_NAME, host=PINECONE_HOST)
    
    stats = index.describe_index_stats()
    print(f"✅ Conectado a Pinecone")
    print(f"   Índice: {PINECONE_INDEX_NAME}")
    print(f"   Vectores actuales: {stats.total_vector_count:,}")
    print(f"   Dimensiones: {stats.dimension}")
    return index


def leer_csv(filepath: str) -> List[Dict[str, Any]]:
    """Lee el CSV y devuelve lista de diccionarios"""
    print(f"⏳ Leyendo archivo: {filepath}")
    registros = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            registros.append(row)
    
    print(f"✅ Leídos {len(registros):,} registros")
    return registros


def crear_texto_embedding(registro: Dict[str, Any]) -> str:
    """Crea el texto que se convertirá en embedding"""
    partes = [
        f"Puesto: {registro.get('NOMBREAVISO', '')}",
        f"Ubicación: {registro.get('DISTRITO', '')}, {registro.get('PROVINCIA', '')}, {registro.get('DEPARTAMENTO', '')}",
        f"Sector: {registro.get('SECTOR', '')}",
        f"Categoría: {registro.get('ESCO', '')}",
    ]
    
    # Añadir info de experiencia
    sin_exp = registro.get('SINEXPERIENCIA', '').upper()
    if sin_exp == 'SI':
        partes.append("Sin experiencia requerida")
    else:
        tiempo = registro.get('TIEMPOEXPERIENCIA', '0')
        tipo = registro.get('TIPOTIEMPOEXPERIENCIA', 'AÑO(S)')
        partes.append(f"Experiencia: {tiempo} {tipo}")
    
    # Añadir info de discapacidad
    if registro.get('ESPCD', '').upper() == 'SI':
        partes.append("Apto para personas con discapacidad")
    
    return ". ".join(partes)


def crear_metadata(registro: Dict[str, Any]) -> Dict[str, Any]:
    """Crea los metadatos para Pinecone"""
    sin_exp = registro.get('SINEXPERIENCIA', '').upper() == 'SI'
    espcd = registro.get('ESPCD', '').upper() == 'SI'
    activo = registro.get('ACTIVO', '').upper() == 'ACTIVO'
    
    return {
        "titulo": registro.get('NOMBREAVISO', ''),
        "departamento": registro.get('DEPARTAMENTO', ''),
        "provincia": registro.get('PROVINCIA', ''),
        "distrito": registro.get('DISTRITO', ''),
        "sector": registro.get('SECTOR', ''),
        "esco": registro.get('ESCO', ''),
        "vacantes": int(registro.get('VACANTES', 1) or 1),
        "sin_experiencia": sin_exp,
        "espcd": espcd,
        "activo": activo,
    }


def obtener_embeddings_batch(model: TextEmbeddingModel, textos: List[str]) -> List[List[float]]:
    """Obtiene embeddings para un lote de textos"""
    embeddings_result = model.get_embeddings(textos)
    return [e.values for e in embeddings_result]


def indexar_datos(
    registros: List[Dict[str, Any]],
    model: TextEmbeddingModel,
    index: Any,
    limpiar_indice: bool = True
):
    """Indexa todos los registros en Pinecone"""
    
    if limpiar_indice:
        stats = index.describe_index_stats()
        if stats.total_vector_count > 0:
            print("⏳ Limpiando índice existente...")
            index.delete(delete_all=True)
            time.sleep(2)  # Esperar a que se complete
            print("✅ Índice limpiado")
        else:
            print("ℹ️  Índice ya está vacío, saltando limpieza")
    
    total = len(registros)
    print(f"\n🚀 Iniciando indexación de {total:,} registros...")
    print(f"   Batch de embeddings: {EMBEDDING_BATCH_SIZE}")
    print(f"   Batch de upsert: {BATCH_SIZE}")
    
    vectores_batch = []
    procesados = 0
    errores = 0
    
    # Procesar en lotes para embeddings
    for i in range(0, total, EMBEDDING_BATCH_SIZE):
        batch_registros = registros[i:i + EMBEDDING_BATCH_SIZE]
        
        try:
            # Crear textos para embedding
            textos = [crear_texto_embedding(r) for r in batch_registros]
            
            # Obtener embeddings
            embeddings = obtener_embeddings_batch(model, textos)
            
            # Crear vectores para Pinecone
            for j, registro in enumerate(batch_registros):
                vector_id = registro.get('AVISOID', str(i + j))
                metadata = crear_metadata(registro)
                
                vectores_batch.append({
                    "id": str(vector_id),
                    "values": embeddings[j],
                    "metadata": metadata
                })
            
            procesados += len(batch_registros)
            
            # Upsert cuando el batch esté lleno
            if len(vectores_batch) >= BATCH_SIZE:
                index.upsert(vectors=vectores_batch)
                vectores_batch = []
                print(f"   📊 Progreso: {procesados:,}/{total:,} ({procesados*100//total}%)")
            
            # Pequeña pausa para no saturar la API
            time.sleep(0.1)
            
        except Exception as e:
            errores += len(batch_registros)
            print(f"   ❌ Error en batch {i}: {e}")
            continue
    
    # Upsert de los vectores restantes
    if vectores_batch:
        index.upsert(vectors=vectores_batch)
        print(f"   📊 Progreso: {procesados:,}/{total:,} (100%)")
    
    # Esperar a que Pinecone actualice las estadísticas
    time.sleep(3)
    
    # Verificar resultado
    stats = index.describe_index_stats()
    
    print(f"\n{'='*50}")
    print(f"✅ INDEXACIÓN COMPLETADA")
    print(f"{'='*50}")
    print(f"   Registros procesados: {procesados:,}")
    print(f"   Errores: {errores:,}")
    print(f"   Vectores en Pinecone: {stats.total_vector_count:,}")
    print(f"{'='*50}")


def main():
    """Función principal"""
    print("\n" + "="*60)
    print("🔄 INDEXADOR DE EMPLEOS - Vertex AI + Pinecone")
    print("="*60 + "\n")
    
    # Validar configuración
    validar_configuracion()
    
    # Inicializar servicios
    model = inicializar_vertex_ai()
    index = inicializar_pinecone()
    
    # Leer datos
    registros = leer_csv(CSV_FILE)
    
    # Confirmar antes de proceder
    print(f"\n⚠️  Se van a indexar {len(registros):,} registros")
    print("   Esto BORRARÁ los datos existentes en el índice")
    respuesta = input("\n¿Continuar? (s/n): ").strip().lower()
    
    if respuesta != 's':
        print("❌ Operación cancelada")
        return
    
    # Indexar datos
    indexar_datos(registros, model, index, limpiar_indice=True)
    
    print("\n✅ ¡Proceso completado!")


if __name__ == "__main__":
    main()
