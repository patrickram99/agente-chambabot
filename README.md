# 🤖 EmpleoBot - RAG Chatbot de Empleos

Chatbot de WhatsApp para búsqueda de empleos usando RAG con Pinecone, Gemini y Google Vertex AI Embeddings.

## 📋 Requisitos Previos

### 1. Google Cloud Authentication

El sistema usa **Google Vertex AI** para generar embeddings (modelo `text-embedding-004`). Debes autenticarte con Google Cloud.

#### Opción A: Autenticación con gcloud CLI (Desarrollo local)

```bash
# Instalar gcloud CLI si no lo tienes
# https://cloud.google.com/sdk/docs/install

# Autenticarte con tu cuenta de Google
gcloud auth application-default login

# Seleccionar el proyecto
gcloud config set project TU_PROJECT_ID
```

#### Opción B: Service Account (Producción/Servidor)

1. Ve a [Google Cloud Console](https://console.cloud.google.com/)
2. Ve a **IAM & Admin > Service Accounts**
3. Crea una nueva Service Account con el rol **Vertex AI User**
4. Descarga la clave JSON
5. Configura la variable de entorno:

```bash
export GOOGLE_APPLICATION_CREDENTIALS="/ruta/a/tu-service-account-key.json"
```

### 2. Habilitar APIs en Google Cloud

Asegúrate de habilitar estas APIs en tu proyecto:

```bash
gcloud services enable aiplatform.googleapis.com
gcloud services enable texttospeech.googleapis.com
```

O hazlo desde la consola:
- [Vertex AI API](https://console.cloud.google.com/apis/library/aiplatform.googleapis.com)

## ⚙️ Variables de Entorno

Crea un archivo `.env` con las siguientes variables:

```env
# Google Cloud / Vertex AI
GOOGLE_CLOUD_PROJECT=tu-project-id-de-gcp
GOOGLE_CLOUD_LOCATION=us-central1

# Gemini LLM
GOOGLE_API_KEY=tu-api-key-de-gemini

# Pinecone
PINECONE_API_KEY=tu-api-key-de-pinecone
PINECONE_INDEX_NAME=jobs-rag
PINECONE_HOST=https://jobs-rag-os9dyn5.svc.aped-4627-b74a.pinecone.io

# Evolution API (WhatsApp)
EVOLUTION_API_URL=http://tu-servidor:8080
EVOLUTION_API_KEY=tu-api-key
EVOLUTION_INSTANCE=tu-instancia

# Configuración opcional
VERTEX_EMBEDDING_MODEL=text-embedding-004
GEMINI_MODEL=gemini-2.5-flash
TOP_K_RESULTS=5
```

## 🚀 Instalación

```bash
# Crear entorno virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# o
venv\Scripts\activate  # Windows

# Instalar dependencias
pip install -r requirements.txt

# Cargar variables de entorno
source .env  # o usa python-dotenv
```

## ▶️ Ejecución

```bash
python main.py
```

El servidor se iniciará en `http://localhost:8000`

## 📡 Endpoints

| Endpoint | Método | Descripción |
|----------|--------|-------------|
| `/` | GET | Estado del servicio |
| `/salud` | GET | Health check detallado |
| `/webhook` | POST | Webhook para Evolution API |
| `/prueba/buscar?consulta=...` | POST | Probar búsqueda de empleos |
| `/prueba/chat?telefono=...&mensaje=...` | POST | Probar chat sin WhatsApp |
| `/estadisticas` | GET | Estadísticas del servicio |

## 📝 Notas sobre Embeddings

- **Modelo**: `text-embedding-004` de Google Vertex AI
- **Dimensiones**: 768
- **Ventajas**: No requiere GPU, procesamiento en la nube, alto rendimiento

El modelo de embeddings debe coincidir con el usado para indexar los datos en Pinecone. Si tu índice fue creado con otro modelo, deberás re-indexar los datos.

## 🔧 Troubleshooting

### Error: "Could not automatically determine credentials"
- Asegúrate de haber ejecutado `gcloud auth application-default login`
- O configura `GOOGLE_APPLICATION_CREDENTIALS` con la ruta a tu service account key

### Error: "Vertex AI API has not been enabled"
```bash
gcloud services enable aiplatform.googleapis.com
```

### Error: "Permission denied"
- Verifica que tu service account tenga el rol **Vertex AI User**
- O que tu cuenta de usuario tenga permisos en el proyecto
