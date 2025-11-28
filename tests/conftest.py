"""
Pytest Configuration and Fixtures
================================
Shared fixtures and configuration for EmpleoBot test suite.
Maps to ISO 25010 Quality Model characteristics.
"""

import os
import sys
import pytest
from unittest.mock import Mock, AsyncMock, patch, MagicMock
from typing import Generator, Dict, Any

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============================================
# ENVIRONMENT FIXTURES
# ============================================

@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """
    Set up test environment variables.
    ISO 25010: Portability - Installability
    """
    os.environ.setdefault("PINECONE_API_KEY", "test-pinecone-key")
    os.environ.setdefault("PINECONE_INDEX_NAME", "test-index")
    os.environ.setdefault("PINECONE_HOST", "https://test-host.pinecone.io")
    os.environ.setdefault("GOOGLE_API_KEY", "test-google-key")
    os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "test-project")
    os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "us-central1")
    os.environ.setdefault("EVOLUTION_API_URL", "http://test-evolution:8080")
    os.environ.setdefault("EVOLUTION_API_KEY", "test-evolution-key")
    os.environ.setdefault("EVOLUTION_INSTANCE", "test-instance")
    os.environ.setdefault("GEMINI_MODEL", "gemini-2.5-flash")
    os.environ.setdefault("VERTEX_EMBEDDING_MODEL", "text-embedding-004")
    os.environ.setdefault("TOP_K_RESULTS", "5")
    yield


# ============================================
# ANALIZADOR INTENCION FIXTURES
# ============================================

@pytest.fixture
def analizador_intencion_instance():
    """
    Fresh instance of AnalizadorIntencion for testing.
    ISO 25010: Functional Suitability - Functional Correctness
    """
    from analizador_intencion import AnalizadorIntencion
    return AnalizadorIntencion()


@pytest.fixture
def sample_messages() -> Dict[str, str]:
    """
    Sample messages for intent detection testing.
    ISO 25010: Functional Suitability - Functional Completeness
    """
    return {
        "saludo_simple": "Hola",
        "saludo_formal": "Buenos días, ¿cómo están?",
        "busqueda_trabajo": "Busco trabajo de contador en Lima",
        "sin_experiencia": "Busco empleo sin experiencia para recién egresados",
        "discapacidad": "Trabajos para personas con discapacidad en Arequipa",
        "orientacion": "No sé qué trabajo me conviene, ayúdame a elegir",
        "perfil_comunicativo": "Me gusta hablar con personas y atender clientes",
        "perfil_analitico": "Soy bueno con números y análisis de datos",
        "perfil_creativo": "Quiero diseñar y crear cosas nuevas",
        "perfil_tecnico": "Me gusta arreglar máquinas y trabajar con mis manos",
        "ubicacion_lima": "Trabajo en Lima Metropolitana",
        "ubicacion_arequipa": "Empleos en Arequipa",
        "ubicacion_trujillo": "Busco trabajo en Trujillo",
        "mensaje_mixto": "Hola, busco trabajo sin experiencia en Lima para personas con discapacidad",
    }


# ============================================
# PROMPT ENGINEER FIXTURES
# ============================================

@pytest.fixture
def prompt_engineer_instance():
    """
    Fresh instance of PromptEngineer for testing.
    ISO 25010: Functional Suitability
    """
    from prompt_engineer import PromptEngineer
    return PromptEngineer()


@pytest.fixture
def sample_conversation_history() -> list:
    """
    Sample conversation history for testing.
    ISO 25010: Functional Suitability - Functional Completeness
    """
    return [
        {"rol": "humano", "contenido": "Hola, busco trabajo", "timestamp": "2025-01-01T10:00:00"},
        {"rol": "asistente", "contenido": "¡Hola! ¿En qué puedo ayudarte?", "timestamp": "2025-01-01T10:00:05"},
        {"rol": "humano", "contenido": "Trabajo de contador en Lima", "timestamp": "2025-01-01T10:01:00"},
        {"rol": "asistente", "contenido": "Encontré estas opciones...", "timestamp": "2025-01-01T10:01:05"},
    ]


# ============================================
# REQUEST HANDLER FIXTURES
# ============================================

@pytest.fixture
def request_handler_instance():
    """
    Fresh instance of RequestHandler for testing.
    ISO 25010: Reliability - Fault Tolerance
    """
    from request_handler import RequestHandler
    return RequestHandler()


@pytest.fixture
def sample_webhook_payloads() -> Dict[str, dict]:
    """
    Sample Evolution API webhook payloads for testing.
    ISO 25010: Compatibility - Interoperability
    """
    return {
        "valid_message": {
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "51999888777@s.whatsapp.net",
                    "fromMe": False
                },
                "message": {
                    "conversation": "Hola, busco trabajo"
                }
            }
        },
        "extended_text_message": {
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "51999888777@s.whatsapp.net",
                    "fromMe": False
                },
                "message": {
                    "extendedTextMessage": {
                        "text": "Busco trabajo de contador"
                    }
                }
            }
        },
        "own_message": {
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "51999888777@s.whatsapp.net",
                    "fromMe": True
                },
                "message": {
                    "conversation": "Este es mi mensaje"
                }
            }
        },
        "group_message": {
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "123456789@g.us",
                    "fromMe": False
                },
                "message": {
                    "conversation": "Mensaje de grupo"
                }
            }
        },
        "button_response": {
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "51999888777@s.whatsapp.net",
                    "fromMe": False
                },
                "message": {
                    "buttonsResponseMessage": {
                        "selectedButtonId": "opcion_1"
                    }
                }
            }
        },
        "list_response": {
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "51999888777@s.whatsapp.net",
                    "fromMe": False
                },
                "message": {
                    "listResponseMessage": {
                        "title": "Opción seleccionada"
                    }
                }
            }
        },
        "connection_update": {
            "event": "connection.update",
            "data": {
                "state": "open"
            }
        },
        "invalid_payload": {
            "event": "messages.upsert",
            "data": {}
        }
    }


# ============================================
# VECTOR CLIENT FIXTURES
# ============================================

@pytest.fixture
def mock_pinecone_index():
    """
    Mock Pinecone index for testing.
    ISO 25010: Testability - Modularity
    """
    mock_index = Mock()
    mock_index.describe_index_stats.return_value = Mock(
        total_vector_count=1000,
        dimension=768
    )
    mock_index.query.return_value = Mock(
        matches=[
            Mock(
                score=0.95,
                metadata={
                    "titulo": "Contador Junior",
                    "departamento": "LIMA",
                    "provincia": "LIMA",
                    "distrito": "Miraflores",
                    "sector": "Finanzas",
                    "esco": "Contadores",
                    "vacantes": 2,
                    "sin_experiencia": True,
                    "espcd": False,
                    "activo": True
                }
            ),
            Mock(
                score=0.88,
                metadata={
                    "titulo": "Asistente Contable",
                    "departamento": "LIMA",
                    "provincia": "LIMA",
                    "distrito": "San Isidro",
                    "sector": "Consultoría",
                    "esco": "Asistentes contables",
                    "vacantes": 1,
                    "sin_experiencia": False,
                    "espcd": True,
                    "activo": True
                }
            )
        ]
    )
    return mock_index


@pytest.fixture
def mock_embedding_model():
    """
    Mock Vertex AI embedding model for testing.
    ISO 25010: Testability - Modularity
    """
    mock_model = Mock()
    mock_embedding = Mock()
    mock_embedding.values = [0.1] * 768  # 768-dimensional embedding
    mock_model.get_embeddings.return_value = [mock_embedding]
    return mock_model


@pytest.fixture
def vector_client_instance(mock_pinecone_index, mock_embedding_model):
    """
    VectorClient instance with mocked dependencies.
    ISO 25010: Testability
    """
    from vector_client import VectorClient
    client = VectorClient()
    client.pinecone_index = mock_pinecone_index
    client.embedding_model = mock_embedding_model
    client._initialized = True
    return client


# ============================================
# RAG MANAGER FIXTURES
# ============================================

@pytest.fixture
def mock_llm():
    """
    Mock LLM for testing.
    ISO 25010: Testability - Modularity
    """
    mock = Mock()
    mock.invoke.return_value = "Encontré estas opciones de trabajo para ti..."
    return mock


@pytest.fixture
def mock_rag_chain():
    """
    Mock RAG chain for testing.
    ISO 25010: Testability
    """
    mock = Mock()
    mock.invoke.return_value = "¡Hola! Soy EmpleoBot. ¿En qué puedo ayudarte?"
    return mock


# ============================================
# FASTAPI TEST CLIENT FIXTURES
# ============================================

@pytest.fixture
def test_client():
    """
    FastAPI test client for API testing.
    ISO 25010: Reliability - Availability
    """
    from fastapi.testclient import TestClient
    
    # Import with mocked dependencies
    with patch('vector_client.VectorClient.inicializar'), \
         patch('rag_manager.RAGManager.inicializar'):
        from main import app
        
        # Mock the initialization
        from vector_client import vector_client
        from rag_manager import rag_manager
        
        vector_client._initialized = True
        vector_client.pinecone_index = Mock()
        vector_client.pinecone_index.describe_index_stats.return_value = Mock(
            total_vector_count=100,
            dimension=768
        )
        vector_client.embedding_model = Mock()
        
        rag_manager._initialized = True
        rag_manager.llm = Mock()
        rag_manager.rag_chain = Mock()
        
        client = TestClient(app)
        yield client


@pytest.fixture
def async_test_client():
    """
    Async FastAPI test client for async API testing.
    ISO 25010: Reliability
    """
    from httpx import AsyncClient, ASGITransport
    
    with patch('vector_client.VectorClient.inicializar'), \
         patch('rag_manager.RAGManager.inicializar'):
        from main import app
        return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


# ============================================
# PERFORMANCE TESTING FIXTURES
# ============================================

@pytest.fixture
def performance_thresholds() -> Dict[str, float]:
    """
    Performance thresholds for testing.
    ISO 25010: Performance Efficiency - Time Behaviour
    """
    return {
        "intent_detection_ms": 10.0,  # Max 10ms for intent detection
        "message_extraction_ms": 5.0,  # Max 5ms for message extraction
        "prompt_formatting_ms": 10.0,  # Max 10ms for prompt formatting
        "embedding_generation_ms": 500.0,  # Max 500ms for embedding (external API)
        "vector_search_ms": 1000.0,  # Max 1s for vector search
        "api_response_ms": 5000.0,  # Max 5s for full API response
    }


# ============================================
# SECURITY TESTING FIXTURES
# ============================================

@pytest.fixture
def malicious_inputs() -> Dict[str, str]:
    """
    Malicious inputs for security testing.
    ISO 25010: Security - Integrity
    """
    return {
        "sql_injection": "'; DROP TABLE users; --",
        "xss_script": "<script>alert('XSS')</script>",
        "path_traversal": "../../../etc/passwd",
        "command_injection": "; rm -rf /",
        "null_byte": "test\x00.txt",
        "overflow_attempt": "A" * 100000,
        "unicode_exploit": "\u202e\u0000\u200b",
        "json_injection": '{"key": "value", "__proto__": {"admin": true}}',
    }


@pytest.fixture
def sensitive_data_patterns() -> list:
    """
    Patterns to check for sensitive data leakage.
    ISO 25010: Security - Confidentiality
    """
    return [
        r"api[_-]?key",
        r"secret",
        r"password",
        r"token",
        r"credential",
        r"private[_-]?key",
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",  # Email
        r"\b\d{8,}\b",  # Phone numbers (8+ digits)
    ]


# ============================================
# HELPER FUNCTIONS
# ============================================

def assert_iso25010_compliance(test_name: str, characteristic: str, result: bool, details: str = ""):
    """
    Helper to assert and log ISO 25010 compliance.
    """
    status = "✅ PASS" if result else "❌ FAIL"
    print(f"\n{status} - {test_name}")
    print(f"  ISO 25010 Characteristic: {characteristic}")
    if details:
        print(f"  Details: {details}")
    assert result, f"ISO 25010 {characteristic} test failed: {test_name}"
