"""
API Endpoint Tests for FastAPI Application
==========================================
ISO 25010 Quality Characteristics:
- Reliability (Availability, Fault Tolerance)
- Functional Suitability (Correctness, Completeness)
- Performance Efficiency (Time Behaviour)

Tests FastAPI endpoints for the EmpleoBot service.
"""

import pytest
import time
from unittest.mock import Mock, AsyncMock, patch


class TestEndpointRaiz:
    """
    Test suite for root endpoint ('/').
    ISO 25010: Reliability - Availability
    """
    
    @pytest.mark.availability
    @pytest.mark.unit
    def test_endpoint_raiz_disponible(self, test_client):
        """Test root endpoint is available."""
        response = test_client.get("/")
        
        assert response.status_code == 200
    
    @pytest.mark.availability
    @pytest.mark.unit
    def test_endpoint_raiz_contenido(self, test_client):
        """Test root endpoint returns expected content."""
        response = test_client.get("/")
        data = response.json()
        
        assert "estado" in data
        assert data["estado"] == "en linea"
        assert "servicio" in data
        assert "EmpleoBot" in data["servicio"]
        assert "version" in data


class TestEndpointSalud:
    """
    Test suite for health check endpoint ('/salud').
    ISO 25010: Reliability - Availability
    """
    
    @pytest.mark.availability
    @pytest.mark.unit
    def test_endpoint_salud_disponible(self, test_client):
        """Test health endpoint is available."""
        response = test_client.get("/salud")
        
        assert response.status_code == 200
    
    @pytest.mark.availability
    @pytest.mark.unit
    def test_endpoint_salud_estructura(self, test_client):
        """Test health endpoint returns expected structure."""
        response = test_client.get("/salud")
        data = response.json()
        
        assert "estado" in data
        assert "timestamp" in data
        assert "componentes" in data
        assert "vector_client" in data["componentes"]
        assert "rag_manager" in data["componentes"]
    
    @pytest.mark.availability
    @pytest.mark.unit
    def test_endpoint_health_alias(self, test_client):
        """Test /health alias endpoint."""
        response = test_client.get("/health")
        
        assert response.status_code == 200


class TestEndpointWebhook:
    """
    Test suite for webhook endpoint ('/webhook').
    ISO 25010: Functional Suitability - Functional Correctness
    """
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_webhook_evento_no_mensaje(self, test_client, sample_webhook_payloads):
        """Test webhook ignores non-message events."""
        payload = sample_webhook_payloads["connection_update"]
        
        response = test_client.post("/webhook", json=payload)
        
        assert response.status_code == 200
        data = response.json()
        assert data["exito"] is True
        assert "ignorado" in data["mensaje"].lower() or "connection" in data["mensaje"].lower()
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_webhook_mensaje_propio_ignorado(self, test_client, sample_webhook_payloads):
        """Test webhook ignores own messages."""
        payload = sample_webhook_payloads["own_message"]
        
        response = test_client.post("/webhook", json=payload)
        
        assert response.status_code == 200
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_webhook_mensaje_grupo_ignorado(self, test_client, sample_webhook_payloads):
        """Test webhook ignores group messages."""
        payload = sample_webhook_payloads["group_message"]
        
        response = test_client.post("/webhook", json=payload)
        
        assert response.status_code == 200
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_webhook_mensaje_muy_corto(self, test_client):
        """Test webhook ignores very short messages."""
        payload = {
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "51999888777@s.whatsapp.net",
                    "fromMe": False
                },
                "message": {
                    "conversation": "a"  # Single character
                }
            }
        }
        
        response = test_client.post("/webhook", json=payload)
        
        assert response.status_code == 200
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_webhook_mensaje_valido(self, test_client, sample_webhook_payloads):
        """Test webhook processes valid message."""
        payload = sample_webhook_payloads["valid_message"]
        
        with patch('main.rag_manager') as mock_rag, \
             patch('main.request_handler') as mock_handler:
            
            mock_rag.procesar_mensaje = AsyncMock(return_value="Respuesta del bot")
            mock_handler.enviar_mensaje_whatsapp = AsyncMock(return_value=True)
            mock_handler.es_evento_mensaje.return_value = True
            mock_handler.extraer_datos_mensaje.return_value = ("51999888777", "Hola, busco trabajo")
            mock_handler.obtener_tipo_evento.return_value = "messages.upsert"
            
            response = test_client.post("/webhook", json=payload)
            
            assert response.status_code == 200


class TestEndpointPruebaBuscar:
    """
    Test suite for search test endpoint ('/prueba/buscar').
    ISO 25010: Functional Suitability - Functional Completeness
    """
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_prueba_buscar_disponible(self, test_client):
        """Test search test endpoint is available."""
        with patch('main.rag_manager') as mock_rag:
            mock_rag.buscar_empleos.return_value = "Resultados de búsqueda"
            
            response = test_client.post("/prueba/buscar?consulta=contador")
            
            assert response.status_code == 200
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_prueba_buscar_estructura(self, test_client):
        """Test search test endpoint response structure."""
        with patch('main.rag_manager') as mock_rag:
            mock_rag.buscar_empleos.return_value = "EMPLEO 1: Contador..."
            
            response = test_client.post("/prueba/buscar?consulta=contador+Lima")
            data = response.json()
            
            assert "consulta" in data
            assert "resultados" in data


class TestEndpointPruebaChat:
    """
    Test suite for chat test endpoint ('/prueba/chat').
    ISO 25010: Functional Suitability - Functional Correctness
    """
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_prueba_chat_disponible(self, test_client):
        """Test chat test endpoint is available."""
        with patch('main.rag_manager') as mock_rag:
            mock_rag.procesar_mensaje = AsyncMock(return_value="¡Hola!")
            
            response = test_client.post("/prueba/chat?telefono=51999888777&mensaje=Hola")
            
            assert response.status_code == 200
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_prueba_chat_estructura(self, test_client):
        """Test chat test endpoint response structure."""
        with patch('main.rag_manager') as mock_rag:
            mock_rag.procesar_mensaje = AsyncMock(return_value="Respuesta del bot")
            
            response = test_client.post("/prueba/chat?telefono=51999888777&mensaje=Hola")
            data = response.json()
            
            assert "telefono" in data
            assert "mensaje" in data
            assert "respuesta" in data


class TestEndpointConversaciones:
    """
    Test suite for conversations endpoint ('/conversaciones').
    ISO 25010: Functional Suitability - Functional Appropriateness
    """
    
    @pytest.mark.functional_appropriateness
    @pytest.mark.unit
    def test_obtener_conversaciones(self, test_client):
        """Test getting all conversations."""
        with patch('main.prompt_engineer') as mock_prompt:
            mock_prompt.obtener_conversaciones.return_value = {
                "51999888777": {"total_mensajes": 5, "ultimo_mensaje": "2025-01-01T10:00:00"}
            }
            mock_prompt.total_conversaciones.return_value = 1
            
            response = test_client.get("/conversaciones")
            
            assert response.status_code == 200
            data = response.json()
            assert "total_conversaciones" in data
            assert "conversaciones" in data
    
    @pytest.mark.functional_appropriateness
    @pytest.mark.unit
    def test_limpiar_conversacion_especifica(self, test_client):
        """Test clearing specific conversation."""
        with patch('main.prompt_engineer') as mock_prompt:
            mock_prompt.limpiar_conversacion.return_value = True
            
            response = test_client.delete("/conversaciones/51999888777")
            
            assert response.status_code == 200
            data = response.json()
            assert data["exito"] is True
    
    @pytest.mark.functional_appropriateness
    @pytest.mark.unit
    def test_limpiar_conversacion_no_existente(self, test_client):
        """Test clearing non-existent conversation."""
        with patch('main.prompt_engineer') as mock_prompt:
            mock_prompt.limpiar_conversacion.return_value = False
            
            response = test_client.delete("/conversaciones/numero_inexistente")
            
            assert response.status_code == 200
            data = response.json()
            assert data["exito"] is False
    
    @pytest.mark.functional_appropriateness
    @pytest.mark.unit
    def test_limpiar_todas_conversaciones(self, test_client):
        """Test clearing all conversations."""
        with patch('main.prompt_engineer') as mock_prompt:
            mock_prompt.limpiar_todas_conversaciones.return_value = 5
            
            response = test_client.delete("/conversaciones")
            
            assert response.status_code == 200
            data = response.json()
            assert data["exito"] is True
            assert "5" in data["mensaje"]


class TestEndpointEstadisticas:
    """
    Test suite for statistics endpoint ('/estadisticas').
    ISO 25010: Functional Suitability - Functional Completeness
    """
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_obtener_estadisticas(self, test_client):
        """Test getting service statistics."""
        with patch('main.vector_client') as mock_vector, \
             patch('main.prompt_engineer') as mock_prompt:
            
            mock_vector.obtener_estadisticas.return_value = {
                "total_vectores": 1000,
                "dimension": 768
            }
            mock_prompt.total_conversaciones.return_value = 10
            mock_prompt.total_mensajes.return_value = 50
            
            response = test_client.get("/estadisticas")
            
            assert response.status_code == 200
            data = response.json()
            assert "servicio" in data
            assert "estado" in data
            assert "pinecone" in data
            assert "conversaciones" in data
            assert "configuracion" in data


class TestRendimientoEndpoints:
    """
    Test suite for endpoint performance.
    ISO 25010: Performance Efficiency - Time Behaviour
    """
    
    @pytest.mark.time_behaviour
    @pytest.mark.unit
    def test_rendimiento_endpoint_raiz(self, test_client, performance_thresholds):
        """Test root endpoint response time."""
        start_time = time.time()
        for _ in range(10):
            test_client.get("/")
        elapsed_ms = (time.time() - start_time) * 1000 / 10
        
        assert elapsed_ms < 100, f"Root endpoint took {elapsed_ms:.2f}ms"
    
    @pytest.mark.time_behaviour
    @pytest.mark.unit
    def test_rendimiento_endpoint_salud(self, test_client, performance_thresholds):
        """Test health endpoint response time."""
        start_time = time.time()
        for _ in range(10):
            test_client.get("/salud")
        elapsed_ms = (time.time() - start_time) * 1000 / 10
        
        assert elapsed_ms < 200, f"Health endpoint took {elapsed_ms:.2f}ms"


class TestFaultToleranceEndpoints:
    """
    Test suite for endpoint fault tolerance.
    ISO 25010: Reliability - Fault Tolerance
    """
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    def test_webhook_payload_invalido(self, test_client):
        """Test webhook handles invalid payload."""
        response = test_client.post("/webhook", json={"invalid": "payload"})
        
        # Should not crash, should return 200 with appropriate message
        assert response.status_code == 200
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    def test_webhook_payload_vacio(self, test_client):
        """Test webhook handles empty payload."""
        response = test_client.post("/webhook", json={})
        
        assert response.status_code == 200
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    def test_webhook_sin_json(self, test_client):
        """Test webhook handles request without JSON."""
        response = test_client.post(
            "/webhook",
            content="not json",
            headers={"Content-Type": "text/plain"}
        )
        
        # Should return error but not crash
        assert response.status_code in [200, 400, 422]


class TestSeguridadEndpoints:
    """
    Test suite for endpoint security.
    ISO 25010: Security - Integrity
    """
    
    @pytest.mark.integrity
    @pytest.mark.security
    def test_webhook_xss_en_mensaje(self, test_client, malicious_inputs):
        """Test webhook handles XSS in message."""
        payload = {
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "51999888777@s.whatsapp.net",
                    "fromMe": False
                },
                "message": {
                    "conversation": malicious_inputs["xss_script"]
                }
            }
        }
        
        response = test_client.post("/webhook", json=payload)
        
        # Should handle gracefully
        assert response.status_code == 200
    
    @pytest.mark.integrity
    @pytest.mark.security
    def test_prueba_buscar_sql_injection(self, test_client, malicious_inputs):
        """Test search endpoint handles SQL injection."""
        with patch('main.rag_manager') as mock_rag:
            mock_rag.buscar_empleos.return_value = "No results"
            
            response = test_client.post(
                f"/prueba/buscar?consulta={malicious_inputs['sql_injection']}"
            )
            
            assert response.status_code == 200
    
    @pytest.mark.integrity
    @pytest.mark.security
    def test_webhook_mensaje_muy_largo(self, test_client, malicious_inputs):
        """Test webhook handles very long message."""
        payload = {
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "51999888777@s.whatsapp.net",
                    "fromMe": False
                },
                "message": {
                    "conversation": malicious_inputs["overflow_attempt"]
                }
            }
        }
        
        response = test_client.post("/webhook", json=payload)
        
        # Should handle large payload
        assert response.status_code == 200
