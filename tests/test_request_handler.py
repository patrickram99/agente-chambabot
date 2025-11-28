"""
Unit Tests for RequestHandler
=============================
ISO 25010 Quality Characteristics:
- Functional Suitability (Correctness, Completeness)
- Compatibility (Interoperability)
- Reliability (Fault Tolerance)
- Security (Integrity)

Tests webhook handling and WhatsApp message processing.
"""

import pytest
import time
from unittest.mock import Mock, AsyncMock, patch


class TestExtraerDatosMensaje:
    """
    Test suite for extraer_datos_mensaje method.
    ISO 25010: Functional Suitability - Functional Correctness
    """
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_extraer_mensaje_texto_simple(self, request_handler_instance, sample_webhook_payloads):
        """Test extraction of simple text message."""
        payload = sample_webhook_payloads["valid_message"]
        
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        assert numero == "51999888777"
        assert texto == "Hola, busco trabajo"
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_extraer_mensaje_texto_extendido(self, request_handler_instance, sample_webhook_payloads):
        """Test extraction of extended text message."""
        payload = sample_webhook_payloads["extended_text_message"]
        
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        assert numero == "51999888777"
        assert texto == "Busco trabajo de contador"
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_extraer_respuesta_boton(self, request_handler_instance, sample_webhook_payloads):
        """Test extraction of button response message."""
        payload = sample_webhook_payloads["button_response"]
        
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        assert numero == "51999888777"
        assert texto == "opcion_1"
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_extraer_respuesta_lista(self, request_handler_instance, sample_webhook_payloads):
        """Test extraction of list response message."""
        payload = sample_webhook_payloads["list_response"]
        
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        assert numero == "51999888777"
        assert texto == "Opción seleccionada"
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_ignorar_mensaje_propio(self, request_handler_instance, sample_webhook_payloads):
        """Test that own messages are ignored."""
        payload = sample_webhook_payloads["own_message"]
        
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        assert numero is None
        assert texto is None
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_ignorar_mensaje_grupo(self, request_handler_instance, sample_webhook_payloads):
        """Test that group messages are ignored."""
        payload = sample_webhook_payloads["group_message"]
        
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        assert numero is None
        assert texto is None
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_payload_invalido(self, request_handler_instance, sample_webhook_payloads):
        """Test handling of invalid payload."""
        payload = sample_webhook_payloads["invalid_payload"]
        
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        assert numero == ""  # Empty after removing suffix
        assert texto is None


class TestEsEventoMensaje:
    """
    Test suite for es_evento_mensaje method.
    ISO 25010: Compatibility - Interoperability
    """
    
    @pytest.mark.interoperability
    @pytest.mark.unit
    def test_evento_mensaje_valido(self, request_handler_instance, sample_webhook_payloads):
        """Test detection of valid message event."""
        payload = sample_webhook_payloads["valid_message"]
        
        assert request_handler_instance.es_evento_mensaje(payload) is True
    
    @pytest.mark.interoperability
    @pytest.mark.unit
    def test_evento_conexion_no_es_mensaje(self, request_handler_instance, sample_webhook_payloads):
        """Test that connection events are not message events."""
        payload = sample_webhook_payloads["connection_update"]
        
        assert request_handler_instance.es_evento_mensaje(payload) is False
    
    @pytest.mark.interoperability
    @pytest.mark.unit
    def test_evento_vacio(self, request_handler_instance):
        """Test handling of empty event."""
        payload = {"event": ""}
        
        assert request_handler_instance.es_evento_mensaje(payload) is False
    
    @pytest.mark.interoperability
    @pytest.mark.unit
    def test_evento_desconocido(self, request_handler_instance):
        """Test handling of unknown event."""
        payload = {"event": "unknown.event"}
        
        assert request_handler_instance.es_evento_mensaje(payload) is False


class TestObtenerTipoEvento:
    """
    Test suite for obtener_tipo_evento method.
    ISO 25010: Functional Suitability - Functional Completeness
    """
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_obtener_tipo_mensaje(self, request_handler_instance, sample_webhook_payloads):
        """Test getting message event type."""
        payload = sample_webhook_payloads["valid_message"]
        
        tipo = request_handler_instance.obtener_tipo_evento(payload)
        
        assert tipo == "messages.upsert"
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_obtener_tipo_conexion(self, request_handler_instance, sample_webhook_payloads):
        """Test getting connection event type."""
        payload = sample_webhook_payloads["connection_update"]
        
        tipo = request_handler_instance.obtener_tipo_evento(payload)
        
        assert tipo == "connection.update"
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_obtener_tipo_desconocido(self, request_handler_instance):
        """Test getting unknown event type."""
        payload = {}
        
        tipo = request_handler_instance.obtener_tipo_evento(payload)
        
        assert tipo == "desconocido"


class TestEnviarMensajeWhatsapp:
    """
    Test suite for enviar_mensaje_whatsapp method.
    ISO 25010: Reliability - Fault Tolerance
    """
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_enviar_mensaje_exitoso(self, request_handler_instance):
        """Test successful message sending."""
        with patch('httpx.AsyncClient') as mock_client:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_client.return_value.__aenter__.return_value.post = AsyncMock(return_value=mock_response)
            
            resultado = await request_handler_instance.enviar_mensaje_whatsapp(
                "51999888777", 
                "¡Hola! Este es un mensaje de prueba"
            )
            
            assert resultado is True
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_enviar_mensaje_codigo_201(self, request_handler_instance):
        """Test message sending with 201 response."""
        with patch('httpx.AsyncClient') as mock_client:
            mock_response = Mock()
            mock_response.status_code = 201
            mock_client.return_value.__aenter__.return_value.post = AsyncMock(return_value=mock_response)
            
            resultado = await request_handler_instance.enviar_mensaje_whatsapp(
                "51999888777", 
                "Mensaje de prueba"
            )
            
            assert resultado is True
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_enviar_mensaje_error_servidor(self, request_handler_instance):
        """Test handling of server error."""
        with patch('httpx.AsyncClient') as mock_client:
            mock_response = Mock()
            mock_response.status_code = 500
            mock_response.text = "Internal Server Error"
            mock_client.return_value.__aenter__.return_value.post = AsyncMock(return_value=mock_response)
            
            resultado = await request_handler_instance.enviar_mensaje_whatsapp(
                "51999888777", 
                "Mensaje de prueba"
            )
            
            assert resultado is False
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_enviar_mensaje_error_conexion(self, request_handler_instance):
        """Test handling of connection error."""
        with patch('httpx.AsyncClient') as mock_client:
            mock_client.return_value.__aenter__.return_value.post = AsyncMock(
                side_effect=Exception("Connection refused")
            )
            
            resultado = await request_handler_instance.enviar_mensaje_whatsapp(
                "51999888777", 
                "Mensaje de prueba"
            )
            
            assert resultado is False
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_enviar_mensaje_timeout(self, request_handler_instance):
        """Test handling of timeout."""
        import httpx
        
        with patch('httpx.AsyncClient') as mock_client:
            mock_client.return_value.__aenter__.return_value.post = AsyncMock(
                side_effect=httpx.TimeoutException("Request timed out")
            )
            
            resultado = await request_handler_instance.enviar_mensaje_whatsapp(
                "51999888777", 
                "Mensaje de prueba"
            )
            
            assert resultado is False


class TestRendimientoRequestHandler:
    """
    Test suite for performance.
    ISO 25010: Performance Efficiency - Time Behaviour
    """
    
    @pytest.mark.time_behaviour
    @pytest.mark.unit
    def test_rendimiento_extraccion_datos(self, request_handler_instance, sample_webhook_payloads, performance_thresholds):
        """Test message extraction completes within threshold."""
        payload = sample_webhook_payloads["valid_message"]
        
        start_time = time.time()
        for _ in range(100):
            request_handler_instance.extraer_datos_mensaje(payload)
        elapsed_ms = (time.time() - start_time) * 1000 / 100
        
        assert elapsed_ms < performance_thresholds["message_extraction_ms"], \
            f"Extraction took {elapsed_ms:.2f}ms, threshold is {performance_thresholds['message_extraction_ms']}ms"
    
    @pytest.mark.time_behaviour
    @pytest.mark.unit
    def test_rendimiento_verificacion_evento(self, request_handler_instance, sample_webhook_payloads, performance_thresholds):
        """Test event verification completes quickly."""
        payload = sample_webhook_payloads["valid_message"]
        
        start_time = time.time()
        for _ in range(1000):
            request_handler_instance.es_evento_mensaje(payload)
        elapsed_ms = (time.time() - start_time) * 1000 / 1000
        
        assert elapsed_ms < 0.5, f"Event check took {elapsed_ms:.2f}ms"


class TestCasosEspecialesRequestHandler:
    """
    Test suite for edge cases.
    ISO 25010: Reliability - Maturity
    """
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_payload_none(self, request_handler_instance):
        """Test handling of None payload in extraer_datos_mensaje."""
        # This should handle gracefully
        try:
            numero, texto = request_handler_instance.extraer_datos_mensaje(None)
            # If it doesn't raise, should return None, None
        except (TypeError, AttributeError):
            pass  # Expected behavior for None input
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_mensaje_con_emojis(self, request_handler_instance):
        """Test handling of messages with emojis."""
        payload = {
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "51999888777@s.whatsapp.net",
                    "fromMe": False
                },
                "message": {
                    "conversation": "Hola 👋 busco trabajo 💼"
                }
            }
        }
        
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        assert numero == "51999888777"
        assert "👋" in texto
        assert "💼" in texto
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_mensaje_multilinea(self, request_handler_instance):
        """Test handling of multiline messages."""
        payload = {
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "51999888777@s.whatsapp.net",
                    "fromMe": False
                },
                "message": {
                    "conversation": "Hola\nBusco trabajo\nEn Lima"
                }
            }
        }
        
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        assert "Hola" in texto
        assert "Lima" in texto
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_numero_internacional(self, request_handler_instance):
        """Test handling of international phone numbers."""
        payload = {
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "1234567890123@s.whatsapp.net",
                    "fromMe": False
                },
                "message": {
                    "conversation": "Hello"
                }
            }
        }
        
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        assert numero == "1234567890123"


class TestSeguridadRequestHandler:
    """
    Test suite for security.
    ISO 25010: Security - Integrity
    """
    
    @pytest.mark.integrity
    @pytest.mark.security
    def test_mensaje_con_script_injection(self, request_handler_instance, malicious_inputs):
        """Test handling of XSS attempt in message."""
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
        
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        # Should extract the text as-is (validation should happen elsewhere)
        assert numero == "51999888777"
        assert texto is not None
    
    @pytest.mark.integrity
    @pytest.mark.security
    def test_mensaje_con_sql_injection(self, request_handler_instance, malicious_inputs):
        """Test handling of SQL injection attempt."""
        payload = {
            "event": "messages.upsert",
            "data": {
                "key": {
                    "remoteJid": "51999888777@s.whatsapp.net",
                    "fromMe": False
                },
                "message": {
                    "conversation": malicious_inputs["sql_injection"]
                }
            }
        }
        
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        assert numero == "51999888777"
        assert texto is not None
    
    @pytest.mark.integrity
    @pytest.mark.security
    def test_mensaje_muy_largo(self, request_handler_instance, malicious_inputs):
        """Test handling of very long message (potential DoS)."""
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
        
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        assert numero == "51999888777"
        assert texto is not None
        assert len(texto) == 100000  # Should handle large messages
