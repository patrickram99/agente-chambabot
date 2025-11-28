"""
Unit Tests for PromptEngineer
=============================
ISO 25010 Quality Characteristics:
- Functional Suitability (Completeness, Correctness)
- Reliability (Maturity, Fault Tolerance)
- Performance Efficiency (Time Behaviour, Resource Utilization)

Tests prompt management and conversation history.
"""

import pytest
import time
from datetime import datetime


class TestPromptEngineerInit:
    """
    Test suite for PromptEngineer initialization.
    ISO 25010: Reliability - Maturity
    """
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_inicializacion_correcta(self, prompt_engineer_instance):
        """Test proper initialization of PromptEngineer."""
        assert prompt_engineer_instance.historial_conversaciones == {}
        assert prompt_engineer_instance.max_historial_por_usuario == 20
        assert prompt_engineer_instance.max_intercambios_contexto == 5
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_system_prompt_existe(self, prompt_engineer_instance):
        """Test that system prompt is defined and not empty."""
        prompt = prompt_engineer_instance.get_system_prompt()
        assert prompt is not None
        assert len(prompt) > 100  # Should be substantial
        assert "EmpleoBot" in prompt
        assert "{context}" in prompt
        assert "{chat_history}" in prompt


class TestAgregarAlHistorial:
    """
    Test suite for agregar_al_historial method.
    ISO 25010: Functional Suitability - Functional Correctness
    """
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_agregar_primer_mensaje(self, prompt_engineer_instance):
        """Test adding first message to history."""
        telefono = "51999888777"
        prompt_engineer_instance.agregar_al_historial(telefono, "humano", "Hola")
        
        assert telefono in prompt_engineer_instance.historial_conversaciones
        assert len(prompt_engineer_instance.historial_conversaciones[telefono]) == 1
        assert prompt_engineer_instance.historial_conversaciones[telefono][0]["contenido"] == "Hola"
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_agregar_multiples_mensajes(self, prompt_engineer_instance):
        """Test adding multiple messages to history."""
        telefono = "51999888777"
        
        prompt_engineer_instance.agregar_al_historial(telefono, "humano", "Hola")
        prompt_engineer_instance.agregar_al_historial(telefono, "asistente", "¡Hola! ¿En qué te ayudo?")
        prompt_engineer_instance.agregar_al_historial(telefono, "humano", "Busco trabajo")
        
        assert len(prompt_engineer_instance.historial_conversaciones[telefono]) == 3
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_agregar_mensaje_incluye_timestamp(self, prompt_engineer_instance):
        """Test that messages include timestamp."""
        telefono = "51999888777"
        prompt_engineer_instance.agregar_al_historial(telefono, "humano", "Test")
        
        mensaje = prompt_engineer_instance.historial_conversaciones[telefono][0]
        assert "timestamp" in mensaje
        # Verify timestamp format
        datetime.fromisoformat(mensaje["timestamp"])
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_limite_historial_por_usuario(self, prompt_engineer_instance):
        """Test that history respects per-user limit."""
        telefono = "51999888777"
        max_mensajes = prompt_engineer_instance.max_historial_por_usuario
        
        # Add more messages than the limit
        for i in range(max_mensajes + 10):
            prompt_engineer_instance.agregar_al_historial(telefono, "humano", f"Mensaje {i}")
        
        assert len(prompt_engineer_instance.historial_conversaciones[telefono]) == max_mensajes
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_conversaciones_independientes(self, prompt_engineer_instance):
        """Test that different phone numbers have independent histories."""
        telefono1 = "51999888777"
        telefono2 = "51888777666"
        
        prompt_engineer_instance.agregar_al_historial(telefono1, "humano", "Mensaje 1")
        prompt_engineer_instance.agregar_al_historial(telefono2, "humano", "Mensaje 2")
        
        assert len(prompt_engineer_instance.historial_conversaciones[telefono1]) == 1
        assert len(prompt_engineer_instance.historial_conversaciones[telefono2]) == 1
        assert prompt_engineer_instance.historial_conversaciones[telefono1][0]["contenido"] == "Mensaje 1"
        assert prompt_engineer_instance.historial_conversaciones[telefono2][0]["contenido"] == "Mensaje 2"


class TestFormatearHistorialChat:
    """
    Test suite for formatear_historial_chat method.
    ISO 25010: Functional Suitability - Functional Completeness
    """
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_historial_vacio(self, prompt_engineer_instance):
        """Test formatting empty history."""
        resultado = prompt_engineer_instance.formatear_historial_chat("51999888777")
        assert resultado == "Primera interacción con este usuario."
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_formateo_historial_existente(self, prompt_engineer_instance):
        """Test formatting existing history."""
        telefono = "51999888777"
        
        prompt_engineer_instance.agregar_al_historial(telefono, "humano", "Hola")
        prompt_engineer_instance.agregar_al_historial(telefono, "asistente", "¡Hola!")
        
        resultado = prompt_engineer_instance.formatear_historial_chat(telefono)
        
        assert "Usuario: Hola" in resultado
        assert "EmpleoBot: ¡Hola!" in resultado
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_limite_intercambios_contexto(self, prompt_engineer_instance):
        """Test that only recent exchanges are formatted."""
        telefono = "51999888777"
        max_intercambios = prompt_engineer_instance.max_intercambios_contexto
        
        # Add many messages
        for i in range(max_intercambios * 4):  # Double the limit
            prompt_engineer_instance.agregar_al_historial(telefono, "humano", f"Mensaje {i}")
            prompt_engineer_instance.agregar_al_historial(telefono, "asistente", f"Respuesta {i}")
        
        resultado = prompt_engineer_instance.formatear_historial_chat(telefono)
        
        # Should only contain the last max_intercambios * 2 messages
        lineas = resultado.strip().split("\n")
        assert len(lineas) == max_intercambios * 2


class TestObtenerConversaciones:
    """
    Test suite for obtener_conversaciones method.
    ISO 25010: Functional Suitability - Functional Appropriateness
    """
    
    @pytest.mark.functional_appropriateness
    @pytest.mark.unit
    def test_sin_conversaciones(self, prompt_engineer_instance):
        """Test getting conversations when none exist."""
        resultado = prompt_engineer_instance.obtener_conversaciones()
        assert resultado == {}
    
    @pytest.mark.functional_appropriateness
    @pytest.mark.unit
    def test_resumen_conversaciones(self, prompt_engineer_instance):
        """Test getting conversation summary."""
        telefono1 = "51999888777"
        telefono2 = "51888777666"
        
        prompt_engineer_instance.agregar_al_historial(telefono1, "humano", "Msg 1")
        prompt_engineer_instance.agregar_al_historial(telefono1, "asistente", "Resp 1")
        prompt_engineer_instance.agregar_al_historial(telefono2, "humano", "Msg 2")
        
        resultado = prompt_engineer_instance.obtener_conversaciones()
        
        assert telefono1 in resultado
        assert telefono2 in resultado
        assert resultado[telefono1]["total_mensajes"] == 2
        assert resultado[telefono2]["total_mensajes"] == 1
        assert resultado[telefono1]["ultimo_mensaje"] is not None


class TestLimpiarConversacion:
    """
    Test suite for conversation cleanup methods.
    ISO 25010: Reliability - Recoverability
    """
    
    @pytest.mark.recoverability
    @pytest.mark.unit
    def test_limpiar_conversacion_existente(self, prompt_engineer_instance):
        """Test clearing existing conversation."""
        telefono = "51999888777"
        
        prompt_engineer_instance.agregar_al_historial(telefono, "humano", "Test")
        resultado = prompt_engineer_instance.limpiar_conversacion(telefono)
        
        assert resultado is True
        assert telefono not in prompt_engineer_instance.historial_conversaciones
    
    @pytest.mark.recoverability
    @pytest.mark.unit
    def test_limpiar_conversacion_inexistente(self, prompt_engineer_instance):
        """Test clearing non-existent conversation."""
        resultado = prompt_engineer_instance.limpiar_conversacion("numero_inexistente")
        assert resultado is False
    
    @pytest.mark.recoverability
    @pytest.mark.unit
    def test_limpiar_todas_conversaciones(self, prompt_engineer_instance):
        """Test clearing all conversations."""
        prompt_engineer_instance.agregar_al_historial("tel1", "humano", "Msg 1")
        prompt_engineer_instance.agregar_al_historial("tel2", "humano", "Msg 2")
        prompt_engineer_instance.agregar_al_historial("tel3", "humano", "Msg 3")
        
        cantidad = prompt_engineer_instance.limpiar_todas_conversaciones()
        
        assert cantidad == 3
        assert prompt_engineer_instance.historial_conversaciones == {}


class TestEstadisticas:
    """
    Test suite for statistics methods.
    ISO 25010: Functional Suitability - Functional Completeness
    """
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_total_conversaciones(self, prompt_engineer_instance):
        """Test counting total conversations."""
        prompt_engineer_instance.agregar_al_historial("tel1", "humano", "Msg")
        prompt_engineer_instance.agregar_al_historial("tel2", "humano", "Msg")
        prompt_engineer_instance.agregar_al_historial("tel3", "humano", "Msg")
        
        assert prompt_engineer_instance.total_conversaciones() == 3
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_total_mensajes(self, prompt_engineer_instance):
        """Test counting total messages across all conversations."""
        prompt_engineer_instance.agregar_al_historial("tel1", "humano", "Msg 1")
        prompt_engineer_instance.agregar_al_historial("tel1", "asistente", "Resp 1")
        prompt_engineer_instance.agregar_al_historial("tel2", "humano", "Msg 2")
        
        assert prompt_engineer_instance.total_mensajes() == 3


class TestRendimientoPromptEngineer:
    """
    Test suite for performance.
    ISO 25010: Performance Efficiency - Time Behaviour
    """
    
    @pytest.mark.time_behaviour
    @pytest.mark.unit
    def test_rendimiento_agregar_historial(self, prompt_engineer_instance, performance_thresholds):
        """Test adding to history completes within threshold."""
        telefono = "51999888777"
        
        start_time = time.time()
        for i in range(100):
            prompt_engineer_instance.agregar_al_historial(telefono, "humano", f"Mensaje {i}")
        elapsed_ms = (time.time() - start_time) * 1000 / 100
        
        assert elapsed_ms < 1.0, f"Adding to history took {elapsed_ms:.2f}ms per message"
    
    @pytest.mark.time_behaviour
    @pytest.mark.unit
    def test_rendimiento_formatear_historial(self, prompt_engineer_instance, performance_thresholds):
        """Test formatting history completes within threshold."""
        telefono = "51999888777"
        
        # Add messages
        for i in range(20):
            prompt_engineer_instance.agregar_al_historial(telefono, "humano", f"Mensaje largo {i} " * 10)
            prompt_engineer_instance.agregar_al_historial(telefono, "asistente", f"Respuesta larga {i} " * 10)
        
        start_time = time.time()
        for _ in range(100):
            prompt_engineer_instance.formatear_historial_chat(telefono)
        elapsed_ms = (time.time() - start_time) * 1000 / 100
        
        assert elapsed_ms < performance_thresholds["prompt_formatting_ms"], \
            f"Formatting took {elapsed_ms:.2f}ms, threshold is {performance_thresholds['prompt_formatting_ms']}ms"


class TestCasosEspecialesPromptEngineer:
    """
    Test suite for edge cases.
    ISO 25010: Reliability - Fault Tolerance
    """
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    def test_mensaje_con_caracteres_especiales(self, prompt_engineer_instance):
        """Test handling messages with special characters."""
        telefono = "51999888777"
        mensaje_especial = "Hola! ¿Cómo estás? 👋 <script>alert('xss')</script>"
        
        prompt_engineer_instance.agregar_al_historial(telefono, "humano", mensaje_especial)
        
        assert prompt_engineer_instance.historial_conversaciones[telefono][0]["contenido"] == mensaje_especial
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    def test_mensaje_vacio(self, prompt_engineer_instance):
        """Test handling empty message."""
        telefono = "51999888777"
        
        prompt_engineer_instance.agregar_al_historial(telefono, "humano", "")
        
        assert prompt_engineer_instance.historial_conversaciones[telefono][0]["contenido"] == ""
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    def test_mensaje_muy_largo(self, prompt_engineer_instance):
        """Test handling very long message."""
        telefono = "51999888777"
        mensaje_largo = "A" * 10000
        
        prompt_engineer_instance.agregar_al_historial(telefono, "humano", mensaje_largo)
        
        assert len(prompt_engineer_instance.historial_conversaciones[telefono][0]["contenido"]) == 10000
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    def test_numero_telefono_formato_variado(self, prompt_engineer_instance):
        """Test handling various phone number formats."""
        formatos = [
            "51999888777",
            "+51999888777",
            "999888777",
            "51 999 888 777"
        ]
        
        for i, formato in enumerate(formatos):
            prompt_engineer_instance.agregar_al_historial(formato, "humano", f"Mensaje {i}")
        
        assert len(prompt_engineer_instance.historial_conversaciones) == len(formatos)


class TestSystemPromptQuality:
    """
    Test suite for system prompt quality.
    ISO 25010: Usability - Appropriateness Recognizability
    """
    
    @pytest.mark.appropriateness_recognizability
    @pytest.mark.unit
    def test_prompt_contiene_instrucciones_clave(self, prompt_engineer_instance):
        """Test that system prompt contains key instructions."""
        prompt = prompt_engineer_instance.get_system_prompt()
        
        # Should contain key elements
        assert "español" in prompt.lower()
        assert "whatsapp" in prompt.lower()
        assert "empleo" in prompt.lower() or "trabajo" in prompt.lower()
        assert "peru" in prompt.lower() or "perú" in prompt.lower()
    
    @pytest.mark.appropriateness_recognizability
    @pytest.mark.unit
    def test_prompt_contiene_ejemplos(self, prompt_engineer_instance):
        """Test that system prompt contains examples."""
        prompt = prompt_engineer_instance.get_system_prompt()
        
        # Should contain example sections
        assert "ejemplo" in prompt.lower() or "example" in prompt.lower()
    
    @pytest.mark.appropriateness_recognizability
    @pytest.mark.unit
    def test_prompt_contiene_restricciones(self, prompt_engineer_instance):
        """Test that system prompt contains restrictions."""
        prompt = prompt_engineer_instance.get_system_prompt()
        
        # Should contain restrictions
        assert "importante" in prompt.lower() or "important" in prompt.lower()
        assert "no inventes" in prompt.lower() or "solo proporciona" in prompt.lower()
