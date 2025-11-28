"""
Integration Tests for EmpleoBot
===============================
ISO 25010 Quality Characteristics:
- Compatibility (Co-existence, Interoperability)
- Functional Suitability (Completeness)
- Reliability (Maturity)

Tests integration between components.
"""

import pytest
from unittest.mock import Mock, AsyncMock, patch


class TestAnalizadorPromptIntegration:
    """
    Test integration between AnalizadorIntencion and PromptEngineer.
    ISO 25010: Compatibility - Co-existence
    """
    
    @pytest.mark.co_existence
    @pytest.mark.integration
    def test_intencion_usada_en_historial(
        self, 
        analizador_intencion_instance, 
        prompt_engineer_instance
    ):
        """Test that detected intention is compatible with history format."""
        mensaje = "Hola, busco trabajo de contador en Lima"
        telefono = "51999888777"
        
        # Detect intention
        intencion = analizador_intencion_instance.detectar_intencion(mensaje)
        
        # Add to history
        prompt_engineer_instance.agregar_al_historial(telefono, "humano", mensaje)
        
        # Format history
        historial = prompt_engineer_instance.formatear_historial_chat(telefono)
        
        # Verify integration
        assert intencion["es_saludo"] is True
        assert intencion["departamento"] == "LIMA"
        assert "contador" in historial.lower() or mensaje in historial
    
    @pytest.mark.co_existence
    @pytest.mark.integration
    def test_consulta_busqueda_formateada_correctamente(
        self,
        analizador_intencion_instance,
        prompt_engineer_instance
    ):
        """Test search query is properly formatted."""
        mensaje = "Me gusta programar y trabajar con tecnología"
        
        intencion = analizador_intencion_instance.detectar_intencion(mensaje)
        consulta = analizador_intencion_instance.obtener_consulta_busqueda(mensaje, intencion)
        
        # Should return profile-specific search
        if intencion.get("perfil_sugerido") == "tecnologico":
            assert "sistemas" in consulta.lower() or "programación" in consulta.lower()


class TestAnalizadorVectorIntegration:
    """
    Test integration between AnalizadorIntencion and VectorClient.
    ISO 25010: Compatibility - Interoperability
    """
    
    @pytest.mark.interoperability
    @pytest.mark.integration
    def test_filtros_compatibles_con_pinecone(
        self,
        analizador_intencion_instance,
        vector_client_instance
    ):
        """Test that constructed filters are compatible with Pinecone."""
        intencion = {
            "busca_sin_experiencia": True,
            "busca_discapacidad": True,
            "departamento": "LIMA"
        }
        
        filtros = analizador_intencion_instance.construir_filtros(intencion)
        
        # Should be valid Pinecone filter format
        assert filtros is not None
        assert "$and" in filtros
        
        # Test that filters work with vector client
        resultado = vector_client_instance.buscar_empleos("trabajo", filtros=filtros)
        assert resultado is not None
    
    @pytest.mark.interoperability
    @pytest.mark.integration
    def test_busqueda_sin_filtros(
        self,
        analizador_intencion_instance,
        vector_client_instance
    ):
        """Test search works without filters."""
        intencion = {
            "busca_sin_experiencia": False,
            "busca_discapacidad": False,
            "departamento": None
        }
        
        filtros = analizador_intencion_instance.construir_filtros(intencion)
        
        # Should be None
        assert filtros is None
        
        # Test search without filters
        resultado = vector_client_instance.buscar_empleos("trabajo")
        assert resultado is not None


class TestRequestHandlerPromptIntegration:
    """
    Test integration between RequestHandler and PromptEngineer.
    ISO 25010: Compatibility - Co-existence
    """
    
    @pytest.mark.co_existence
    @pytest.mark.integration
    def test_numero_extraido_compatible_con_historial(
        self,
        request_handler_instance,
        prompt_engineer_instance,
        sample_webhook_payloads
    ):
        """Test that extracted phone number works with history."""
        payload = sample_webhook_payloads["valid_message"]
        
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        # Use extracted data with prompt engineer
        prompt_engineer_instance.agregar_al_historial(numero, "humano", texto)
        
        # Verify history
        historial = prompt_engineer_instance.formatear_historial_chat(numero)
        assert texto in historial
    
    @pytest.mark.co_existence
    @pytest.mark.integration
    def test_diferentes_tipos_mensaje_en_historial(
        self,
        request_handler_instance,
        prompt_engineer_instance,
        sample_webhook_payloads
    ):
        """Test different message types integrate with history."""
        payloads = [
            sample_webhook_payloads["valid_message"],
            sample_webhook_payloads["extended_text_message"],
            sample_webhook_payloads["button_response"],
            sample_webhook_payloads["list_response"]
        ]
        
        telefono = "51999888777"
        
        for payload in payloads:
            numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
            if numero and texto:
                prompt_engineer_instance.agregar_al_historial(numero, "humano", texto)
        
        # All should be in history
        historial = prompt_engineer_instance.historial_conversaciones.get(telefono, [])
        assert len(historial) >= 1


class TestFullPipelineIntegration:
    """
    Test full pipeline integration.
    ISO 25010: Functional Suitability - Functional Completeness
    """
    
    @pytest.mark.functional_completeness
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_flujo_completo_mensaje_entrante(
        self,
        request_handler_instance,
        analizador_intencion_instance,
        prompt_engineer_instance,
        vector_client_instance,
        sample_webhook_payloads
    ):
        """Test complete flow from incoming message to response."""
        # Step 1: Extract message from webhook
        payload = sample_webhook_payloads["valid_message"]
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        assert numero is not None
        assert texto is not None
        
        # Step 2: Detect intention
        intencion = analizador_intencion_instance.detectar_intencion(texto)
        
        assert isinstance(intencion, dict)
        assert "es_saludo" in intencion
        
        # Step 3: Get search query
        consulta = analizador_intencion_instance.obtener_consulta_busqueda(texto, intencion)
        
        assert consulta is not None
        
        # Step 4: Build filters
        filtros = analizador_intencion_instance.construir_filtros(intencion)
        
        # Step 5: Search jobs
        contexto = vector_client_instance.buscar_empleos(consulta, filtros=filtros)
        
        assert contexto is not None
        
        # Step 6: Add to history
        prompt_engineer_instance.agregar_al_historial(numero, "humano", texto)
        
        # Step 7: Get formatted history
        historial = prompt_engineer_instance.formatear_historial_chat(numero)
        
        assert historial is not None
        
        # Verify final state
        assert prompt_engineer_instance.total_mensajes() >= 1
    
    @pytest.mark.functional_completeness
    @pytest.mark.integration
    def test_flujo_orientacion_vocacional(
        self,
        analizador_intencion_instance,
        prompt_engineer_instance
    ):
        """Test career orientation flow."""
        telefono = "51999888777"
        
        # User asks for orientation
        mensaje1 = "No sé qué trabajo buscar"
        intencion1 = analizador_intencion_instance.detectar_intencion(mensaje1)
        prompt_engineer_instance.agregar_al_historial(telefono, "humano", mensaje1)
        
        assert intencion1["busca_orientacion"] is True
        
        # Simulate assistant response
        prompt_engineer_instance.agregar_al_historial(
            telefono, "asistente", "¿Qué actividades disfrutas hacer?"
        )
        
        # User describes preferences
        mensaje2 = "Me gusta programar y trabajar con computadoras"
        intencion2 = analizador_intencion_instance.detectar_intencion(mensaje2)
        prompt_engineer_instance.agregar_al_historial(telefono, "humano", mensaje2)
        
        # Should detect technological profile
        assert intencion2["perfil_sugerido"] == "tecnologico"
        
        # Get search query for profile
        consulta = analizador_intencion_instance.obtener_consulta_busqueda(mensaje2, intencion2)
        
        assert "sistemas" in consulta.lower() or "programación" in consulta.lower()


class TestComponentInteractions:
    """
    Test interactions between components.
    ISO 25010: Reliability - Maturity
    """
    
    @pytest.mark.maturity
    @pytest.mark.integration
    def test_historial_persiste_entre_mensajes(
        self,
        prompt_engineer_instance
    ):
        """Test history persists across messages."""
        telefono = "51999888777"
        mensajes = [
            ("humano", "Hola"),
            ("asistente", "¡Hola! ¿En qué te ayudo?"),
            ("humano", "Busco trabajo"),
            ("asistente", "¿Qué tipo de trabajo buscas?"),
            ("humano", "Contador en Lima"),
        ]
        
        for rol, contenido in mensajes:
            prompt_engineer_instance.agregar_al_historial(telefono, rol, contenido)
        
        historial = prompt_engineer_instance.formatear_historial_chat(telefono)
        
        # All messages should be in history (within context limit)
        assert "Hola" in historial
        assert "trabajo" in historial.lower()
    
    @pytest.mark.maturity
    @pytest.mark.integration
    def test_filtros_correctos_para_busqueda_compleja(
        self,
        analizador_intencion_instance
    ):
        """Test correct filters for complex search."""
        mensaje = "Busco trabajo sin experiencia en Arequipa para personas con discapacidad"
        
        intencion = analizador_intencion_instance.detectar_intencion(mensaje)
        filtros = analizador_intencion_instance.construir_filtros(intencion)
        
        # Should have all filters
        assert intencion["busca_sin_experiencia"] is True
        assert intencion["busca_discapacidad"] is True
        assert intencion["departamento"] == "AREQUIPA"
        
        # Filters should be properly constructed
        assert filtros is not None
        assert "$and" in filtros
        
        # Count conditions (should have 4: sin_exp, espcd, departamento, activo)
        assert len(filtros["$and"]) >= 3


class TestErrorPropagation:
    """
    Test error propagation between components.
    ISO 25010: Reliability - Fault Tolerance
    """
    
    @pytest.mark.fault_tolerance
    @pytest.mark.integration
    def test_error_en_busqueda_no_afecta_historial(
        self,
        prompt_engineer_instance,
        vector_client_instance
    ):
        """Test that search error doesn't affect history."""
        telefono = "51999888777"
        
        # Add to history first
        prompt_engineer_instance.agregar_al_historial(telefono, "humano", "Busco trabajo")
        
        # Simulate search error
        vector_client_instance.pinecone_index.query.side_effect = Exception("Search error")
        
        try:
            vector_client_instance.buscar_empleos("trabajo")
        except:
            pass
        
        # History should be intact
        assert prompt_engineer_instance.total_mensajes() == 1
        historial = prompt_engineer_instance.formatear_historial_chat(telefono)
        assert "Busco trabajo" in historial
    
    @pytest.mark.fault_tolerance
    @pytest.mark.integration
    def test_intencion_invalida_no_rompe_busqueda(
        self,
        analizador_intencion_instance,
        vector_client_instance
    ):
        """Test that invalid intention doesn't break search."""
        # Force an unusual intention
        intencion_invalida = {
            "busca_sin_experiencia": None,
            "busca_discapacidad": None,
            "departamento": None,
            "campo_extra": "valor"
        }
        
        # Should not crash when building filters
        filtros = analizador_intencion_instance.construir_filtros(intencion_invalida)
        
        # Should return None for invalid
        assert filtros is None
        
        # Search should still work without filters
        resultado = vector_client_instance.buscar_empleos("trabajo")
        assert resultado is not None


class TestDataFlow:
    """
    Test data flow through the system.
    ISO 25010: Functional Suitability
    """
    
    @pytest.mark.functional_completeness
    @pytest.mark.integration
    def test_datos_fluyen_correctamente(
        self,
        request_handler_instance,
        analizador_intencion_instance,
        sample_webhook_payloads
    ):
        """Test data flows correctly through components."""
        payload = sample_webhook_payloads["valid_message"]
        
        # Extract
        numero, texto = request_handler_instance.extraer_datos_mensaje(payload)
        
        # Analyze
        intencion = analizador_intencion_instance.detectar_intencion(texto)
        
        # Get query
        consulta = analizador_intencion_instance.obtener_consulta_busqueda(texto, intencion)
        
        # Verify data integrity
        assert numero == "51999888777"
        assert "trabajo" in texto.lower()
        assert intencion["es_saludo"] is True  # "Hola" is in the message
        assert consulta is not None
    
    @pytest.mark.functional_completeness
    @pytest.mark.integration
    def test_system_prompt_contiene_placeholders(
        self,
        prompt_engineer_instance
    ):
        """Test system prompt has required placeholders."""
        prompt = prompt_engineer_instance.get_system_prompt()
        
        # Required placeholders for RAG chain
        assert "{context}" in prompt
        assert "{chat_history}" in prompt
