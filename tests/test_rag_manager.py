"""
Unit Tests for RAGManager
=========================
ISO 25010 Quality Characteristics:
- Functional Suitability (Correctness, Completeness, Appropriateness)
- Reliability (Fault Tolerance, Maturity)
- Performance Efficiency (Time Behaviour)

Tests RAG pipeline and message processing.
"""

import pytest
import time
from unittest.mock import Mock, AsyncMock, patch, MagicMock


class TestRAGManagerInit:
    """
    Test suite for RAGManager initialization.
    ISO 25010: Reliability - Availability
    """
    
    @pytest.mark.availability
    @pytest.mark.unit
    def test_estado_inicial(self):
        """Test initial state before initialization."""
        from rag_manager import RAGManager
        manager = RAGManager()
        
        assert manager.llm is None
        assert manager.rag_chain is None
        assert manager._initialized is False
        assert manager.esta_listo is False
    
    @pytest.mark.availability
    @pytest.mark.unit
    def test_esta_listo_con_componentes(self):
        """Test ready state with all components."""
        from rag_manager import RAGManager
        manager = RAGManager()
        manager.llm = Mock()
        manager.rag_chain = Mock()
        
        assert manager.esta_listo is True


class TestInicializarLLM:
    """
    Test suite for inicializar_llm method.
    ISO 25010: Portability - Installability
    """
    
    @pytest.mark.installability
    @pytest.mark.unit
    def test_inicializar_llm_exitoso(self):
        """Test successful LLM initialization."""
        from rag_manager import RAGManager
        manager = RAGManager()
        
        with patch('rag_manager.ChatGoogleGenerativeAI') as mock_llm:
            mock_llm.return_value = Mock()
            manager.inicializar_llm()
            
            assert manager.llm is not None
            mock_llm.assert_called_once()
    
    @pytest.mark.installability
    @pytest.mark.unit
    def test_inicializar_llm_error(self):
        """Test LLM initialization error handling."""
        from rag_manager import RAGManager
        manager = RAGManager()
        
        with patch('rag_manager.ChatGoogleGenerativeAI', side_effect=Exception("API Key Invalid")):
            with pytest.raises(Exception):
                manager.inicializar_llm()


class TestInicializarCadenaRAG:
    """
    Test suite for inicializar_cadena_rag method.
    ISO 25010: Functional Suitability - Functional Completeness
    """
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_inicializar_cadena_rag(self):
        """Test RAG chain initialization."""
        from rag_manager import RAGManager
        manager = RAGManager()
        manager.llm = Mock()
        
        with patch('rag_manager.ChatPromptTemplate') as mock_prompt, \
             patch('rag_manager.StrOutputParser') as mock_parser:
            mock_prompt.from_messages.return_value = Mock(__or__=Mock(return_value=Mock(__or__=Mock(return_value=Mock()))))
            mock_parser.return_value = Mock()
            manager.inicializar_cadena_rag()
            
            assert manager.rag_chain is not None


class TestProcesarMensaje:
    """
    Test suite for procesar_mensaje method.
    ISO 25010: Functional Suitability - Functional Correctness
    """
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_procesar_mensaje_simple(self):
        """Test processing simple message."""
        from rag_manager import RAGManager
        manager = RAGManager()
        manager.llm = Mock()
        manager.rag_chain = Mock()
        manager.rag_chain.invoke = Mock(return_value="¡Hola! Soy EmpleoBot.")
        manager._initialized = True
        
        with patch('rag_manager.vector_client') as mock_vector, \
             patch('rag_manager.prompt_engineer') as mock_prompt, \
             patch('rag_manager.analizador_intencion') as mock_analizador:
            
            mock_vector.buscar_empleos.return_value = "Contexto de empleos"
            mock_prompt.formatear_historial_chat.return_value = "Historial vacío"
            mock_analizador.detectar_intencion.return_value = {"es_saludo": True}
            mock_analizador.obtener_consulta_busqueda.return_value = "hola"
            mock_analizador.construir_filtros.return_value = None
            
            respuesta = await manager.procesar_mensaje("51999888777", "Hola")
            
            assert respuesta is not None
            assert len(respuesta) > 0
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_procesar_mensaje_busqueda_empleo(self):
        """Test processing job search message."""
        from rag_manager import RAGManager
        manager = RAGManager()
        manager.llm = Mock()
        manager.rag_chain = Mock()
        manager.rag_chain.invoke = Mock(return_value="Encontré estos trabajos...")
        manager._initialized = True
        
        with patch('rag_manager.vector_client') as mock_vector, \
             patch('rag_manager.prompt_engineer') as mock_prompt, \
             patch('rag_manager.analizador_intencion') as mock_analizador:
            
            mock_vector.buscar_empleos.return_value = "EMPLEO 1: Contador..."
            mock_prompt.formatear_historial_chat.return_value = ""
            mock_analizador.detectar_intencion.return_value = {
                "es_saludo": False,
                "busca_orientacion": False,
                "departamento": "LIMA"
            }
            mock_analizador.obtener_consulta_busqueda.return_value = "contador Lima"
            mock_analizador.construir_filtros.return_value = {"departamento": {"$eq": "LIMA"}}
            
            respuesta = await manager.procesar_mensaje("51999888777", "Busco trabajo de contador en Lima")
            
            assert respuesta is not None
            mock_vector.buscar_empleos.assert_called()
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_procesar_mensaje_reintento_sin_filtros(self):
        """Test retry without filters when no results found."""
        from rag_manager import RAGManager
        manager = RAGManager()
        manager.llm = Mock()
        manager.rag_chain = Mock()
        manager.rag_chain.invoke = Mock(return_value="No encontré resultados exactos...")
        manager._initialized = True
        
        with patch('rag_manager.vector_client') as mock_vector, \
             patch('rag_manager.prompt_engineer') as mock_prompt, \
             patch('rag_manager.analizador_intencion') as mock_analizador:
            
            # First call with filters returns no results
            mock_vector.buscar_empleos.side_effect = [
                "No se encontraron trabajos",
                "EMPLEO 1: Contador..."  # Second call without filters
            ]
            mock_prompt.formatear_historial_chat.return_value = ""
            mock_analizador.detectar_intencion.return_value = {
                "busca_sin_experiencia": True,
                "busca_orientacion": False
            }
            mock_analizador.obtener_consulta_busqueda.return_value = "trabajo"
            mock_analizador.construir_filtros.return_value = {"sin_experiencia": {"$eq": True}}
            
            respuesta = await manager.procesar_mensaje("51999888777", "Trabajo sin experiencia")
            
            assert respuesta is not None
            # Should have called buscar_empleos twice
            assert mock_vector.buscar_empleos.call_count == 2
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_procesar_mensaje_orientacion(self):
        """Test processing career orientation message."""
        from rag_manager import RAGManager
        manager = RAGManager()
        manager.llm = Mock()
        manager.rag_chain = Mock()
        manager.rag_chain.invoke = Mock(return_value="Te ayudo con orientación vocacional...")
        manager._initialized = True
        
        with patch('rag_manager.vector_client') as mock_vector, \
             patch('rag_manager.prompt_engineer') as mock_prompt, \
             patch('rag_manager.analizador_intencion') as mock_analizador:
            
            mock_vector.buscar_empleos.side_effect = [
                "No se encontraron",
                "EMPLEO 1: Asistente..."
            ]
            mock_prompt.formatear_historial_chat.return_value = ""
            mock_analizador.detectar_intencion.return_value = {
                "busca_orientacion": True,
                "es_saludo": False
            }
            mock_analizador.obtener_consulta_busqueda.return_value = "orientación"
            mock_analizador.construir_filtros.return_value = None
            
            respuesta = await manager.procesar_mensaje("51999888777", "No sé qué trabajo buscar")
            
            assert respuesta is not None


class TestProcesarMensajeHistorial:
    """
    Test suite for conversation history integration.
    ISO 25010: Functional Suitability - Functional Appropriateness
    """
    
    @pytest.mark.functional_appropriateness
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_agrega_mensaje_usuario_historial(self):
        """Test that user message is added to history."""
        from rag_manager import RAGManager
        manager = RAGManager()
        manager.llm = Mock()
        manager.rag_chain = Mock()
        manager.rag_chain.invoke = Mock(return_value="Respuesta")
        manager._initialized = True
        
        with patch('rag_manager.vector_client') as mock_vector, \
             patch('rag_manager.prompt_engineer') as mock_prompt, \
             patch('rag_manager.analizador_intencion') as mock_analizador:
            
            mock_vector.buscar_empleos.return_value = "Contexto"
            mock_prompt.formatear_historial_chat.return_value = ""
            mock_analizador.detectar_intencion.return_value = {}
            mock_analizador.obtener_consulta_busqueda.return_value = "test"
            mock_analizador.construir_filtros.return_value = None
            
            await manager.procesar_mensaje("51999888777", "Mensaje de prueba")
            
            # Verify history was updated
            mock_prompt.agregar_al_historial.assert_any_call("51999888777", "humano", "Mensaje de prueba")
    
    @pytest.mark.functional_appropriateness
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_agrega_respuesta_asistente_historial(self):
        """Test that assistant response is added to history."""
        from rag_manager import RAGManager
        manager = RAGManager()
        manager.llm = Mock()
        manager.rag_chain = Mock()
        manager.rag_chain.invoke = Mock(return_value="Respuesta del asistente")
        manager._initialized = True
        
        with patch('rag_manager.vector_client') as mock_vector, \
             patch('rag_manager.prompt_engineer') as mock_prompt, \
             patch('rag_manager.analizador_intencion') as mock_analizador:
            
            mock_vector.buscar_empleos.return_value = "Contexto"
            mock_prompt.formatear_historial_chat.return_value = ""
            mock_analizador.detectar_intencion.return_value = {}
            mock_analizador.obtener_consulta_busqueda.return_value = "test"
            mock_analizador.construir_filtros.return_value = None
            
            await manager.procesar_mensaje("51999888777", "Mensaje")
            
            # Verify assistant response was added
            mock_prompt.agregar_al_historial.assert_any_call(
                "51999888777", "asistente", "Respuesta del asistente"
            )


class TestBuscarEmpleos:
    """
    Test suite for buscar_empleos method (direct search).
    ISO 25010: Functional Suitability - Functional Correctness
    """
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_buscar_empleos_directo(self):
        """Test direct job search without LLM processing."""
        from rag_manager import RAGManager
        manager = RAGManager()
        
        with patch('rag_manager.vector_client') as mock_vector:
            mock_vector.buscar_empleos.return_value = "EMPLEO 1: Contador..."
            
            resultado = manager.buscar_empleos("contador Lima")
            
            assert resultado == "EMPLEO 1: Contador..."
            mock_vector.buscar_empleos.assert_called_once_with("contador Lima")


class TestFaultTolerance:
    """
    Test suite for fault tolerance.
    ISO 25010: Reliability - Fault Tolerance
    """
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_error_en_procesamiento(self):
        """Test error handling during message processing."""
        from rag_manager import RAGManager
        manager = RAGManager()
        manager.llm = Mock()
        manager.rag_chain = Mock()
        manager.rag_chain.invoke = Mock(side_effect=Exception("LLM Error"))
        manager._initialized = True
        
        with patch('rag_manager.vector_client') as mock_vector, \
             patch('rag_manager.prompt_engineer') as mock_prompt, \
             patch('rag_manager.analizador_intencion') as mock_analizador:
            
            mock_vector.buscar_empleos.return_value = "Contexto"
            mock_prompt.formatear_historial_chat.return_value = ""
            mock_analizador.detectar_intencion.return_value = {}
            mock_analizador.obtener_consulta_busqueda.return_value = "test"
            mock_analizador.construir_filtros.return_value = None
            
            respuesta = await manager.procesar_mensaje("51999888777", "Mensaje")
            
            # Should return error message
            assert "error" in respuesta.lower() or "ups" in respuesta.lower()
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_error_en_vector_search(self):
        """Test error handling during vector search."""
        from rag_manager import RAGManager
        manager = RAGManager()
        manager.llm = Mock()
        manager.rag_chain = Mock()
        manager.rag_chain.invoke = Mock(return_value="Respuesta sin contexto")
        manager._initialized = True
        
        with patch('rag_manager.vector_client') as mock_vector, \
             patch('rag_manager.prompt_engineer') as mock_prompt, \
             patch('rag_manager.analizador_intencion') as mock_analizador:
            
            mock_vector.buscar_empleos.side_effect = Exception("Pinecone Error")
            mock_prompt.formatear_historial_chat.return_value = ""
            mock_analizador.detectar_intencion.return_value = {}
            mock_analizador.obtener_consulta_busqueda.return_value = "test"
            mock_analizador.construir_filtros.return_value = None
            
            respuesta = await manager.procesar_mensaje("51999888777", "Mensaje")
            
            # Should handle error gracefully
            assert "error" in respuesta.lower() or "ups" in respuesta.lower()


class TestRendimientoRAGManager:
    """
    Test suite for performance.
    ISO 25010: Performance Efficiency - Time Behaviour
    """
    
    @pytest.mark.time_behaviour
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_rendimiento_procesamiento_mensaje(self):
        """Test message processing performance with mocks."""
        from rag_manager import RAGManager
        manager = RAGManager()
        manager.llm = Mock()
        manager.rag_chain = Mock()
        manager.rag_chain.invoke = Mock(return_value="Respuesta rápida")
        manager._initialized = True
        
        with patch('rag_manager.vector_client') as mock_vector, \
             patch('rag_manager.prompt_engineer') as mock_prompt, \
             patch('rag_manager.analizador_intencion') as mock_analizador:
            
            mock_vector.buscar_empleos.return_value = "Contexto"
            mock_prompt.formatear_historial_chat.return_value = ""
            mock_analizador.detectar_intencion.return_value = {}
            mock_analizador.obtener_consulta_busqueda.return_value = "test"
            mock_analizador.construir_filtros.return_value = None
            
            start_time = time.time()
            for i in range(10):
                await manager.procesar_mensaje(f"5199988877{i}", "Mensaje de prueba")
            elapsed_ms = (time.time() - start_time) * 1000 / 10
            
            # With mocks, should be very fast
            assert elapsed_ms < 50.0, f"Processing took {elapsed_ms:.2f}ms per message"


class TestCasosEspecialesRAGManager:
    """
    Test suite for edge cases.
    ISO 25010: Reliability - Maturity
    """
    
    @pytest.mark.maturity
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_mensaje_vacio(self):
        """Test handling of empty message."""
        from rag_manager import RAGManager
        manager = RAGManager()
        manager.llm = Mock()
        manager.rag_chain = Mock()
        manager.rag_chain.invoke = Mock(return_value="¿En qué puedo ayudarte?")
        manager._initialized = True
        
        with patch('rag_manager.vector_client') as mock_vector, \
             patch('rag_manager.prompt_engineer') as mock_prompt, \
             patch('rag_manager.analizador_intencion') as mock_analizador:
            
            mock_vector.buscar_empleos.return_value = "Contexto"
            mock_prompt.formatear_historial_chat.return_value = ""
            mock_analizador.detectar_intencion.return_value = {}
            mock_analizador.obtener_consulta_busqueda.return_value = ""
            mock_analizador.construir_filtros.return_value = None
            
            respuesta = await manager.procesar_mensaje("51999888777", "")
            
            assert respuesta is not None
    
    @pytest.mark.maturity
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_mensaje_muy_largo(self):
        """Test handling of very long message."""
        from rag_manager import RAGManager
        manager = RAGManager()
        manager.llm = Mock()
        manager.rag_chain = Mock()
        manager.rag_chain.invoke = Mock(return_value="Respuesta")
        manager._initialized = True
        
        mensaje_largo = "Busco trabajo " * 1000
        
        with patch('rag_manager.vector_client') as mock_vector, \
             patch('rag_manager.prompt_engineer') as mock_prompt, \
             patch('rag_manager.analizador_intencion') as mock_analizador:
            
            mock_vector.buscar_empleos.return_value = "Contexto"
            mock_prompt.formatear_historial_chat.return_value = ""
            mock_analizador.detectar_intencion.return_value = {}
            mock_analizador.obtener_consulta_busqueda.return_value = mensaje_largo
            mock_analizador.construir_filtros.return_value = None
            
            respuesta = await manager.procesar_mensaje("51999888777", mensaje_largo)
            
            assert respuesta is not None
    
    @pytest.mark.maturity
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_usuario_nuevo(self):
        """Test handling of new user (no history)."""
        from rag_manager import RAGManager
        manager = RAGManager()
        manager.llm = Mock()
        manager.rag_chain = Mock()
        manager.rag_chain.invoke = Mock(return_value="¡Bienvenido!")
        manager._initialized = True
        
        with patch('rag_manager.vector_client') as mock_vector, \
             patch('rag_manager.prompt_engineer') as mock_prompt, \
             patch('rag_manager.analizador_intencion') as mock_analizador:
            
            mock_vector.buscar_empleos.return_value = "Contexto"
            mock_prompt.formatear_historial_chat.return_value = "Primera interacción con este usuario."
            mock_analizador.detectar_intencion.return_value = {"es_saludo": True}
            mock_analizador.obtener_consulta_busqueda.return_value = "hola"
            mock_analizador.construir_filtros.return_value = None
            
            respuesta = await manager.procesar_mensaje("nuevo_usuario_123", "Hola")
            
            assert respuesta is not None


class TestIntegracionComponentes:
    """
    Test suite for component integration.
    ISO 25010: Compatibility - Co-existence
    """
    
    @pytest.mark.co_existence
    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_flujo_completo_busqueda(self):
        """Test complete search flow through all components."""
        from rag_manager import RAGManager
        manager = RAGManager()
        manager.llm = Mock()
        manager.rag_chain = Mock()
        manager.rag_chain.invoke = Mock(return_value="Encontré estos trabajos para ti...")
        manager._initialized = True
        
        with patch('rag_manager.vector_client') as mock_vector, \
             patch('rag_manager.prompt_engineer') as mock_prompt, \
             patch('rag_manager.analizador_intencion') as mock_analizador:
            
            mock_vector.buscar_empleos.return_value = "EMPLEO 1: Contador Junior..."
            mock_prompt.formatear_historial_chat.return_value = ""
            mock_analizador.detectar_intencion.return_value = {
                "es_saludo": False,
                "busca_sin_experiencia": True,
                "departamento": "LIMA"
            }
            mock_analizador.obtener_consulta_busqueda.return_value = "contador sin experiencia Lima"
            mock_analizador.construir_filtros.return_value = {
                "$and": [
                    {"sin_experiencia": {"$eq": True}},
                    {"departamento": {"$eq": "LIMA"}}
                ]
            }
            
            respuesta = await manager.procesar_mensaje(
                "51999888777", 
                "Busco trabajo de contador sin experiencia en Lima"
            )
            
            # Verify all components were called
            mock_analizador.detectar_intencion.assert_called_once()
            mock_analizador.obtener_consulta_busqueda.assert_called_once()
            mock_analizador.construir_filtros.assert_called_once()
            mock_vector.buscar_empleos.assert_called()
            mock_prompt.formatear_historial_chat.assert_called_once()
            assert mock_prompt.agregar_al_historial.call_count == 2  # User + Assistant
