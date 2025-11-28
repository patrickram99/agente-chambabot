"""
Unit Tests for VectorClient
============================
ISO 25010 Quality Characteristics:
- Functional Suitability (Correctness, Completeness)
- Performance Efficiency (Time Behaviour)
- Reliability (Fault Tolerance, Availability)

Tests vector search and embedding generation with mocked dependencies.
"""

import pytest
import time
from unittest.mock import Mock, patch, MagicMock


class TestVectorClientInit:
    """
    Test suite for VectorClient initialization.
    ISO 25010: Reliability - Availability
    """
    
    @pytest.mark.availability
    @pytest.mark.unit
    def test_estado_inicial(self):
        """Test initial state before initialization."""
        from vector_client import VectorClient
        client = VectorClient()
        
        assert client.embedding_model is None
        assert client.pinecone_index is None
        assert client._initialized is False
        assert client.esta_listo is False
    
    @pytest.mark.availability
    @pytest.mark.unit
    def test_esta_listo_despues_inicializacion(self, vector_client_instance):
        """Test ready state after initialization."""
        assert vector_client_instance.esta_listo is True
        assert vector_client_instance._initialized is True


class TestObtenerEmbedding:
    """
    Test suite for obtener_embedding method.
    ISO 25010: Functional Suitability - Functional Correctness
    """
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_obtener_embedding_texto_simple(self, vector_client_instance):
        """Test embedding generation for simple text."""
        texto = "Busco trabajo de contador"
        
        embedding = vector_client_instance.obtener_embedding(texto)
        
        assert embedding is not None
        assert len(embedding) == 768  # Expected dimension
        assert all(isinstance(v, (int, float)) for v in embedding)
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_obtener_embedding_texto_largo(self, vector_client_instance):
        """Test embedding generation for long text."""
        texto = "Busco trabajo " * 100
        
        embedding = vector_client_instance.obtener_embedding(texto)
        
        assert embedding is not None
        assert len(embedding) == 768
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_obtener_embedding_texto_vacio(self, vector_client_instance):
        """Test embedding generation for empty text."""
        embedding = vector_client_instance.obtener_embedding("")
        
        assert embedding is not None
        assert len(embedding) == 768


class TestBuscarEmpleos:
    """
    Test suite for buscar_empleos method.
    ISO 25010: Functional Suitability - Functional Completeness
    """
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_buscar_empleos_resultados_encontrados(self, vector_client_instance):
        """Test job search with results."""
        resultado = vector_client_instance.buscar_empleos("contador Lima")
        
        assert resultado is not None
        assert "Contador Junior" in resultado or "EMPLEO" in resultado
        assert "LIMA" in resultado
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_buscar_empleos_formato_resultado(self, vector_client_instance):
        """Test job search result format."""
        resultado = vector_client_instance.buscar_empleos("contador")
        
        # Should contain structured information
        assert "Puesto:" in resultado or "puesto" in resultado.lower()
        assert "Ubicación:" in resultado or "ubicacion" in resultado.lower()
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_buscar_empleos_sin_resultados(self, vector_client_instance, mock_pinecone_index):
        """Test job search with no results."""
        # Mock empty results
        mock_pinecone_index.query.return_value = Mock(matches=[])
        
        resultado = vector_client_instance.buscar_empleos("trabajo imposible xyz123")
        
        assert "No se encontraron" in resultado
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_buscar_empleos_con_filtros(self, vector_client_instance):
        """Test job search with filters."""
        filtros = {"$and": [{"sin_experiencia": {"$eq": True}}]}
        
        resultado = vector_client_instance.buscar_empleos("trabajo", filtros=filtros)
        
        assert resultado is not None
        # Verify query was called with filters
        vector_client_instance.pinecone_index.query.assert_called()
        call_kwargs = vector_client_instance.pinecone_index.query.call_args[1]
        assert "filter" in call_kwargs
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_buscar_empleos_top_k_custom(self, vector_client_instance):
        """Test job search with custom top_k."""
        resultado = vector_client_instance.buscar_empleos("trabajo", top_k=10)
        
        assert resultado is not None
        # Verify query was called with correct top_k
        call_kwargs = vector_client_instance.pinecone_index.query.call_args[1]
        assert call_kwargs["top_k"] == 10


class TestObtenerEstadisticas:
    """
    Test suite for obtener_estadisticas method.
    ISO 25010: Functional Suitability - Functional Appropriateness
    """
    
    @pytest.mark.functional_appropriateness
    @pytest.mark.unit
    def test_obtener_estadisticas_exitoso(self, vector_client_instance):
        """Test statistics retrieval."""
        stats = vector_client_instance.obtener_estadisticas()
        
        assert stats is not None
        assert "total_vectores" in stats
        assert "dimension" in stats
        assert stats["total_vectores"] == 1000
        assert stats["dimension"] == 768
    
    @pytest.mark.functional_appropriateness
    @pytest.mark.unit
    def test_obtener_estadisticas_sin_inicializar(self):
        """Test statistics retrieval before initialization."""
        from vector_client import VectorClient
        client = VectorClient()
        
        stats = client.obtener_estadisticas()
        
        assert stats is None
    
    @pytest.mark.functional_appropriateness
    @pytest.mark.unit
    def test_obtener_estadisticas_error(self, vector_client_instance):
        """Test statistics retrieval with error."""
        vector_client_instance.pinecone_index.describe_index_stats.side_effect = Exception("API Error")
        
        stats = vector_client_instance.obtener_estadisticas()
        
        assert stats is None


class TestBuscarEmpleosMetadata:
    """
    Test suite for metadata handling in search results.
    ISO 25010: Functional Suitability - Functional Correctness
    """
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_metadata_sin_experiencia(self, vector_client_instance, mock_pinecone_index):
        """Test handling of sin_experiencia metadata."""
        # First result has sin_experiencia=True
        resultado = vector_client_instance.buscar_empleos("trabajo")
        
        assert "No requiere experiencia" in resultado
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_metadata_discapacidad(self, vector_client_instance):
        """Test handling of espcd (disability) metadata."""
        resultado = vector_client_instance.buscar_empleos("trabajo")
        
        # Second result has espcd=True
        assert "Apto para personas con discapacidad" in resultado or "✓" in resultado
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_metadata_ubicacion_completa(self, vector_client_instance):
        """Test handling of location metadata."""
        resultado = vector_client_instance.buscar_empleos("trabajo")
        
        assert "Miraflores" in resultado or "San Isidro" in resultado
        assert "LIMA" in resultado


class TestFaultTolerance:
    """
    Test suite for fault tolerance.
    ISO 25010: Reliability - Fault Tolerance
    """
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    def test_error_embedding_api(self, vector_client_instance):
        """Test handling of embedding API error."""
        vector_client_instance.embedding_model.get_embeddings.side_effect = Exception("API Error")
        
        resultado = vector_client_instance.buscar_empleos("trabajo")
        
        assert "Error" in resultado
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    def test_error_pinecone_query(self, vector_client_instance):
        """Test handling of Pinecone query error."""
        vector_client_instance.pinecone_index.query.side_effect = Exception("Pinecone Error")
        
        resultado = vector_client_instance.buscar_empleos("trabajo")
        
        assert "Error" in resultado
    
    @pytest.mark.fault_tolerance
    @pytest.mark.unit
    def test_metadata_incompleta(self, vector_client_instance, mock_pinecone_index):
        """Test handling of incomplete metadata."""
        mock_pinecone_index.query.return_value = Mock(
            matches=[
                Mock(
                    score=0.9,
                    metadata={
                        "titulo": "Trabajo Test",
                        # Missing many fields
                    }
                )
            ]
        )
        
        resultado = vector_client_instance.buscar_empleos("trabajo")
        
        # Should not crash, should show available info
        assert "Trabajo Test" in resultado or "EMPLEO" in resultado


class TestRendimientoVectorClient:
    """
    Test suite for performance.
    ISO 25010: Performance Efficiency - Time Behaviour
    """
    
    @pytest.mark.time_behaviour
    @pytest.mark.unit
    def test_rendimiento_embedding(self, vector_client_instance, performance_thresholds):
        """Test embedding generation performance."""
        texto = "Busco trabajo de contador en Lima"
        
        start_time = time.time()
        for _ in range(10):
            vector_client_instance.obtener_embedding(texto)
        elapsed_ms = (time.time() - start_time) * 1000 / 10
        
        # With mock, should be nearly instant
        assert elapsed_ms < 10.0, f"Embedding took {elapsed_ms:.2f}ms"
    
    @pytest.mark.time_behaviour
    @pytest.mark.unit
    def test_rendimiento_busqueda(self, vector_client_instance, performance_thresholds):
        """Test search performance."""
        consulta = "trabajo contador Lima sin experiencia"
        
        start_time = time.time()
        for _ in range(10):
            vector_client_instance.buscar_empleos(consulta)
        elapsed_ms = (time.time() - start_time) * 1000 / 10
        
        # With mock, should be nearly instant
        assert elapsed_ms < 50.0, f"Search took {elapsed_ms:.2f}ms"


class TestCasosEspecialesVectorClient:
    """
    Test suite for edge cases.
    ISO 25010: Reliability - Maturity
    """
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_consulta_con_caracteres_especiales(self, vector_client_instance):
        """Test search with special characters."""
        consulta = "trabajo contador!!! ¿en Lima? @empresa #empleo"
        
        resultado = vector_client_instance.buscar_empleos(consulta)
        
        assert resultado is not None
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_consulta_con_emojis(self, vector_client_instance):
        """Test search with emojis."""
        consulta = "busco trabajo 💼 en Lima 🇵🇪"
        
        resultado = vector_client_instance.buscar_empleos(consulta)
        
        assert resultado is not None
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_consulta_muy_larga(self, vector_client_instance):
        """Test search with very long query."""
        consulta = "trabajo " * 500
        
        resultado = vector_client_instance.buscar_empleos(consulta)
        
        assert resultado is not None
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_multiples_busquedas_consecutivas(self, vector_client_instance):
        """Test multiple consecutive searches."""
        consultas = [
            "contador Lima",
            "vendedor Arequipa",
            "programador remoto",
            "enfermera Cusco",
            "ingeniero Trujillo"
        ]
        
        for consulta in consultas:
            resultado = vector_client_instance.buscar_empleos(consulta)
            assert resultado is not None


class TestInicializacion:
    """
    Test suite for initialization methods.
    ISO 25010: Portability - Installability
    """
    
    @pytest.mark.installability
    @pytest.mark.unit
    def test_inicializacion_doble(self, vector_client_instance):
        """Test that double initialization is handled."""
        # First initialization is already done in fixture
        original_model = vector_client_instance.embedding_model
        
        # Call initialize again
        vector_client_instance.inicializar()
        
        # Should not change (guarded by _initialized flag)
        assert vector_client_instance.embedding_model is original_model
    
    @pytest.mark.installability
    @pytest.mark.unit
    def test_inicializar_vertex_ai_error(self):
        """Test handling of Vertex AI initialization error."""
        from vector_client import VectorClient
        client = VectorClient()
        
        with patch('vertexai.init', side_effect=Exception("Auth Error")):
            with pytest.raises(Exception):
                client.inicializar_vertex_ai()
    
    @pytest.mark.installability
    @pytest.mark.unit
    def test_inicializar_pinecone_error(self):
        """Test handling of Pinecone initialization error."""
        from vector_client import VectorClient
        client = VectorClient()
        
        with patch('pinecone.Pinecone', side_effect=Exception("Connection Error")):
            with pytest.raises(Exception):
                client.inicializar_pinecone()
