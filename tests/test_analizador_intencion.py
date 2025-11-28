"""
Unit Tests for AnalizadorIntencion
==================================
ISO 25010 Quality Characteristics:
- Functional Suitability (Completeness, Correctness, Appropriateness)
- Performance Efficiency (Time Behaviour)
- Reliability (Maturity)

Tests intent detection for job search queries in Spanish.
"""

import pytest
import time
from typing import Dict


class TestDetectarIntencion:
    """
    Test suite for detectar_intencion method.
    ISO 25010: Functional Suitability - Functional Correctness
    """
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_detectar_saludo_simple(self, analizador_intencion_instance):
        """Test detection of simple greeting."""
        resultado = analizador_intencion_instance.detectar_intencion("Hola")
        assert resultado["es_saludo"] is True
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_detectar_saludo_formal(self, analizador_intencion_instance):
        """Test detection of formal greeting."""
        resultado = analizador_intencion_instance.detectar_intencion("Buenos días")
        assert resultado["es_saludo"] is True
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    @pytest.mark.parametrize("saludo", [
        "hola",
        "buenos días",
        "buenas tardes", 
        "buenas noches",
        "hey",
        "hi",
        "qué tal",
        "como estas"
    ])
    def test_detectar_todos_los_saludos(self, analizador_intencion_instance, saludo):
        """Test detection of all supported greetings."""
        resultado = analizador_intencion_instance.detectar_intencion(saludo)
        assert resultado["es_saludo"] is True, f"Failed to detect greeting: {saludo}"
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_no_detectar_saludo_en_busqueda(self, analizador_intencion_instance):
        """Test that job search is not detected as greeting."""
        resultado = analizador_intencion_instance.detectar_intencion("Busco trabajo de contador")
        assert resultado["es_saludo"] is False
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_detectar_sin_experiencia(self, analizador_intencion_instance):
        """Test detection of 'no experience required' intent."""
        resultado = analizador_intencion_instance.detectar_intencion("Busco empleo sin experiencia")
        assert resultado["busca_sin_experiencia"] is True
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    @pytest.mark.parametrize("mensaje", [
        "trabajo sin experiencia",
        "primer empleo",
        "recién egresado",
        "busco practicas",
        "practicante"
    ])
    def test_detectar_sin_experiencia_variantes(self, analizador_intencion_instance, mensaje):
        """Test detection of various 'no experience' expressions."""
        resultado = analizador_intencion_instance.detectar_intencion(mensaje)
        assert resultado["busca_sin_experiencia"] is True, f"Failed for: {mensaje}"
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_detectar_discapacidad(self, analizador_intencion_instance):
        """Test detection of disability-related intent."""
        resultado = analizador_intencion_instance.detectar_intencion("Trabajo para personas con discapacidad")
        assert resultado["busca_discapacidad"] is True
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    @pytest.mark.parametrize("mensaje", [
        "empleo para discapacitados",
        "trabajo para pcd",
        "empleo inclusivo",
        "trabajo con inclusión"
    ])
    def test_detectar_discapacidad_variantes(self, analizador_intencion_instance, mensaje):
        """Test detection of various disability-related expressions."""
        resultado = analizador_intencion_instance.detectar_intencion(mensaje)
        assert resultado["busca_discapacidad"] is True, f"Failed for: {mensaje}"
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_detectar_orientacion_vocacional(self, analizador_intencion_instance):
        """Test detection of career orientation intent."""
        resultado = analizador_intencion_instance.detectar_intencion("No sé qué trabajo me conviene")
        assert resultado["busca_orientacion"] is True
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    @pytest.mark.parametrize("mensaje", [
        "no sé qué buscar",
        "orientación vocacional",
        "ayúdame a elegir carrera",
        "qué me recomiendas",
        "para mi perfil",
        "qué carrera estudiar",
        "en qué puedo trabajar",
        "primer trabajo"
    ])
    def test_detectar_orientacion_variantes(self, analizador_intencion_instance, mensaje):
        """Test detection of various career orientation expressions."""
        resultado = analizador_intencion_instance.detectar_intencion(mensaje)
        assert resultado["busca_orientacion"] is True, f"Failed for: {mensaje}"


class TestDetectarPerfiles:
    """
    Test suite for profile detection.
    ISO 25010: Functional Suitability - Functional Completeness
    """
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_detectar_perfil_comunicativo(self, analizador_intencion_instance):
        """Test detection of communicative profile."""
        resultado = analizador_intencion_instance.detectar_intencion("Me gusta hablar con personas")
        assert resultado["perfil_sugerido"] == "comunicativo"
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_detectar_perfil_analitico(self, analizador_intencion_instance):
        """Test detection of analytical profile."""
        resultado = analizador_intencion_instance.detectar_intencion("Soy bueno con números y análisis")
        assert resultado["perfil_sugerido"] == "analitico"
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_detectar_perfil_creativo(self, analizador_intencion_instance):
        """Test detection of creative profile."""
        resultado = analizador_intencion_instance.detectar_intencion("Me gusta diseñar y crear")
        assert resultado["perfil_sugerido"] == "creativo"
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_detectar_perfil_tecnico(self, analizador_intencion_instance):
        """Test detection of technical profile."""
        resultado = analizador_intencion_instance.detectar_intencion("Me gusta arreglar máquinas")
        assert resultado["perfil_sugerido"] == "tecnico"
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_detectar_perfil_servicio(self, analizador_intencion_instance):
        """Test detection of service profile."""
        resultado = analizador_intencion_instance.detectar_intencion("Me gusta ayudar y cuidar a otros")
        assert resultado["perfil_sugerido"] == "servicio"
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_detectar_perfil_tecnologico(self, analizador_intencion_instance):
        """Test detection of technological profile."""
        resultado = analizador_intencion_instance.detectar_intencion("Me interesa programar y sistemas")
        assert resultado["perfil_sugerido"] == "tecnologico"
    
    @pytest.mark.functional_completeness
    @pytest.mark.unit
    def test_sin_perfil_detectado(self, analizador_intencion_instance):
        """Test when no profile is detected."""
        resultado = analizador_intencion_instance.detectar_intencion("Busco trabajo")
        assert resultado["perfil_sugerido"] is None


class TestDetectarDepartamentos:
    """
    Test suite for department/location detection.
    ISO 25010: Functional Suitability - Functional Correctness
    """
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_detectar_lima(self, analizador_intencion_instance):
        """Test detection of Lima department."""
        resultado = analizador_intencion_instance.detectar_intencion("Trabajo en Lima")
        assert resultado["departamento"] == "LIMA"
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_detectar_arequipa(self, analizador_intencion_instance):
        """Test detection of Arequipa department."""
        resultado = analizador_intencion_instance.detectar_intencion("Empleo en Arequipa")
        assert resultado["departamento"] == "AREQUIPA"
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_detectar_trujillo_como_la_libertad(self, analizador_intencion_instance):
        """Test detection of Trujillo maps to La Libertad."""
        resultado = analizador_intencion_instance.detectar_intencion("Trabajo en Trujillo")
        assert resultado["departamento"] == "LA LIBERTAD"
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_detectar_chiclayo_como_lambayeque(self, analizador_intencion_instance):
        """Test detection of Chiclayo maps to Lambayeque."""
        resultado = analizador_intencion_instance.detectar_intencion("Empleo en Chiclayo")
        assert resultado["departamento"] == "LAMBAYEQUE"
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_detectar_huancayo_como_junin(self, analizador_intencion_instance):
        """Test detection of Huancayo maps to Junín."""
        resultado = analizador_intencion_instance.detectar_intencion("Trabajo en Huancayo")
        assert resultado["departamento"] == "JUNIN"
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    @pytest.mark.parametrize("ciudad,departamento", [
        ("cusco", "CUSCO"),
        ("piura", "PIURA"),
        ("ica", "ICA"),
        ("callao", "CALLAO"),
        ("tacna", "TACNA"),
        ("puno", "PUNO"),
        ("iquitos", "LORETO"),
        ("cajamarca", "CAJAMARCA"),
    ])
    def test_detectar_multiples_departamentos(self, analizador_intencion_instance, ciudad, departamento):
        """Test detection of multiple departments."""
        resultado = analizador_intencion_instance.detectar_intencion(f"Trabajo en {ciudad}")
        assert resultado["departamento"] == departamento, f"Failed for {ciudad}"
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_sin_departamento_detectado(self, analizador_intencion_instance):
        """Test when no department is detected."""
        resultado = analizador_intencion_instance.detectar_intencion("Busco trabajo de contador")
        assert resultado["departamento"] is None


class TestObtenerConsultaBusqueda:
    """
    Test suite for search query optimization.
    ISO 25010: Functional Suitability - Functional Appropriateness
    """
    
    @pytest.mark.functional_appropriateness
    @pytest.mark.unit
    def test_consulta_con_perfil_comunicativo(self, analizador_intencion_instance):
        """Test search query for communicative profile."""
        intencion = {"perfil_sugerido": "comunicativo"}
        resultado = analizador_intencion_instance.obtener_consulta_busqueda("test", intencion)
        assert "ventas" in resultado.lower() or "cliente" in resultado.lower()
    
    @pytest.mark.functional_appropriateness
    @pytest.mark.unit
    def test_consulta_con_perfil_analitico(self, analizador_intencion_instance):
        """Test search query for analytical profile."""
        intencion = {"perfil_sugerido": "analitico"}
        resultado = analizador_intencion_instance.obtener_consulta_busqueda("test", intencion)
        assert "contabilidad" in resultado.lower() or "finanzas" in resultado.lower()
    
    @pytest.mark.functional_appropriateness
    @pytest.mark.unit
    def test_consulta_sin_perfil(self, analizador_intencion_instance):
        """Test search query without profile returns original message."""
        mensaje = "Busco trabajo de programador"
        intencion = {"perfil_sugerido": None}
        resultado = analizador_intencion_instance.obtener_consulta_busqueda(mensaje, intencion)
        assert resultado == mensaje


class TestConstruirFiltros:
    """
    Test suite for Pinecone filter construction.
    ISO 25010: Functional Suitability - Functional Correctness
    """
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_filtro_sin_experiencia(self, analizador_intencion_instance):
        """Test filter construction for no experience."""
        intencion = {
            "busca_sin_experiencia": True,
            "busca_discapacidad": False,
            "departamento": None
        }
        filtros = analizador_intencion_instance.construir_filtros(intencion)
        assert filtros is not None
        # Should contain sin_experiencia condition
        assert "$and" in filtros or "sin_experiencia" in str(filtros)
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_filtro_discapacidad(self, analizador_intencion_instance):
        """Test filter construction for disability."""
        intencion = {
            "busca_sin_experiencia": False,
            "busca_discapacidad": True,
            "departamento": None
        }
        filtros = analizador_intencion_instance.construir_filtros(intencion)
        assert filtros is not None
        assert "espcd" in str(filtros)
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_filtro_departamento(self, analizador_intencion_instance):
        """Test filter construction for department."""
        intencion = {
            "busca_sin_experiencia": False,
            "busca_discapacidad": False,
            "departamento": "LIMA"
        }
        filtros = analizador_intencion_instance.construir_filtros(intencion)
        assert filtros is not None
        assert "LIMA" in str(filtros)
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_filtro_combinado(self, analizador_intencion_instance):
        """Test combined filter construction."""
        intencion = {
            "busca_sin_experiencia": True,
            "busca_discapacidad": True,
            "departamento": "AREQUIPA"
        }
        filtros = analizador_intencion_instance.construir_filtros(intencion)
        assert filtros is not None
        assert "$and" in filtros
        # Should have multiple conditions
        assert len(filtros["$and"]) >= 3
    
    @pytest.mark.functional_correctness
    @pytest.mark.unit
    def test_sin_filtros(self, analizador_intencion_instance):
        """Test no filter when no conditions."""
        intencion = {
            "busca_sin_experiencia": False,
            "busca_discapacidad": False,
            "departamento": None
        }
        filtros = analizador_intencion_instance.construir_filtros(intencion)
        assert filtros is None


class TestRendimientoAnalizador:
    """
    Test suite for performance.
    ISO 25010: Performance Efficiency - Time Behaviour
    """
    
    @pytest.mark.time_behaviour
    @pytest.mark.unit
    def test_rendimiento_deteccion_intencion(self, analizador_intencion_instance, performance_thresholds):
        """Test intent detection completes within threshold."""
        mensaje = "Hola, busco trabajo sin experiencia en Lima para personas con discapacidad"
        
        start_time = time.time()
        for _ in range(100):  # Run 100 times for accuracy
            analizador_intencion_instance.detectar_intencion(mensaje)
        elapsed_ms = (time.time() - start_time) * 1000 / 100  # Average per call
        
        assert elapsed_ms < performance_thresholds["intent_detection_ms"], \
            f"Intent detection took {elapsed_ms:.2f}ms, threshold is {performance_thresholds['intent_detection_ms']}ms"
    
    @pytest.mark.time_behaviour
    @pytest.mark.unit
    def test_rendimiento_construccion_filtros(self, analizador_intencion_instance, performance_thresholds):
        """Test filter construction completes within threshold."""
        intencion = {
            "busca_sin_experiencia": True,
            "busca_discapacidad": True,
            "departamento": "LIMA"
        }
        
        start_time = time.time()
        for _ in range(100):
            analizador_intencion_instance.construir_filtros(intencion)
        elapsed_ms = (time.time() - start_time) * 1000 / 100
        
        assert elapsed_ms < 5.0, f"Filter construction took {elapsed_ms:.2f}ms"


class TestCasosEspeciales:
    """
    Test suite for edge cases and special scenarios.
    ISO 25010: Reliability - Maturity
    """
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_mensaje_vacio(self, analizador_intencion_instance):
        """Test handling of empty message."""
        resultado = analizador_intencion_instance.detectar_intencion("")
        assert isinstance(resultado, dict)
        assert resultado["es_saludo"] is False
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_mensaje_solo_espacios(self, analizador_intencion_instance):
        """Test handling of whitespace-only message."""
        resultado = analizador_intencion_instance.detectar_intencion("   ")
        assert isinstance(resultado, dict)
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_mensaje_con_emojis(self, analizador_intencion_instance):
        """Test handling of message with emojis."""
        resultado = analizador_intencion_instance.detectar_intencion("Hola 👋 busco trabajo 💼")
        assert resultado["es_saludo"] is True
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_mensaje_mayusculas(self, analizador_intencion_instance):
        """Test case-insensitive detection."""
        resultado = analizador_intencion_instance.detectar_intencion("HOLA BUSCO TRABAJO EN LIMA")
        assert resultado["es_saludo"] is True
        assert resultado["departamento"] == "LIMA"
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_mensaje_mixto(self, analizador_intencion_instance):
        """Test detection of multiple intents in single message."""
        resultado = analizador_intencion_instance.detectar_intencion(
            "Hola, busco trabajo sin experiencia en Lima para personas con discapacidad"
        )
        assert resultado["es_saludo"] is True
        assert resultado["busca_sin_experiencia"] is True
        assert resultado["busca_discapacidad"] is True
        assert resultado["departamento"] == "LIMA"
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_caracteres_especiales(self, analizador_intencion_instance):
        """Test handling of special characters."""
        resultado = analizador_intencion_instance.detectar_intencion("Busco trabajo!!! ¿En Lima?")
        assert resultado["departamento"] == "LIMA"
    
    @pytest.mark.maturity
    @pytest.mark.unit
    def test_mensaje_muy_largo(self, analizador_intencion_instance):
        """Test handling of very long message."""
        mensaje_largo = "Hola " + "busco trabajo " * 100 + "en Lima"
        resultado = analizador_intencion_instance.detectar_intencion(mensaje_largo)
        assert resultado["es_saludo"] is True
        assert resultado["departamento"] == "LIMA"
