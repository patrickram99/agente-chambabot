"""
Performance Tests for EmpleoBot
===============================
ISO 25010 Quality Characteristics:
- Performance Efficiency (Time Behaviour, Resource Utilization, Capacity)

Tests performance aspects of the application.
"""

import pytest
import time
import asyncio
from unittest.mock import Mock, AsyncMock, patch
from concurrent.futures import ThreadPoolExecutor


class TestTimeBehaviour:
    """
    Test suite for time behaviour.
    ISO 25010: Performance Efficiency - Time Behaviour
    """
    
    @pytest.mark.time_behaviour
    @pytest.mark.performance
    def test_intent_detection_time(self, analizador_intencion_instance, performance_thresholds):
        """Test intent detection completes within threshold."""
        mensajes = [
            "Hola, busco trabajo",
            "Trabajo de contador en Lima sin experiencia",
            "No sé qué carrera elegir, necesito orientación vocacional",
            "Empleos para personas con discapacidad en Arequipa",
            "Me gusta programar y trabajar con tecnología"
        ]
        
        tiempos = []
        for mensaje in mensajes:
            start = time.perf_counter()
            for _ in range(100):
                analizador_intencion_instance.detectar_intencion(mensaje)
            elapsed = (time.perf_counter() - start) * 1000 / 100
            tiempos.append(elapsed)
        
        promedio = sum(tiempos) / len(tiempos)
        maximo = max(tiempos)
        
        assert promedio < performance_thresholds["intent_detection_ms"], \
            f"Average intent detection: {promedio:.2f}ms (threshold: {performance_thresholds['intent_detection_ms']}ms)"
        assert maximo < performance_thresholds["intent_detection_ms"] * 2, \
            f"Max intent detection: {maximo:.2f}ms"
    
    @pytest.mark.time_behaviour
    @pytest.mark.performance
    def test_message_extraction_time(self, request_handler_instance, sample_webhook_payloads, performance_thresholds):
        """Test message extraction completes within threshold."""
        payload = sample_webhook_payloads["valid_message"]
        
        start = time.perf_counter()
        for _ in range(1000):
            request_handler_instance.extraer_datos_mensaje(payload)
        elapsed = (time.perf_counter() - start) * 1000 / 1000
        
        assert elapsed < performance_thresholds["message_extraction_ms"], \
            f"Message extraction: {elapsed:.2f}ms (threshold: {performance_thresholds['message_extraction_ms']}ms)"
    
    @pytest.mark.time_behaviour
    @pytest.mark.performance
    def test_history_formatting_time(self, prompt_engineer_instance, performance_thresholds):
        """Test history formatting completes within threshold."""
        telefono = "51999888777"
        
        # Add substantial history
        for i in range(20):
            prompt_engineer_instance.agregar_al_historial(
                telefono, "humano", f"Mensaje largo de prueba número {i} " * 5
            )
            prompt_engineer_instance.agregar_al_historial(
                telefono, "asistente", f"Respuesta del asistente número {i} " * 5
            )
        
        start = time.perf_counter()
        for _ in range(100):
            prompt_engineer_instance.formatear_historial_chat(telefono)
        elapsed = (time.perf_counter() - start) * 1000 / 100
        
        assert elapsed < performance_thresholds["prompt_formatting_ms"], \
            f"History formatting: {elapsed:.2f}ms (threshold: {performance_thresholds['prompt_formatting_ms']}ms)"
    
    @pytest.mark.time_behaviour
    @pytest.mark.performance
    def test_filter_construction_time(self, analizador_intencion_instance):
        """Test filter construction time."""
        intencion = {
            "busca_sin_experiencia": True,
            "busca_discapacidad": True,
            "departamento": "LIMA"
        }
        
        start = time.perf_counter()
        for _ in range(1000):
            analizador_intencion_instance.construir_filtros(intencion)
        elapsed = (time.perf_counter() - start) * 1000 / 1000
        
        assert elapsed < 1.0, f"Filter construction: {elapsed:.2f}ms (should be < 1ms)"


class TestResourceUtilization:
    """
    Test suite for resource utilization.
    ISO 25010: Performance Efficiency - Resource Utilization
    """
    
    @pytest.mark.resource_utilization
    @pytest.mark.performance
    def test_memory_usage_history_limit(self, prompt_engineer_instance):
        """Test memory usage is limited by history constraints."""
        max_historial = prompt_engineer_instance.max_historial_por_usuario
        telefono = "51999888777"
        
        # Add many more messages than the limit
        mensaje_largo = "A" * 1000  # 1KB per message
        for i in range(max_historial * 3):
            prompt_engineer_instance.agregar_al_historial(telefono, "humano", mensaje_largo)
        
        # Should be limited to max_historial
        assert len(prompt_engineer_instance.historial_conversaciones[telefono]) == max_historial
    
    @pytest.mark.resource_utilization
    @pytest.mark.performance
    def test_memory_multiple_conversations(self, prompt_engineer_instance):
        """Test memory usage with multiple conversations."""
        num_conversaciones = 100
        mensajes_por_conversacion = 10
        
        for i in range(num_conversaciones):
            telefono = f"5199988877{i:03d}"
            for j in range(mensajes_por_conversacion):
                prompt_engineer_instance.agregar_al_historial(
                    telefono, "humano", f"Mensaje {j}"
                )
        
        assert prompt_engineer_instance.total_conversaciones() == num_conversaciones
        assert prompt_engineer_instance.total_mensajes() == num_conversaciones * mensajes_por_conversacion
    
    @pytest.mark.resource_utilization
    @pytest.mark.performance
    def test_cleanup_releases_memory(self, prompt_engineer_instance):
        """Test that cleanup properly releases memory."""
        # Add conversations
        for i in range(50):
            prompt_engineer_instance.agregar_al_historial(
                f"tel{i}", "humano", "mensaje" * 100
            )
        
        assert prompt_engineer_instance.total_conversaciones() == 50
        
        # Clean up
        prompt_engineer_instance.limpiar_todas_conversaciones()
        
        assert prompt_engineer_instance.total_conversaciones() == 0
        assert prompt_engineer_instance.historial_conversaciones == {}


class TestCapacity:
    """
    Test suite for capacity.
    ISO 25010: Performance Efficiency - Capacity
    """
    
    @pytest.mark.capacity
    @pytest.mark.performance
    def test_handle_many_concurrent_intents(self, analizador_intencion_instance):
        """Test handling many concurrent intent detections."""
        mensajes = [f"Busco trabajo {i} en Lima" for i in range(100)]
        
        start = time.perf_counter()
        resultados = [
            analizador_intencion_instance.detectar_intencion(msg)
            for msg in mensajes
        ]
        elapsed = time.perf_counter() - start
        
        assert len(resultados) == 100
        assert elapsed < 1.0, f"100 intent detections took {elapsed:.2f}s (should be < 1s)"
    
    @pytest.mark.capacity
    @pytest.mark.performance
    def test_handle_large_message(self, analizador_intencion_instance):
        """Test handling of large message."""
        mensaje_grande = "Busco trabajo " * 10000  # ~130KB
        
        start = time.perf_counter()
        resultado = analizador_intencion_instance.detectar_intencion(mensaje_grande)
        elapsed = time.perf_counter() - start
        
        assert resultado is not None
        assert elapsed < 1.0, f"Large message processing took {elapsed:.2f}s"
    
    @pytest.mark.capacity
    @pytest.mark.performance
    def test_handle_many_conversations(self, prompt_engineer_instance):
        """Test handling many simultaneous conversations."""
        num_conversaciones = 1000
        
        start = time.perf_counter()
        for i in range(num_conversaciones):
            prompt_engineer_instance.agregar_al_historial(
                f"5199988{i:05d}", "humano", f"Mensaje {i}"
            )
        elapsed = time.perf_counter() - start
        
        assert prompt_engineer_instance.total_conversaciones() == num_conversaciones
        assert elapsed < 2.0, f"Adding {num_conversaciones} conversations took {elapsed:.2f}s"


class TestAPIPerformance:
    """
    Test suite for API performance.
    ISO 25010: Performance Efficiency - Time Behaviour
    """
    
    @pytest.mark.time_behaviour
    @pytest.mark.performance
    def test_root_endpoint_response_time(self, test_client, performance_thresholds):
        """Test root endpoint response time."""
        tiempos = []
        for _ in range(50):
            start = time.perf_counter()
            response = test_client.get("/")
            elapsed = (time.perf_counter() - start) * 1000
            tiempos.append(elapsed)
            assert response.status_code == 200
        
        promedio = sum(tiempos) / len(tiempos)
        p95 = sorted(tiempos)[int(len(tiempos) * 0.95)]
        
        assert promedio < 50, f"Average response time: {promedio:.2f}ms"
        assert p95 < 100, f"P95 response time: {p95:.2f}ms"
    
    @pytest.mark.time_behaviour
    @pytest.mark.performance
    def test_health_endpoint_response_time(self, test_client, performance_thresholds):
        """Test health endpoint response time."""
        tiempos = []
        for _ in range(50):
            start = time.perf_counter()
            response = test_client.get("/salud")
            elapsed = (time.perf_counter() - start) * 1000
            tiempos.append(elapsed)
            assert response.status_code == 200
        
        promedio = sum(tiempos) / len(tiempos)
        
        assert promedio < 100, f"Average health check time: {promedio:.2f}ms"


class TestConcurrency:
    """
    Test suite for concurrent processing.
    ISO 25010: Performance Efficiency - Capacity
    """
    
    @pytest.mark.capacity
    @pytest.mark.performance
    def test_concurrent_intent_detection(self, analizador_intencion_instance):
        """Test concurrent intent detection with threads."""
        mensajes = [f"Trabajo número {i} en Lima" for i in range(100)]
        resultados = []
        
        def procesar_mensaje(msg):
            return analizador_intencion_instance.detectar_intencion(msg)
        
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=10) as executor:
            resultados = list(executor.map(procesar_mensaje, mensajes))
        elapsed = time.perf_counter() - start
        
        assert len(resultados) == 100
        assert all(isinstance(r, dict) for r in resultados)
        assert elapsed < 2.0, f"Concurrent processing took {elapsed:.2f}s"
    
    @pytest.mark.capacity
    @pytest.mark.performance
    def test_concurrent_history_operations(self):
        """Test concurrent history operations."""
        from prompt_engineer import PromptEngineer
        pe = PromptEngineer()
        
        def agregar_mensajes(telefono_base):
            for i in range(10):
                pe.agregar_al_historial(f"{telefono_base}_{i}", "humano", f"Mensaje {i}")
        
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=10) as executor:
            list(executor.map(agregar_mensajes, [f"tel{j}" for j in range(10)]))
        elapsed = time.perf_counter() - start
        
        assert pe.total_conversaciones() == 100  # 10 threads * 10 conversations each
        assert elapsed < 1.0, f"Concurrent history operations took {elapsed:.2f}s"


class TestLoadScenarios:
    """
    Test suite for load scenarios.
    ISO 25010: Performance Efficiency - Capacity
    """
    
    @pytest.mark.capacity
    @pytest.mark.performance
    @pytest.mark.slow
    def test_sustained_load_intent_detection(self, analizador_intencion_instance):
        """Test sustained load on intent detection."""
        duration_seconds = 2
        count = 0
        
        start = time.perf_counter()
        while time.perf_counter() - start < duration_seconds:
            analizador_intencion_instance.detectar_intencion("Busco trabajo en Lima")
            count += 1
        
        rate = count / duration_seconds
        
        # Should handle at least 1000 intents per second
        assert rate > 1000, f"Intent detection rate: {rate:.0f}/s (expected > 1000/s)"
    
    @pytest.mark.capacity
    @pytest.mark.performance
    @pytest.mark.slow
    def test_sustained_load_history(self):
        """Test sustained load on history operations."""
        from prompt_engineer import PromptEngineer
        pe = PromptEngineer()
        
        duration_seconds = 2
        count = 0
        
        start = time.perf_counter()
        while time.perf_counter() - start < duration_seconds:
            pe.agregar_al_historial(f"tel{count % 100}", "humano", f"Mensaje {count}")
            count += 1
        
        rate = count / duration_seconds
        
        # Should handle at least 5000 history operations per second
        assert rate > 5000, f"History operation rate: {rate:.0f}/s (expected > 5000/s)"


class TestBenchmarks:
    """
    Test suite for performance benchmarks.
    ISO 25010: Performance Efficiency
    """
    
    @pytest.mark.performance
    def test_benchmark_all_intents(self, analizador_intencion_instance):
        """Benchmark all intent types."""
        benchmarks = {}
        
        test_cases = {
            "saludo": "Hola, buenos días",
            "sin_experiencia": "Trabajo sin experiencia",
            "discapacidad": "Empleo para personas con discapacidad",
            "orientacion": "No sé qué carrera elegir",
            "ubicacion": "Trabajo en Lima",
            "perfil": "Me gusta programar",
            "complejo": "Hola, busco trabajo sin experiencia en Lima para personas con discapacidad"
        }
        
        for nombre, mensaje in test_cases.items():
            start = time.perf_counter()
            for _ in range(1000):
                analizador_intencion_instance.detectar_intencion(mensaje)
            elapsed = (time.perf_counter() - start) * 1000 / 1000
            benchmarks[nombre] = elapsed
        
        # Print benchmarks for reference
        print("\n=== Intent Detection Benchmarks ===")
        for nombre, tiempo in benchmarks.items():
            print(f"  {nombre}: {tiempo:.3f}ms")
        
        # All should be under 1ms
        for nombre, tiempo in benchmarks.items():
            assert tiempo < 1.0, f"{nombre} took {tiempo:.3f}ms (should be < 1ms)"
    
    @pytest.mark.performance
    def test_benchmark_api_endpoints(self, test_client):
        """Benchmark API endpoints."""
        benchmarks = {}
        endpoints = ["/", "/salud", "/health"]
        
        for endpoint in endpoints:
            tiempos = []
            for _ in range(100):
                start = time.perf_counter()
                test_client.get(endpoint)
                elapsed = (time.perf_counter() - start) * 1000
                tiempos.append(elapsed)
            
            benchmarks[endpoint] = {
                "avg": sum(tiempos) / len(tiempos),
                "min": min(tiempos),
                "max": max(tiempos),
                "p95": sorted(tiempos)[95]
            }
        
        print("\n=== API Endpoint Benchmarks ===")
        for endpoint, stats in benchmarks.items():
            print(f"  {endpoint}: avg={stats['avg']:.2f}ms, p95={stats['p95']:.2f}ms")
        
        # Verify reasonable performance
        for endpoint, stats in benchmarks.items():
            assert stats['avg'] < 50, f"{endpoint} avg too slow: {stats['avg']:.2f}ms"
