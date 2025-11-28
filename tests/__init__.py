"""
EmpleoBot Test Suite
====================
ISO 25010 Quality Assurance Tests

This package contains comprehensive tests for the EmpleoBot application,
organized according to ISO 25010 software quality characteristics.

Test Modules:
- test_analizador_intencion: Intent detection tests
- test_prompt_engineer: Prompt and history management tests
- test_request_handler: Webhook handling tests
- test_vector_client: Vector search tests
- test_rag_manager: RAG pipeline tests
- test_api_endpoints: FastAPI endpoint tests
- test_integration: Component integration tests
- test_performance: Performance and load tests
- test_security: Security and validation tests

Run all tests:
    pytest

Run by category:
    pytest -m unit
    pytest -m integration
    pytest -m performance
    pytest -m security

Run with coverage:
    pytest --cov=. --cov-report=html
"""
