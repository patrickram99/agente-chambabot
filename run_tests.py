#!/usr/bin/env python3
"""
Test Runner Script
==================
Convenience script for running EmpleoBot tests with various configurations.

Usage:
    python run_tests.py [mode]

Modes:
    all         - Run all tests (default)
    unit        - Run unit tests only
    integration - Run integration tests only
    performance - Run performance tests only
    security    - Run security tests only
    fast        - Run tests excluding slow tests
    coverage    - Run with coverage report
    iso25010    - Run tests grouped by ISO 25010 characteristic
"""

import subprocess
import sys
import os


def run_command(cmd: list, description: str = ""):
    """Run a command and print output."""
    if description:
        print(f"\n{'='*60}")
        print(f"🧪 {description}")
        print(f"{'='*60}")
        print(f"Command: {' '.join(cmd)}\n")
    
    result = subprocess.run(cmd)
    return result.returncode


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    
    # Change to project directory
    project_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_dir)
    
    commands = {
        "all": (
            ["pytest", "-v"],
            "Running all tests"
        ),
        "unit": (
            ["pytest", "-v", "-m", "unit"],
            "Running unit tests"
        ),
        "integration": (
            ["pytest", "-v", "-m", "integration"],
            "Running integration tests"
        ),
        "performance": (
            ["pytest", "-v", "-m", "performance"],
            "Running performance tests"
        ),
        "security": (
            ["pytest", "-v", "-m", "security"],
            "Running security tests"
        ),
        "fast": (
            ["pytest", "-v", "-m", "not slow"],
            "Running fast tests (excluding slow)"
        ),
        "coverage": (
            ["pytest", "--cov=.", "--cov-report=html", "--cov-report=term-missing", "-v"],
            "Running tests with coverage"
        ),
    }
    
    if mode == "iso25010":
        # Run tests grouped by ISO 25010 characteristics
        characteristics = [
            ("Functional Suitability", "functional_correctness or functional_completeness or functional_appropriateness"),
            ("Performance Efficiency", "time_behaviour or resource_utilization or capacity"),
            ("Reliability", "maturity or availability or fault_tolerance or recoverability"),
            ("Security", "confidentiality or integrity or authenticity"),
            ("Compatibility", "co_existence or interoperability"),
            ("Portability", "installability or adaptability"),
        ]
        
        print("\n" + "="*60)
        print("🏆 ISO 25010 Quality Compliance Test Suite")
        print("="*60)
        
        results = {}
        for name, markers in characteristics:
            cmd = ["pytest", "-v", "-m", markers, "--tb=no", "-q"]
            returncode = run_command(cmd, f"ISO 25010: {name}")
            results[name] = "✅ PASS" if returncode == 0 else "❌ FAIL"
        
        print("\n" + "="*60)
        print("📊 ISO 25010 Compliance Summary")
        print("="*60)
        for name, status in results.items():
            print(f"  {status} {name}")
        
        all_passed = all("PASS" in s for s in results.values())
        return 0 if all_passed else 1
    
    if mode == "help":
        print(__doc__)
        return 0
    
    if mode not in commands:
        print(f"❌ Unknown mode: {mode}")
        print("Available modes: all, unit, integration, performance, security, fast, coverage, iso25010, help")
        return 1
    
    cmd, description = commands[mode]
    return run_command(cmd, description)


if __name__ == "__main__":
    sys.exit(main())
