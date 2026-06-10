"""Garante que a raiz do projeto esteja no sys.path para os testes (pytest)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
