"""Executa o cenário 3 usando o controlador compartilhado."""
import sys
from .controle_velocidade import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--cenario", "3"]
    main()
