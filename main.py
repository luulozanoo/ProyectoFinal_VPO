"""
Laberinto de bola - Visión por Ordenador I, ICAI

Programa principal: permite elegir entre los dos modos de juego.
    1 -> Laberinto físico   (laberynth.py): el laberinto está impreso en la hoja
    2 -> Laberinto virtual  (laberinto_virtual.py): el laberinto lo genera el programa

Uso:
    python main.py          -> muestra un menú para elegir
    python main.py fisico   -> arranca directamente el laberinto físico
    python main.py virtual  -> arranca directamente el laberinto virtual
"""
import sys

import laberynth
import laberinto_virtual

MODOS = {
    "1": ("Laberinto físico (impreso en la hoja)", laberynth.main),
    "2": ("Laberinto virtual (generado por el programa)", laberinto_virtual.main),
}
ALIAS = {"fisico": "1", "físico": "1", "virtual": "2"}


def elegir_modo():
    print("=== LABERINTO DE BOLA ===")
    for k, (nombre, _) in MODOS.items():
        print(f"  {k}) {nombre}")
    print("  q) Salir")
    while True:
        op = input("Elige una opción: ").strip().lower()
        if op == "q":
            return None
        op = ALIAS.get(op, op)
        if op in MODOS:
            return op
        print("Opción no válida, prueba otra vez.")


def main():
    if len(sys.argv) > 1:
        op = ALIAS.get(sys.argv[1].lower(), sys.argv[1])
        if op not in MODOS:
            print(f"Modo desconocido: {sys.argv[1]}  (usa 'fisico' o 'virtual')")
            return
    else:
        op = elegir_modo()
        if op is None:
            return

    nombre, ejecutar = MODOS[op]
    print(f"\nArrancando: {nombre}\n(pulsa 'q' en la ventana de la cámara para salir)\n")
    ejecutar()


if __name__ == "__main__":
    main()
