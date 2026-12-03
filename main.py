"""
Laberinto de bola - Visión por Ordenador I, ICAI

Programa principal. Une las dos partes del proyecto:
    1) DESBLOQUEO (reconocer_patron.py): hay que enseñar a la cámara, una a una,
       la secuencia de figuras correcta. Si falla, vuelve a empezar solo.
    2) LABERINTO: una vez desbloqueado, se elige el modo de juego:
         1 -> Laberinto físico  (laberynth.py): el laberinto está impreso en la hoja
         2 -> Laberinto virtual (laberinto_virtual.py): el laberinto lo genera el programa

Uso:
    python main.py                       -> desbloqueo y después menú
    python main.py virtual               -> desbloqueo y después el laberinto virtual
    python main.py fisico --camara 2     -> otra cámara (IVCam suele ser 1 o 2)
    python main.py --patron "estrella, circulo, cuadrado"
    python main.py --sin-desbloqueo      -> salta el desbloqueo (para pruebas)
"""
import argparse

import cv2

import laberynth
import laberinto_virtual
import reconocer_patron

# Secuencia de figuras que desbloquea el juego (se puede cambiar con --patron)
PATRON_DESBLOQUEO = "triangulo, circulo, estrella, cuadrado"

MODOS = {
    "1": ("Laberinto físico (impreso en la hoja)", laberynth),
    "2": ("Laberinto virtual (generado por el programa)", laberinto_virtual),
}
ALIAS = {"fisico": "1", "físico": "1", "virtual": "2"}


def leer_argumentos():
    ap = argparse.ArgumentParser(description="Laberinto de bola con desbloqueo por patrón de figuras.")
    ap.add_argument("modo", nargs="?", help="'fisico' o 'virtual' (si no se pone, aparece un menú)")
    ap.add_argument("--patron", default=PATRON_DESBLOQUEO, help=f'Patrón de desbloqueo (por defecto: "{PATRON_DESBLOQUEO}")')
    ap.add_argument("--camara", type=int, default=1, help="Índice de la cámara (IVCam suele ser 1 o 2)")
    ap.add_argument("--espejo", action="store_true", help="Voltea la imagen en el desbloqueo")
    ap.add_argument("--sin-desbloqueo", action="store_true", help="Salta el desbloqueo")
    return ap.parse_args()


def desbloquear(args):
    """Lanza el reconocimiento de patrón. Devuelve True si se ha introducido el patrón correcto."""
    patron = reconocer_patron.parsear_patron(args.patron)
    # Mismos valores por defecto que reconocer_patron.py
    opciones = argparse.Namespace(
        camara=args.camara, espejo=args.espejo, ancho=640, alto=480,
        area_min=1200, espera=2.0, frames=8, frames_vacio=6,
        segundos_figura=1.2, segundos=3.0,
    )
    print("=== DESBLOQUEO ===")
    print("Enseña las figuras una a una en el recuadro de la cámara ('q' para salir).")
    return reconocer_patron.modo_camara(opciones, patron, args.patron)


def elegir_modo():
    print("\n=== LABERINTO DE BOLA ===")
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
    args = leer_argumentos()

    # Comprobar el modo antes de nada, para no hacer el desbloqueo en balde
    op = None
    if args.modo:
        op = ALIAS.get(args.modo.lower(), args.modo)
        if op not in MODOS:
            print(f"Modo desconocido: {args.modo}  (usa 'fisico' o 'virtual')")
            return

    # 1) Desbloqueo
    if not args.sin_desbloqueo:
        if not desbloquear(args):
            print("\nJuego bloqueado: no se ha introducido el patrón correcto.")
            return
        print("\n¡Desbloqueado!")

    # 2) Laberinto
    if op is None:
        op = elegir_modo()
        if op is None:
            return

    nombre, modulo = MODOS[op]
    modulo.CAM_INDEX = args.camara      # misma cámara que en el desbloqueo
    print(f"\nArrancando: {nombre}\n(pulsa 'q' en la ventana de la cámara para salir)\n")
    modulo.main()


if __name__ == "__main__":
    main()
