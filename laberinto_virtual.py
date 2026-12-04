"""
Laberinto virtual (realidad aumentada) - Visión por Ordenador I, ICAI

En la hoja física solo hay el marco exterior (con la salida) y 4 marcadores azules.
El laberinto interior lo genera el programa al azar y lo dibuja encima.

La interfaz es la MISMA que la del laberinto físico (laberynth.py): se reutilizan su
visión y su función play_frame. La única diferencia son las paredes virtuales.

Teclas:
    n  -> nuevo laberinto aleatorio
    r  -> reiniciar el progreso
    q  -> salir
"""
import random

import cv2
import numpy as np

from laberynth import (ROWS, COLS, CELL, X0, Y0, S, MARK_C, PAGE_W, PAGE_H,
                       FPSCounter, draw_fps, find_markers, bfs, play_frame, Undistorter)

# ---------- Configuración ----------
CAM_INDEX = 1
START = (0, 0)                       # entrada virtual (arriba a la izquierda)
EXIT = (ROWS - 1, COLS - 1)          # salida: el hueco del marco físico (abajo a la derecha)
COL_WALL = (255, 120, 0)             # paredes virtuales (BGR, azul claro; nunca rojo para no confundirlo con la bola)
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


# ---------- Generación del laberinto ----------
def generate_maze(seed=None):
    """Laberinto perfecto aleatorio por búsqueda en profundidad (DFS).
    Devuelve el grafo: celda -> lista de celdas vecinas conectadas (sin pared entre ellas)."""
    rng = random.Random(seed)
    graph = {(r, c): [] for r in range(ROWS) for c in range(COLS)}
    stack, seen = [START], {START}
    while stack:
        r, c = stack[-1]
        neighbours = [(r + dr, c + dc) for dr, dc in DIRS
                      if 0 <= r + dr < ROWS and 0 <= c + dc < COLS and (r + dr, c + dc) not in seen]
        if neighbours:
            n = rng.choice(neighbours)
            graph[(r, c)].append(n)
            graph[n].append((r, c))
            seen.add(n)
            stack.append(n)
        else:
            stack.pop()
    return graph


def maze_walls(graph):
    """Segmentos de pared interiores en mm: ((x1, y1), (x2, y2))."""
    walls = []
    for r in range(ROWS):
        for c in range(COLS):
            x, y = X0 + c * CELL, Y0 + r * CELL
            if c + 1 < COLS and (r, c + 1) not in graph[(r, c)]:     # pared derecha
                walls.append(((x + CELL, y), (x + CELL, y + CELL)))
            if r + 1 < ROWS and (r + 1, c) not in graph[(r, c)]:     # pared de abajo
                walls.append(((x, y + CELL), (x + CELL, y + CELL)))
    return walls


def new_maze():
    graph = generate_maze()
    return graph, maze_walls(graph), bfs(graph, START, EXIT)


# ---------- Dibujo de las paredes virtuales ----------
def draw_walls_board(board, walls):
    """Paredes sobre el tablero enderezado (1 mm = S px)."""
    for (x1, y1), (x2, y2) in walls:
        cv2.line(board, (int(x1 * S), int(y1 * S)), (int(x2 * S), int(y2 * S)), COL_WALL, 4)


def draw_walls_camera(frame, walls, Minv):
    """Las mismas paredes sobre la imagen de la cámara (homografía inversa)."""
    if not walls:
        return
    pts = np.float32([p for w in walls for p in w]).reshape(-1, 1, 2) * S
    pts = cv2.perspectiveTransform(pts, Minv).reshape(-1, 2).astype(np.int32)
    for i in range(0, len(pts), 2):
        cv2.line(frame, tuple(map(int, pts[i])), tuple(map(int, pts[i + 1])), COL_WALL, 4)


# ---------- Bucle principal (igual que laberynth.main) ----------
def main():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara (¿iVCam conectado? ¿índice correcto?)")

    graph, walls, path = new_maze()
    best_idx = 0                     # punto más avanzado alcanzado en el camino óptimo

    undistort = Undistorter()            # corrección de la distorsión (calibracion.csv)
    undistort.configure(cap)             # misma resolución que la calibración
    fps_counter = FPSCounter()
    while True:
        ret, frame = cap.read()
        if not ret:
            print("No llega imagen de la cámara")
            break
        frame = undistort(frame)
        fps = fps_counter.tick()

        pts = find_markers(frame)
        if pts is None:
            cv2.putText(frame, "No veo los 4 marcadores", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("Camara", draw_fps(frame, fps))
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        M = cv2.getPerspectiveTransform(pts, MARK_C * S)
        board = cv2.warpPerspective(frame, M, (PAGE_W * S, PAGE_H * S))
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('n'):                          # nuevo laberinto
            graph, walls, path = new_maze()
            best_idx = 0
        if key == ord('r'):                          # reiniciar el progreso
            best_idx = 0

        # La bola se busca en el tablero ANTES de pintar paredes; luego se pintan en las dos ventanas
        best_idx = play_frame(board, graph, path, START, EXIT, best_idx,
                              extra_draw=lambda b: draw_walls_board(b, walls))
        draw_walls_camera(frame, walls, np.linalg.inv(M))

        cv2.imshow("Camara", draw_fps(frame, fps))
        cv2.imshow("Tablero", draw_fps(board, fps))

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
