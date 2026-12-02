"""
Laberinto virtual (realidad aumentada) - Visión por Ordenador I, ICAI

En la hoja física solo hay el marco exterior (con la salida) y 4 marcadores azules.
El laberinto interior lo genera el programa al azar y lo dibuja sobre la imagen de
la cámara. El programa sigue la bola roja y dice por dónde ir.

Teclas:
    n  -> nuevo laberinto aleatorio
    p  -> mostrar / ocultar el camino completo (si se oculta, solo se ve la siguiente dirección)
    r  -> reiniciar la partida (contador de fallos)
    q  -> salir
"""
import random
from collections import deque
from typing import Optional, List

import cv2
import numpy as np

# ---------- Configuración ----------
DEBUG = False                        # True: muestra las máscaras de azul y rojo
CAM_INDEX = 1

# ---------- Geometría de la hoja (mm) ----------
PAGE_W, PAGE_H = 297, 210
MARK_C = np.float32([[14, 14], [283, 14], [283, 196], [14, 196]])  # centros marcadores: TL, TR, BR, BL
COLS, ROWS, CELL = 9, 6, 25
X0, Y0 = (PAGE_W - COLS*CELL) / 2, (PAGE_H - ROWS*CELL) / 2 + 3    # esquina del laberinto (36, 33)
START = (0, 0)                       # entrada virtual (arriba a la izquierda)
EXIT = (ROWS - 1, COLS - 1)          # salida: el hueco del marco físico (abajo a la derecha)
S = 2                                # px por mm en la imagen enderezada

# ---------- Colores (HSV) ----------
lower1, upper1 = (0, 120, 70), (10, 255, 255)        # rojo (dos rangos)
lower2, upper2 = (170, 120, 70), (179, 255, 255)
BLUE_LOW, BLUE_HIGH = (95, 60, 80), (130, 255, 255)
MIN_BALL_PX = 50
MARGIN_MM = 4                        # histéresis: no se cambia de celda hasta estar 4 mm dentro de la nueva
STABLE_FRAMES = 4                    # fotogramas seguidos en la nueva celda para aceptar el cambio
LOST_FRAMES = 15                     # fotogramas sin ver la bola (~0.5 s) para considerar que se ha levantado

# ---------- Colores de dibujo (BGR) - nunca rojo, para no confundirlo con la bola ----------
COL_WALL = (255, 120, 0)             # paredes virtuales (azul claro)
COL_PATH = (80, 220, 80)             # camino óptimo (verde)
COL_NEXT = (0, 200, 255)             # flecha siguiente dirección (amarillo)
COL_BAD = (255, 0, 255)              # avisos (magenta)

DIRS = {'N': (-1, 0), 'S': (1, 0), 'W': (0, -1), 'E': (0, 1)}
ARROWS = {(-1, 0): "ARRIBA", (1, 0): "ABAJO", (0, -1): "IZQUIERDA", (0, 1): "DERECHA"}


# ---------- Función de la Práctica 3 ----------
def gaussian_blur(img: np.array, sigma: float, filter_shape: Optional[List] = None, verbose: bool = False) -> np.array:
    if filter_shape == None:
        n = 2 * int(np.ceil(3 * sigma)) + 1
        filter_l = [n, n]
    else:
        filter_l = filter_shape

    k = filter_l[0] // 2
    y, x = np.mgrid[-k:k + 1, -k:k + 1]

    formula = (1/(2*np.pi*sigma**2))*np.exp(-((x**2+y**2)/(2*sigma**2)))
    gaussian_filter = formula/formula.sum()
    gb_img = cv2.filter2D(img, ddepth=-1, kernel=gaussian_filter)

    return gaussian_filter, gb_img.astype(np.uint8)


# ---------- Generación del laberinto ----------
def generate_maze(seed=None):
    """Laberinto perfecto aleatorio por búsqueda en profundidad (DFS).
    Devuelve el grafo: celda -> lista de celdas vecinas conectadas (sin pared entre ellas)."""
    rng = random.Random(seed)
    graph = {(r, c): [] for r in range(ROWS) for c in range(COLS)}
    stack, seen = [START], {START}
    while stack:
        r, c = stack[-1]
        neighbours = [(r + dr, c + dc) for dr, dc in DIRS.values()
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


# ---------- Camino ----------
def bfs(graph, start, goal):
    """Camino más corto (en celdas) de start a goal."""
    prev, q = {start: None}, deque([start])
    while q:
        u = q.popleft()
        if u == goal:
            break
        for v in graph[u]:
            if v not in prev:
                prev[v] = u
                q.append(v)
    if goal not in prev:
        return []
    path, u = [], goal
    while u is not None:
        path.append(u)
        u = prev[u]
    return path[::-1]


def cell_center_mm(cell):
    r, c = cell
    return X0 + (c + 0.5) * CELL, Y0 + (r + 0.5) * CELL


# ---------- Visión ----------
def red_mask(img):
    """Máscara de la bola roja: desenfoque gaussiano (P3) + rangos HSV (P1)."""
    _, blurred = gaussian_blur(img, sigma=2, filter_shape=[11, 11])
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, lower1, upper1) + cv2.inRange(hsv, lower2, upper2)


def find_markers(frame):
    """Centro de cada marcador azul: la mancha azul más 'cuadrada' de cada cuadrante."""
    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), BLUE_LOW, BLUE_HIGH)
    if DEBUG:
        cv2.imshow("Azul", mask)
    h, w = mask.shape
    quads = [(0, 0), (0, w//2), (h//2, w//2), (h//2, 0)]   # TL, TR, BR, BL
    pts = []
    for y0, x0 in quads:
        sub = mask[y0:y0 + h//2, x0:x0 + w//2]
        n, labels, stats, cents = cv2.connectedComponentsWithStats(sub)
        best, best_area = None, 0
        for i in range(1, n):                          # 0 es el fondo
            x, y, bw, bh, area = stats[i]
            squareness = min(bw, bh) / max(bw, bh)
            fill = area / (bw * bh)
            if area > 40 and squareness > 0.6 and fill > 0.7 and area > best_area:
                best, best_area = i, area
        if best is None:
            return None
        pts.append([cents[best][0] + x0, cents[best][1] + y0])
    return np.float32(pts)


def find_ball(board):
    """Posición de la bola en mm sobre la hoja, o None."""
    mask = red_mask(board)
    if DEBUG:
        cv2.imshow("Rojo", mask)
    ys, xs = np.nonzero(mask)
    if len(xs) <= MIN_BALL_PX:
        return None
    return xs.mean() / S, ys.mean() / S


def mm_to_cell(x_mm, y_mm):
    cell = (int((y_mm - Y0) // CELL), int((x_mm - X0) // CELL))
    return cell if 0 <= cell[0] < ROWS and 0 <= cell[1] < COLS else None


def cell_with_hysteresis(x_mm, y_mm, current):
    """Celda de la bola, pero si sigue cerca de la celda actual (a menos de MARGIN_MM
    de su borde) se queda en la actual. Evita saltos por ruido al pasar sobre una línea."""
    if current is not None:
        r, c = current
        x1, y1 = X0 + c * CELL - MARGIN_MM, Y0 + r * CELL - MARGIN_MM
        x2, y2 = X0 + (c + 1) * CELL + MARGIN_MM, Y0 + (r + 1) * CELL + MARGIN_MM
        if x1 <= x_mm <= x2 and y1 <= y_mm <= y2:
            return current
    return mm_to_cell(x_mm, y_mm)


# ---------- Dibujo (realidad aumentada) ----------
def to_cam(points_mm, Minv):
    """Pasa puntos de la hoja (mm) a píxeles de la cámara con la homografía inversa."""
    pts = np.float32(points_mm).reshape(-1, 1, 2) * S
    return cv2.perspectiveTransform(pts, Minv).reshape(-1, 2).astype(np.int32)


def draw_overlay(frame, Minv, walls, path, show_path, ball_mm, next_cell, wrong_cell):
    """Dibuja el laberinto virtual y las indicaciones sobre la imagen de la cámara."""
    # Celda en la que se ha atravesado una pared
    if wrong_cell is not None:
        r, c = wrong_cell
        x, y = X0 + c * CELL, Y0 + r * CELL
        quad = to_cam([(x, y), (x + CELL, y), (x + CELL, y + CELL), (x, y + CELL)], Minv)
        cv2.fillPoly(frame, [quad], COL_BAD)

    # Paredes virtuales
    for p1, p2 in walls:
        a, b = to_cam([p1, p2], Minv)
        cv2.line(frame, tuple(a), tuple(b), COL_WALL, 4)

    # Camino óptimo
    if show_path and len(path) > 1:
        pts = to_cam([cell_center_mm(p) for p in path], Minv)
        cv2.polylines(frame, [pts], False, COL_PATH, 3)

    # Entrada
    s = to_cam([cell_center_mm(START)], Minv)[0]
    cv2.putText(frame, "S", (int(s[0]) - 8, int(s[1]) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COL_PATH, 2)

    # Flecha hacia la siguiente celda
    if ball_mm is not None and next_cell is not None:
        a, b = to_cam([ball_mm, cell_center_mm(next_cell)], Minv)
        cv2.arrowedLine(frame, tuple(a), tuple(b), COL_NEXT, 4, tipLength=0.4)


def draw_status(img, text, color, errors):
    cv2.rectangle(img, (0, 0), (img.shape[1], 64), (255, 255, 255), -1)
    cv2.putText(img, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    cv2.putText(img, f"Fallos: {errors}", (10, 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 2)


# ---------- Bucle principal ----------
def main():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara (¿iVCam conectado? ¿índice correcto?)")

    graph = generate_maze()
    walls = maze_walls(graph)
    show_path = True
    last_cell = None                 # última celda válida de la bola (None = partida sin empezar)
    wrong_cell = None                # celda a la que se ha llegado atravesando una pared
    errors = 0
    candidate, candidate_n = None, 0 # celda nueva pendiente de confirmar
    lost = 0                         # fotogramas seguidos sin ver la bola

    def reset_game():
        return None, None, None, 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("No llega imagen de la cámara")
            break

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('n'):                          # nuevo laberinto
            graph = generate_maze()
            walls = maze_walls(graph)
            last_cell, wrong_cell, candidate, candidate_n = reset_game()
            errors = 0
        if key == ord('r'):                          # reiniciar partida
            last_cell, wrong_cell, candidate, candidate_n = reset_game()
            errors = 0
        if key == ord('p'):
            show_path = not show_path

        pts = find_markers(frame)
        if pts is None:
            draw_status(frame, "No veo los 4 marcadores", (0, 0, 255), errors)
            cv2.imshow("Laberinto", frame)
            continue

        # Homografía hoja -> imagen enderezada, y su inversa para dibujar sobre la cámara
        M = cv2.getPerspectiveTransform(pts, MARK_C * S)
        Minv = np.linalg.inv(M)
        board = cv2.warpPerspective(frame, M, (PAGE_W * S, PAGE_H * S))

        ball_mm = find_ball(board)
        path, next_cell = [], None
        ref = wrong_cell if wrong_cell is not None else last_cell
        cell = cell_with_hysteresis(*ball_mm, ref) if ball_mm is not None else None

        # Bola levantada: si desaparece un rato, la partida vuelve a empezar desde la S
        if ball_mm is None:
            lost += 1
            if lost > LOST_FRAMES and last_cell is not None:
                last_cell, wrong_cell, candidate, candidate_n = reset_game()
        else:
            lost = 0

        if ball_mm is None:
            status, color = "Coloca la bola en la S", (100, 100, 100)
        elif cell is None:
            status, color = "Bola fuera del laberinto", (100, 100, 100)
        elif last_cell is None:
            # La partida solo empieza cuando la bola está en la entrada
            if cell == START:
                last_cell = START
                status, color = "Empieza!", (0, 160, 0)
            else:
                status, color = "Coloca la bola en la S para empezar", (100, 100, 100)
                next_cell = START
        else:
            # Confirmación: la bola tiene que estar varios fotogramas en una celda nueva
            current = wrong_cell if wrong_cell is not None else last_cell
            if cell != current:
                if cell == candidate:
                    candidate_n += 1
                else:
                    candidate, candidate_n = cell, 1
                if candidate_n >= STABLE_FRAMES:
                    if wrong_cell is not None:
                        # Ha atravesado una pared: tiene que volver a la última celda válida
                        wrong_cell = None if cell == last_cell else cell
                    elif cell in graph[last_cell]:
                        last_cell = cell                 # movimiento legal
                    else:
                        wrong_cell = cell                # ¡ha atravesado una pared!
                        errors += 1
                    candidate, candidate_n = None, 0
            else:
                candidate, candidate_n = None, 0

            here = wrong_cell if wrong_cell is not None else last_cell
            if wrong_cell is not None:
                status, color = "Has atravesado una pared! Vuelve atras", COL_BAD
                next_cell = last_cell
            elif here == EXIT:
                status, color = "SALIDA! Laberinto completado", (0, 160, 0)
            else:
                path = bfs(graph, here, EXIT)
                next_cell = path[1] if len(path) > 1 else None
                d = (next_cell[0] - here[0], next_cell[1] - here[1]) if next_cell else None
                status = f"Siguiente: {ARROWS.get(d, '')}   ({len(path) - 1} celdas a la salida)"
                color = (0, 140, 0)

        draw_overlay(frame, Minv, walls, path, show_path, ball_mm, next_cell, wrong_cell)
        if ball_mm is not None:
            b = to_cam([ball_mm], Minv)[0]
            cv2.circle(frame, (int(b[0]), int(b[1])), 12, (0, 0, 0), 2)
        draw_status(frame, status, color, errors)
        cv2.imshow("Laberinto", frame)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
