import os
import time

import cv2
import numpy as np
from collections import deque
from typing import Optional, List


# ---------- Contador de FPS ----------
class FPSCounter:
    """FPS suavizados con media móvil exponencial, para que el número no salte en cada fotograma."""
    def __init__(self, alpha=0.1):
        self.alpha, self.prev, self.fps = alpha, None, 0.0

    def tick(self):
        """Llamar una vez por fotograma. Devuelve los FPS actuales."""
        now = time.perf_counter()
        if self.prev is not None:
            inst = 1.0 / max(now - self.prev, 1e-6)
            self.fps = inst if self.fps == 0 else (1 - self.alpha) * self.fps + self.alpha * inst
        self.prev = now
        return self.fps


def draw_fps(img, fps):
    """Escribe los FPS en la esquina inferior derecha (blanco con borde negro, nunca rojo)."""
    text = f"FPS: {fps:.1f}"
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    pos = (img.shape[1] - tw - 10, img.shape[0] - 10)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img

# ---------- Configuración ----------
DEBUG = False                        # True: muestra las máscaras de depuración (Azul, Paredes, Marcas)
SHOW_GRAFO = True                    # True: muestra la ventana 'Grafo' con las conexiones detectadas
CAM_INDEX = 1
WARMUP_FRAMES = 60                   # ~2 s de espera antes de leer el laberinto

# ---------- Geometría del PDF (mm) ----------
PAGE_W, PAGE_H = 297, 210
MARK_C = np.float32([[14, 14], [283, 14], [283, 196], [14, 196]])  # centros marcadores: TL, TR, BR, BL
COLS, ROWS, CELL = 9, 6, 25
X0, Y0 = (PAGE_W - COLS*CELL) / 2, (PAGE_H - ROWS*CELL) / 2 + 3    # esquina del laberinto (36, 33)
S = 2                                # px por mm en la imagen enderezada

# Bola amarilla (plastilina): un solo rango de tono, el amarillo no da la vuelta en H como el rojo
BALL_LOW, BALL_HIGH = (18, 100, 100), (35, 255, 255)
BLUE_LOW, BLUE_HIGH = (95, 60, 80), (130, 255, 255)
MIN_BALL_PX = 50
MIN_ENTRANCE_PX = 80                 # píxeles mínimos del círculo con la 'S'


# ---------- Funciones de la Práctica 3 ----------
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


def custom_dilate(img):
    padded = np.pad(img, 1)
    width = img.shape[0]
    height = img.shape[1]
    dilated = np.zeros(padded.shape, dtype="uint8")

    for j in range(1, height+1):
        for i in range(1, width+1):
            dilated[i][j] = max([padded[i][j], padded[i][j-1], padded[i][j+1], padded[i+1][j], padded[i-1][j]])

    dilated = dilated[1:width+1, 1:height+1]
    return dilated


def custom_erode(img):
    padded = np.pad(img, 1)
    width = img.shape[0]
    height = img.shape[1]
    eroded = np.zeros(padded.shape, dtype="uint8")

    for j in range(1, height+1):
        for i in range(1, width+1):
            eroded[i][j] = min([padded[i][j], padded[i-1][j], padded[i][j+1], padded[i+1][j], padded[i][j-1]])

    eroded = eroded[1:width+1, 1:height+1]
    return eroded


# ---------- Visión ----------
def ball_mask(img):
    """Máscara de la bola amarilla: desenfoque gaussiano (P3) + rango HSV (P1)."""
    _, blurred = gaussian_blur(img, sigma=2, filter_shape=[11, 11])
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, BALL_LOW, BALL_HIGH)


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


def warp_board(frame, pts):
    """Vista cenital de la hoja: 1 mm = S píxeles."""
    M = cv2.getPerspectiveTransform(pts, MARK_C * S)
    return cv2.warpPerspective(frame, M, (PAGE_W * S, PAGE_H * S))


def wall_mask(warped):
    """Máscara booleana de paredes (True = pared)."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    walls = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 15)
    raw_pct = 100 * np.count_nonzero(walls) / walls.size

    # La bola no es pared. En vez de borrar una zona alrededor de la bola (que se
    # llevaba por delante las paredes que la bola tocaba), quitamos solo los píxeles
    # con color: las paredes son grises (saturación baja) y la bola es amarilla (saturación alta).
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    walls[hsv[:, :, 1] > 110] = 0
    ball_pct = 100 * np.count_nonzero(ball_mask(warped)) / walls.size

    walls = custom_dilate(custom_erode(walls))      # apertura: quita ruido
    final_pct = 100 * np.count_nonzero(walls) / walls.size
    print(f"  Paredes: {raw_pct:.1f}% tras umbral, {final_pct:.1f}% final | bola: {ball_pct:.2f}%")
    if DEBUG:
        cv2.imshow("Paredes", walls)
    return walls > 0


def wall_strength_v(walls, x_mm, y_mm):
    """Pared VERTICAL (separa dos celdas en horizontal).
    Mira una franja ancha en x y devuelve la fracción de pared de la columna más 'llena'.
    Así tolera que la rejilla esté desplazada unos píxeles respecto a la pared real."""
    x, y = int(x_mm * S), int(y_mm * S)
    franja = walls[max(y-6, 0):y+7, max(x-10, 0):x+11]
    return franja.mean(axis=0).max() if franja.size else 0.0


def wall_strength_h(walls, x_mm, y_mm):
    """Pared HORIZONTAL (separa dos celdas en vertical): franja ancha en y."""
    x, y = int(x_mm * S), int(y_mm * S)
    franja = walls[max(y-10, 0):y+11, max(x-6, 0):x+7]
    return franja.mean(axis=1).max() if franja.size else 0.0


WALL_THR = 0.6


def is_wall_v(walls, x_mm, y_mm):
    return wall_strength_v(walls, x_mm, y_mm) > WALL_THR


def is_wall_h(walls, x_mm, y_mm):
    return wall_strength_h(walls, x_mm, y_mm) > WALL_THR


def build_graph(walls):
    """Grafo de celdas: dos celdas vecinas están conectadas si no hay pared entre ellas."""
    graph = {(r, c): [] for r in range(ROWS) for c in range(COLS)}
    for r in range(ROWS):
        for c in range(COLS):
            cx, cy = X0 + (c + 0.5) * CELL, Y0 + (r + 0.5) * CELL
            if c + 1 < COLS and not is_wall_v(walls, X0 + (c + 1) * CELL, cy):   # pared derecha
                graph[(r, c)].append((r, c + 1)); graph[(r, c + 1)].append((r, c))
            if r + 1 < ROWS and not is_wall_h(walls, cx, Y0 + (r + 1) * CELL):   # pared de abajo
                graph[(r, c)].append((r + 1, c)); graph[(r + 1, c)].append((r, c))
    return graph


def ball_cell(warped):
    """Celda en la que está la bola, o None."""
    ys, xs = np.nonzero(ball_mask(warped))
    if len(xs) <= MIN_BALL_PX:
        return None
    cell = (int((ys.mean() / S - Y0) // CELL), int((xs.mean() / S - X0) // CELL))
    return cell if 0 <= cell[0] < ROWS and 0 <= cell[1] < COLS else None


def find_entrance(warped, ball):
    """Entrada = celda con más trazos oscuros en su interior (el círculo con la 'S').
    Si la bola tapa la 'S', la entrada es la celda de la bola (el juego empieza ahí)."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    marks = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 51, 15)
    marks[ball_mask(warped) > 0] = 0
    if DEBUG:
        cv2.imshow("Marcas", marks)

    MARGIN = 5                                   # mm de margen respecto al borde de la celda
    best, best_n = None, MIN_ENTRANCE_PX
    for r in range(ROWS):
        for c in range(COLS):
            x1 = int((X0 + c * CELL + MARGIN) * S)
            y1 = int((Y0 + r * CELL + MARGIN) * S)
            x2 = int((X0 + (c + 1) * CELL - MARGIN) * S)
            y2 = int((Y0 + (r + 1) * CELL - MARGIN) * S)
            n = np.count_nonzero(marks[y1:y2, x1:x2])
            if n > best_n:
                best, best_n = (r, c), n
    return best if best is not None else ball


def find_exit(walls, entrance, ball):
    """Salida = celda del borde con la abertura más clara hacia el exterior.
    Se ignoran la entrada y la celda de la bola (la bola puede 'abrir' una pared falsa)."""
    sides = []
    for c in range(COLS):
        cx = X0 + (c + 0.5) * CELL
        sides.append(((0, c), wall_strength_h(walls, cx, Y0)))                       # arriba
        sides.append(((ROWS - 1, c), wall_strength_h(walls, cx, Y0 + ROWS * CELL)))  # abajo
    for r in range(ROWS):
        cy = Y0 + (r + 0.5) * CELL
        sides.append(((r, 0), wall_strength_v(walls, X0, cy)))                       # izquierda
        sides.append(((r, COLS - 1), wall_strength_v(walls, X0 + COLS * CELL, cy)))  # derecha
    sides = [(cell, f) for cell, f in sides if cell not in (entrance, ball) and f < WALL_THR]
    if not sides:
        return None
    return min(sides, key=lambda s: s[1])[0]     # la más abierta


def read_maze(warped):
    """Lee paredes, entrada y salida, y calcula el camino óptimo."""
    print("Leyendo laberinto...")
    walls = wall_mask(warped)
    graph = build_graph(walls)
    if SHOW_GRAFO:
        # Conexiones que ve el programa: si alguna línea roja cruza una pared, falla la detección
        dbg = warped.copy()
        for (r, c), vecinos in graph.items():
            for (r2, c2) in vecinos:
                cv2.line(dbg, cell_center_px((r, c)), cell_center_px((r2, c2)), (0, 0, 255), 2)
        cv2.imshow("Grafo", dbg)
    ball = ball_cell(warped)
    entrance = find_entrance(warped, ball)
    exit_cell = find_exit(walls, entrance, ball)
    path = bfs(graph, entrance, exit_cell) if entrance and exit_cell else []
    print(f"  Bola: {ball}  Entrada: {entrance}  Salida: {exit_cell}  Camino óptimo: {len(path)} celdas")
    return graph, entrance, exit_cell, path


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


def bfs_nearest(graph, start, targets):
    """Camino más corto desde start hasta la celda MÁS CERCANA del conjunto targets."""
    targets = set(targets)
    prev, q = {start: None}, deque([start])
    goal = None
    while q:
        u = q.popleft()
        if u in targets:
            goal = u
            break
        for v in graph[u]:
            if v not in prev:
                prev[v] = u
                q.append(v)
    if goal is None:
        return []
    path, u = [], goal
    while u is not None:
        path.append(u)
        u = prev[u]
    return path[::-1]


def cell_center_px(cell):
    r, c = cell
    return int((X0 + (c + 0.5) * CELL) * S), int((Y0 + (r + 0.5) * CELL) * S)


def draw_path(img, path, color, thickness):
    if len(path) > 1:
        pts = np.array([cell_center_px(p) for p in path], np.int32)
        cv2.polylines(img, [pts], False, color, thickness)


def draw_status(img, text, color):
    cv2.rectangle(img, (0, 0), (img.shape[1], 36), (255, 255, 255), -1)
    cv2.putText(img, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


# ---------- Juego (compartido con laberinto_virtual.py) ----------
def play_frame(board, graph, path, entrance, exit_cell, best_idx, extra_draw=None):
    """Detecta la bola, dibuja camino/entrada/salida y el estado sobre el tablero.
    extra_draw(board): dibujo adicional bajo el camino (el laberinto virtual dibuja ahí sus paredes).
    Devuelve el nuevo best_idx (punto más avanzado alcanzado en el camino óptimo)."""
    # 1) Detectar la bola ANTES de dibujar nada en el tablero
    mask = ball_mask(board)
    ys, xs = np.nonzero(mask)
    ball_found = len(xs) > MIN_BALL_PX
    if ball_found:
        bx, by = xs.mean(), ys.mean()                              # centro de la bola
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()    # bounding box de la bola
        cell = (int((by / S - Y0) // CELL), int((bx / S - X0) // CELL))

    if extra_draw is not None:
        extra_draw(board)

    # 2) Dibujar camino óptimo, entrada (verde) y salida (magenta, nunca rojo)
    draw_path(board, path, (120, 220, 120), 6)
    cv2.circle(board, cell_center_px(entrance), 10, (0, 160, 0), 2)
    cv2.circle(board, cell_center_px(exit_cell), 10, (255, 0, 255), 2)

    # 3) Estado
    if not ball_found:
        draw_status(board, "Bola no detectada", (100, 100, 100))
    else:
        cv2.rectangle(board, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 0), 2)   # bounding box (tracker)
        cv2.circle(board, (int(bx), int(by)), 3, (0, 0, 0), -1)                       # centro
        if cell not in graph:
            draw_status(board, "Bola fuera del laberinto", (100, 100, 100))
        elif cell == exit_cell:
            best_idx = len(path) - 1
            draw_status(board, "SALIDA! Laberinto completado", (0, 160, 0))
        elif cell in path:
            idx = path.index(cell)
            progress = int(100 * idx / (len(path) - 1))
            if idx >= best_idx:
                best_idx = idx
                draw_status(board, f"Buen camino  ({progress}%)", (0, 160, 0))
            else:
                draw_status(board, f"Retrocediendo  ({progress}%)", (0, 170, 220))
        else:
            back = bfs_nearest(graph, cell, path)   # vuelta al punto más cercano del camino
            draw_path(board, back, (0, 140, 255), 3)
            draw_status(board, "Camino equivocado: vuelve atras", (255, 0, 255))

    return best_idx


# ---------- Calibración: corrección de la distorsión (calibración offline, P2) ----------
CALIB_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibracion.csv")


class Undistorter:
    """Corrige la distorsión de la lente con los parámetros de calibracion.csv.
    Los mapas de corrección se calculan una sola vez (con el primer frame) y luego
    se aplica cv2.remap en cada frame, que es más rápido que cv2.undistort."""
    def __init__(self, csv_path=CALIB_CSV):
        self.p, self.maps, self.checked = None, None, False
        try:
            with open(csv_path, encoding="utf-8") as f:
                rows = [l.strip().split(",") for l in f.readlines()[1:] if l.strip()]
            self.p = {k: float(v) for k, v in rows}
        except (OSError, ValueError) as e:
            print(f"Calibración: no se pudo leer {csv_path} ({e}). Se sigue sin corregir la distorsión.")
            return
        p = self.p
        self.K = np.array([[p["fx"], 0, p["cx"]], [0, p["fy"], p["cy"]], [0, 0, 1]], np.float64)
        self.dist = np.array([p["k1"], p["k2"], p["p1"], p["p2"], p["k3"]], np.float64)
        self.size = (int(p["ancho"]), int(p["alto"]))
        print(f"Calibración cargada: {self.size[0]}x{self.size[1]}, RMS = {p['rms']:.3f} px")

    def configure(self, cap):
        """Pide a la cámara la resolución a la que se hizo la calibración."""
        if self.p is None:
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Resolución de la cámara: {w}x{h}")

    def _prepare(self, w, h):
        W, H = self.size
        if abs(w / h - W / H) > 0.01:
            print(f"Calibración hecha a {W}x{H}, pero la cámara da {w}x{h} (otra proporción u orientación).\n"
                  "  No se corrige la distorsión: recalibra con imágenes de esta cámara a esta resolución.")
            return
        s = w / W                                    # misma proporción: se escala la matriz K
        K = self.K.copy()
        K[:2] *= s
        # Se mantiene la misma matriz K como matriz nueva: corrige sin deformar los bordes
        # (con alpha=1 el modelo se extrapola fuera de la zona calibrada y las esquinas se pliegan)
        self.maps = cv2.initUndistortRectifyMap(K, self.dist, None, K, (w, h), cv2.CV_16SC2)
        print(f"Corrección de distorsión activa ({w}x{h})")

    def __call__(self, frame):
        if self.p is None:
            return frame
        if not self.checked:
            self.checked = True
            self._prepare(frame.shape[1], frame.shape[0])
        if self.maps is None:
            return frame
        return cv2.remap(frame, self.maps[0], self.maps[1], cv2.INTER_LINEAR)


# ---------- Bucle principal ----------
def main():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara (¿iVCam conectado? ¿índice correcto?)")

    graph, entrance, exit_cell, path = None, None, None, []
    best_idx = 0                     # punto más avanzado alcanzado en el camino óptimo
    frame_count = 0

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

        board = warp_board(frame, pts)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

        # Leer el laberinto: automáticamente tras el calentamiento, o al pulsar 'm'
        frame_count += 1
        if (graph is None and frame_count > WARMUP_FRAMES) or key == ord('m'):
            graph, entrance, exit_cell, path = read_maze(board)
            best_idx = 0
        if key == ord('r'):                          # reiniciar el progreso
            best_idx = 0

        if graph is None:
            draw_status(board, "Estabilizando camara...", (0, 0, 255))
            cv2.imshow("Camara", draw_fps(frame, fps))
            cv2.imshow("Tablero", draw_fps(board, fps))
            continue

        if not path:
            draw_status(board, "No encuentro entrada/salida: pulsa 'm'", (0, 0, 255))
            cv2.imshow("Camara", draw_fps(frame, fps))
            cv2.imshow("Tablero", draw_fps(board, fps))
            continue

        best_idx = play_frame(board, graph, path, entrance, exit_cell, best_idx)

        cv2.imshow("Camara", draw_fps(frame, fps))
        cv2.imshow("Tablero", draw_fps(board, fps))

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
