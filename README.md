# Sistema de Visión Clásica: Autenticación Geométrica y Laberinto Interactivo en Realidad Aumentada

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8.0-green.svg)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![ICAI](https://img.shields.io/badge/Universidad%20Pontificia%20Comillas-ICAI-003366.svg)](https://www.comillas.edu/)

Proyecto Final de **Visión por Ordenador I** (3º de Ingeniería Matemática – Curso 2026/27, Escuela Técnica Superior de Ingeniería ICAI).

El sistema implementa una arquitectura integral de **visión por ordenador clásica en tiempo real** (sin modelos de *Deep Learning*) que utiliza la cámara de un smartphone conectada al ordenador mediante **iVCam** como sensor óptico de entrada. La aplicación combina un **bloque de control de acceso biométrico-geométrico** mediante reconocimiento secuencial de figuras con un **sistema interactivo de seguimiento y navegación asistida** sobre un laberinto físico o generado en Realidad Aumentada.

---

## Tabla de Contenidos
1. [Arquitectura del Sistema](#-arquitectura-del-sistema)
2. [Estructura del Repositorio](#-estructura-del-repositorio)
3. [Fundamento Técnico de los Módulos](#-fundamento-técnico-de-los-módulos)
4. [Requisitos Hardware y Software](#-requisitos-hardware-y-software)
5. [Guía de Instalación y Ejecución](#-guía-de-instalación-y-ejecución)
6. [Controles Interactivos por Teclado](#-controles-interactivos-por-teclado)
7. [Contacto y Autores](#-contacto-y-autores)
8. [Licencia](#-licencia)

---

## Arquitectura del Sistema

El flujo de ejecución está orquestado por `main.py` y se divide en tres etapas claramente diferenciadas: una fase previa de calibración *offline* y dos bloques encadenados en tiempo real.

```text
[Calibración Offline] ──► Parámetros Intrínsecos (K), Distorsión (d) y RMS = 0.383 px
                                                │
                                                ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│  1. BLOQUE DE SEGURIDAD (reconocer_patron.py)                                     │
│     Captura iVCam ─► ROI Central ─► Normalización Sombras ─► Cascada Binarización │
│     ─► Clasificador Geométrico ─► FSM 4 Estados (2.0 s) ─► ¿Secuencia Válida?     │
└───────────────────────────────────────────────┬───────────────────────────────────┘
                                                │ SÍ (Desbloqueo)
                                                ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│  2. BLOQUE DE JUEGO Y TRACKING (laberynth.py / laberinto_virtual.py)              │
│     4 Marcadores Azules ─► Homografía Cenital (M) ─► Bola Amarilla (HSV) + BBox   │
│     ─► Grafo 9×6 y Ruta Óptima (BFS) ─► Asistente en Vivo + Proyección AR (M⁻¹)   │
└───────────────────────────────────────────────────────────────────────────────────┘
```

---

## Estructura del Repositorio

| Archivo | Descripción y Responsabilidad |
| :--- | :--- |
| `main.py` | **Orquestador principal.** Gestiona los argumentos de línea de comandos, lanza el bloqueo de seguridad y da paso al modo de laberinto seleccionado (`fisico` o `virtual`). |
| `reconocer_patron.py` | **Sistema de seguridad.** Detecta y clasifica figuras geométricas (`triangulo`, `circulo`, `estrella`, `cuadrado`) una a una dentro de una ROI central mediante invariantes geométricos y una máquina de estados finitos. |
| `laberynth.py` | **Laberinto físico y motor de visión.** Rectifica el tablero A4 mediante homografía, reconstruye el grafo de paredes a partir de la imagen impresa, calcula rutas óptimas con BFS y rastrea la bola amarilla en tiempo real (bounding box y centro). Incluye la corrección de distorsión (`Undistorter`) a partir de `calibracion.csv`. |
| `laberinto_virtual.py` | **Modo Realidad Aumentada (AR).** Genera laberintos aleatorios perfectos mediante búsqueda en profundidad (DFS) y proyecta sus paredes virtuales tanto en el tablero rectificado como sobre la imagen original de la cámara usando la homografía inversa ($M^{-1}$). |
| `calibracion_camara.ipynb` | **Calibración *offline*.** Cuaderno de Jupyter con el pipeline completo de calibración mediante patrón de ajedrez (Zhang) a partir de las capturas de iVCam y cálculo del error de reproyección RMS. Guarda los parámetros en `calibracion.csv`. |
| `calibracion.csv` | **Parámetros de calibración.** $K$, coeficientes de distorsión, resolución (1280×720) y RMS; los lee `Undistorter` al arrancar. |
| `LICENSE` | Licencia MIT del proyecto. |

---

## Fundamento Técnico de los Módulos

### 1. Calibración Offline de la Cámara (`calibracion_camara.ipynb`)
Antes de la ejecución en tiempo real se caracterizó la óptica del smartphone (conectado por iVCam) empleando un tablero de ajedrez plano de **$10 \times 7$ esquinas internas** con paso físico $\Delta x = \Delta y = 20\text{ mm}$ (15 capturas a $1280 \times 720$ con iVCam). Las esquinas detectadas con `cv2.findChessboardCorners` se refinaron a precisión subpíxel mediante `cv2.cornerSubPix` (ventana $11 \times 11$, $\varepsilon = 0.01$) para estimar los parámetros con `cv2.calibrateCamera` (flags `CALIB_FIX_K2 | CALIB_FIX_K3`, para evitar que el polinomio radial se dispare en los bordes):

| Parámetro | Valores Obtenidos (OpenCV 4.8.0) | Interpretación |
| :--- | :--- | :--- |
| **Matriz Intrínseca ($K$)** | $f_x = 490.99\text{ px}, \quad f_y = 491.71\text{ px}$<br>$c_x = 640.37\text{ px}, \quad c_y = 362.66\text{ px}$ | Distancias focales homogéneas y punto principal bien centrado. |
| **Coeficientes de Distorsión ($d$)** | $k_1 = 0.0303, \quad k_2 = k_3 = 0$ (fijados)<br>$p_1 = 0.0029, \quad p_2 = 0.0012$ | Distorsión radial leve y componente tangencial despreciable. |
| **Error de Reproyección (RMS)** | **`0.383 píxeles`** | Error subpíxel ($< 1\text{ px}$), validando la precisión geométrica. |

En tiempo real, `Undistorter` fija la captura a $1280 \times 720$, construye una sola vez el mapa de corrección (`cv2.initUndistortRectifyMap` con la misma $K$) y aplica `cv2.remap` a cada fotograma.

### 2. Autenticación Secuencial por Patrones (`reconocer_patron.py`)
* **Normalización Anti-Sombras:** Sobre una región de interés (ROI) cuadrada central (80 % del área útil), se divide la imagen en escala de grises entre una estimación suavizada de su campo de iluminación (`cv2.divide`), neutralizando sombras proyectadas por la mano o focos laterales.
* **Segmentación en Cascada:** Evalúa secuencialmente resta de fondo opcional (tecla `b`), umbralización adaptativa gaussiana (figuras rellenas) y detección de bordes Canny con cierre morfológico (figuras delineadas), descartando cualquier contorno que toque los bordes de la ROI.
* **Clasificación por Invariantes Geométricos:** Tras simplificar los contornos con Douglas-Peucker (`cv2.approxPolyDP`, $\varepsilon = 0.028 \cdot P$), cada candidato se clasifica según su número de vértices ($v$), relación de aspecto, circularidad isoperimétrica ($C = \frac{4\pi A}{P^2}$) y solidez ($S = \frac{A}{A_{\text{hull}}}$):
  * **Estrella:** Forma cóncava ($0.38 \le S \le 0.72$) con $7 \le v \le 13$ y $C < 0.55$.
  * **Triángulo:** Polígono convexo ($S \ge 0.84$) con $v = 3$.
  * **Cuadrado:** Polígono convexo ($S \ge 0.84$) con $v = 4$ y ocupación $> 72\%$ de su caja mínima rotada (`cv2.minAreaRect`).
  * **Círculo:** Contorno convexo ($S \ge 0.84$) con $v \ge 5$ y circularidad $C > 0.78$.
* **Decodificador FSM (área mínima de figura: 1200 px²):** Máquina de estados finitos (`esperando` $\rightarrow$ `registrada` $\rightarrow$ `retirar` $\rightarrow$ `veredicto`) que exige **2.0 s** de estabilización continua y **8 frames** consecutivos para registrar cada figura, obligando a retirarla (**6 frames** vacíos) antes de leer la siguiente.

### 3. Laberinto Físico y Realidad Aumentada (`laberynth.py` y `laberinto_virtual.py`)
* **Rectificación Perspectiva:** Localiza 4 marcadores azules en las esquinas de una hoja DIN A4 ($297 \times 210\text{ mm}$) segmentados en HSV ($H \in [95,130]$, $S \ge 60$, $V \ge 80$) y localizados con componentes conexas (`cv2.connectedComponentsWithStats`), uno por cuadrante, aplicando una transformación perspectiva (`cv2.warpPerspective`) a escala $S = 2\text{ px/mm}$ ($594 \times 420\text{ px}$).
* **Reconstrucción de Grafo y Copiloto BFS:** En modo físico, extrae las paredes mediante umbralización adaptativa gaussiana (bloque 51, $C = 15$), descarta los píxeles saturados ($S > 110$, para no confundir la bola ni los marcadores con una pared) y limpia con apertura morfológica. Un tramo se considera pared si más del 60 % de su banda está ocupada (`WALL_THR = 0.6`). Construye el grafo de conectividad de la rejilla de $9 \times 6$ celdas ($25\text{ mm}$ de lado), identifica automáticamente la entrada (`S`) y la salida abierta, y calcula en tiempo real la ruta más corta mediante **Búsqueda en Anchura (BFS)**, mostrando una ruta naranja de retorno si el jugador se desvía.
* **Seguimiento de la Bola:** Suavizado gaussiano, umbral HSV del amarillo ($H \in [18,35]$, $S \ge 100$, $V \ge 100$, mínimo 50 px) y *bounding box* con su centro, que se asigna a una casilla del grafo.
* **Proyección Inversa en AR:** En modo virtual, `laberinto_virtual.py` genera un laberinto aleatorio perfecto mediante DFS y transforma los segmentos de pared al plano oblicuo de la cámara original multiplicando por la matriz de homografía inversa $M^{-1}$ (`cv2.perspectiveTransform`).
* **Monitorización en Tiempo Real:** Todos los módulos incrustan en pantalla la tasa de refresco suavizada mediante media móvil exponencial (`FPSCounter`).

---

## Requisitos Hardware y Software

### Hardware Necesario
1. **Cámara / Smartphone:** Teléfono móvil ejecutando **iVCam** (conectado por USB o Wi-Fi al PC) o webcam estándar.
2. **Tablero de Juego (DIN A4):** Hoja impresa con 4 marcadores cuadrados azules centrados en las coordenadas `(14, 14)`, `(283, 14)`, `(283, 196)` y `(14, 196)` mm (con laberinto impreso para el modo físico o solo el marco exterior para el modo virtual).
3. **Móvil a rastrear:** Bola o canica de color **amarillo** saturado (diámetro recomendado $\approx 15\text{–}20\text{ mm}$).
4. **Tarjetas de Autenticación:** Figuras geométricas (triángulo, círculo, estrella y cuadrado) dibujadas o impresas sobre fondo claro.

### Dependencias Software
* Python 3.9 o superior
* `opencv-python` ($\ge 4.8.0$)
* `numpy`

---

## Guía de Instalación y Ejecución

### 1. Clonar el repositorio e instalar dependencias
```bash
git clone [https://github.com/luulozanoo/ProyectoFinal_VPO.git](https://github.com/luulozanoo/ProyectoFinal_VPO.git)
cd ProyectoFinal_VPO
pip install opencv-python numpy
```

### 2. Verificar el índice de la cámara (iVCam)
Conecta iVCam antes de arrancar. Si desconoces qué índice numérico le ha asignado Windows/macOS (habitualmente `1` o `2`), puedes listar y previsualizar las cámaras disponibles con:
```bash
python reconocer_patron.py --listar
```

### 3. Ejecutar el sistema completo (`main.py`)
* **Ejecución estándar (desbloqueo por patrón + menú de selección de laberinto):**
  ```bash
  python main.py
  ```
* **Arrancar directamente un modo específico tras el desbloqueo:**
  ```bash
  python main.py fisico --camara 1
  python main.py virtual --camara 1
  ```
* **Personalizar la clave de acceso o activar el modo espejo:**
  ```bash
  python main.py virtual --patron "estrella, circulo, cuadrado, triangulo" --espejo
  ```
* **Modo de depuración rápida (saltar el desbloqueo inicial):**
  ```bash
  python main.py virtual --sin-desbloqueo
  ```

### 4. Ejecución individual de módulos (opcional)
```bash
# Probar únicamente el sistema de seguridad
python reconocer_patron.py --patron "triangulo, circulo, estrella, cuadrado" --camara 1

```

---

## Controles Interactivos por Teclado

| Módulo | Tecla | Acción |
| :--- | :---: | :--- |
| **Seguridad**<br>(`reconocer_patron.py`) | `d` | Activa/desactiva la miniatura de la máscara binaria en tiempo real. |
| | `b` | Captura el fondo vacío de la ROI para activar la sustracción de iluminación. |
| | `r` | Reinicia manualmente la secuencia registrada. |
| | `p` | Permite introducir una nueva secuencia clave desde la consola. |
| | `m` | Activa/desactiva el volteo horizontal (modo espejo). |
| | `s` | Guarda una captura de pantalla (`captura.png`). |
| | `q` | Cierra la aplicación. |
| **Laberinto Físico**<br>(`laberynth.py`) | `m` | Fuerza una nueva lectura de las paredes, entrada y salida del tablero. |
| | `r` | Reinicia el porcentaje de progreso del recorrido. |
| | `q` | Sale del juego. |
| **Laberinto Virtual**<br>(`laberinto_virtual.py`) | `n` | Genera un nuevo laberinto aleatorio mediante DFS. |
| | `r` | Reinicia el progreso en el laberinto actual. |
| | `q` | Sale del juego. |

---

## Contacto y Autores

Proyecto desarrollado por alumnos de 3º de Ingeniería Matemática en la **Universidad Pontificia Comillas (ICAI)**:

| Autor/a | Rol / GitHub | Contacto |
| :--- | :--- | :--- |
| **Lucía Lozano** | [@luulozanoo](https://github.com/luulozanoo) | lucia.lozano110@gmail.com
| **Gonzalo Velasco** | [@Gvlucas](https://github.com/Gvlucas/) 

* **Repositorio oficial:** [https://github.com/luulozanoo/ProyectoFinal_VPO](https://github.com/luulozanoo/ProyectoFinal_VPO)
* **Asignatura:** Visión por Ordenador I – Departamento de Telemática y Computación (ICAI).

---

## Licencia

Este proyecto se distribuye bajo los términos de la **Licencia MIT**. Consulta el archivo [LICENSE](LICENSE) para más detalles.
