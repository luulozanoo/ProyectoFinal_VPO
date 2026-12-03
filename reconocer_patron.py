"""
Reconocimiento secuencial (una a una) de un patrón de figuras geométricas.

Figuras: triangulo, cuadrado, circulo, estrella
El patrón es una lista separada por comas ('*' = cualquier figura):
    "triangulo, circulo, estrella, cuadrado"

Funcionamiento:
- Coloca cada figura DENTRO del recuadro central de la pantalla (sin tocar los bordes).
- Al entrar una figura, espera 2 segundos para estabilizarla y luego la registra.
- Muestra "FIGURA REGISTRADA", marca esa posición en verde (correcta) o rojo (incorrecta)
  y espera a que la saques del recuadro.
- Al completar el patrón:
    * Si es CORRECTO: muestra PATRON CORRECTO unos segundos y sale del programa.
    * Si es INCORRECTO: muestra PATRON INCORRECTO unos segundos y reinicia solo.

Uso:
    python reconocer_patron.py --listar
    python reconocer_patron.py --patron "triangulo, circulo, estrella, cuadrado" --camara 1

Teclas:  q = salir | p = nuevo patrón | r = reiniciar | m = espejo | d = ver máscara | b = fijar fondo | s = captura
"""

import argparse
import sys
import time

import cv2
import numpy as np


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

FIGURAS = {"triangulo", "cuadrado", "circulo", "estrella"}
SINONIMOS = {
    "triángulo": "triangulo", "círculo": "circulo", "circunferencia": "circulo",
    "cuadrada": "cuadrado", "rectangulo": "cuadrado", "rectángulo": "cuadrado",
}


# ---------------------------------------------------------------- patrón
def parsear_patron(texto):
    patron = []
    for trozo in texto.split(","):
        trozo = trozo.strip().lower()
        if not trozo:
            continue
        trozo = SINONIMOS.get(trozo, trozo)
        if trozo != "*" and trozo not in FIGURAS:
            raise ValueError(f"No entiendo '{trozo}'. Figuras válidas: {sorted(FIGURAS)} (o '*')")
        patron.append(trozo)
    if not patron:
        raise ValueError("El patrón está vacío")
    return patron


def coincide(esperada, detectada):
    return esperada == "*" or esperada == detectada


# ---------------------------------------------------------------- visión
def clasificar_figura(contorno):
    perimetro = cv2.arcLength(contorno, True)
    area = cv2.contourArea(contorno)
    if perimetro <= 0 or area <= 0:
        return None

    circularidad = 4 * np.pi * area / (perimetro ** 2)
    hull = cv2.convexHull(contorno)
    hull_area = cv2.contourArea(hull)
    if hull_area <= 0:
        return None
    solidez = area / hull_area

    _, _, w, h = cv2.boundingRect(contorno)
    ratio = w / max(h, 1)
    if not (0.45 <= ratio <= 2.2):
        return None

    # Aproximación poligonal adaptada al perímetro
    aprox = cv2.approxPolyDP(contorno, 0.028 * perimetro, True)
    v = len(aprox)

    # 1. Estrella (5 puntas = ~10 vértices, cóncava con solidez media-baja)
    if 0.38 <= solidez <= 0.72 and 7 <= v <= 13 and circularidad < 0.55:
        if 0.65 <= ratio <= 1.5:
            return "estrella"
        return None

    # Las demás figuras son convexas: descartamos manchas o sombras irregulares
    if solidez < 0.84:
        return None

    # 2. Triángulo
    if v == 3:
        return "triangulo"

    # 3. Cuadrado / Rectángulo
    if v == 4:
        # Comprobamos que el área llene bien su caja mínima rotada
        rect_rot = cv2.minAreaRect(contorno)
        area_rect = rect_rot[1][0] * rect_rot[1][1]
        if area_rect > 0 and (area / area_rect) > 0.72:
            return "cuadrado"
        return None

    # 4. Círculo
    if v >= 5 and circularidad > 0.78 and 0.72 <= ratio <= 1.38:
        return "circulo"

    return None


def obtener_roi(frame):
    """Devuelve las coordenadas (x1, y1, x2, y2) de un recuadro central."""
    alto, ancho = frame.shape[:2]
    lado = int(min(alto - 110, ancho - 40) * 0.80)
    lado = max(lado, 180)
    cx, cy = ancho // 2, (alto + 84) // 2
    x1 = max(0, cx - lado // 2)
    y1 = max(84, cy - lado // 2)
    x2 = min(ancho, x1 + lado)
    y2 = min(alto - 30, y1 + lado)
    return x1, y1, x2, y2


def eliminar_sombras(gris):
    """
    Normaliza la iluminación dividiendo la imagen entre su fondo suavizado.
    Las sombras graduales (mano, móvil, luz lateral) se neutralizan dejando
    únicamente los cambios bruscos de contraste propios de las figuras.
    """
    suave = cv2.GaussianBlur(gris, (5, 5), 0)
    # Estimación del mapa de iluminación (kernel impar grande relativo al ROI)
    k = max(31, (min(gris.shape[:2]) // 4) | 1)
    iluminacion = cv2.GaussianBlur(suave, (k, k), 0)
    normalizada = cv2.divide(suave, iluminacion, scale=255)
    return normalizada


def detectar_figura_en_roi(frame, roi_coords, area_min, fondo_gris=None):
    """Detecta la figura principal dentro del recuadro ignorando sombras."""
    x1, y1, x2, y2 = roi_coords
    roi = frame[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    area_roi = rh * rw

    gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Si el usuario fijó un fondo vacío (tecla 'b'), restamos diferencias de iluminación
    if fondo_gris is not None and fondo_gris.shape == gris.shape:
        norm_actual = eliminar_sombras(gris)
        norm_fondo = eliminar_sombras(fondo_gris)
        diff = cv2.absdiff(norm_actual, norm_fondo)
        _, mask_fondo = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
    else:
        mask_fondo = None

    norm = eliminar_sombras(gris)
    kernel = np.ones((3, 3), np.uint8)

    # 1) Umbral adaptativo sobre imagen sin sombras (detecta figuras rellenas)
    mask_adapt = cv2.adaptiveThreshold(
        norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10
    )
    mask_adapt = cv2.morphologyEx(mask_adapt, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_adapt = cv2.morphologyEx(mask_adapt, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)

    # 2) Bordes Canny sobre imagen sin sombras (detecta figuras dibujadas solo con línea)
    mask_canny = cv2.Canny(norm, 50, 140)
    mask_canny = cv2.dilate(mask_canny, kernel, iterations=2)
    mask_canny = cv2.morphologyEx(mask_canny, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)

    candidatas = [m for m in (mask_fondo, mask_adapt, mask_canny) if m is not None]
    mejor = None
    mascara_usada = mask_adapt
    margen_borde = 6  # Píxeles de margen para descartar manos/sombras que entran desde fuera

    for mascara in candidatas:
        # RETR_EXTERNAL evita detectar agujeros internos o dobles bordes
        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contornos:
            area = cv2.contourArea(c)
            if area < area_min or area > 0.65 * area_roi:
                continue

            bx, by, bw, bh = cv2.boundingRect(c)
            # Descarta cualquier contorno que toque los bordes del recuadro (manos, sombras externas)
            if (
                bx <= margen_borde
                or by <= margen_borde
                or (bx + bw) >= (rw - margen_borde)
                or (by + bh) >= (rh - margen_borde)
            ):
                continue

            figura = clasificar_figura(c)
            if figura is None:
                continue

            m = cv2.moments(c)
            if m["m00"] == 0:
                continue

            # Priorizamos la figura más centrada y con buen tamaño
            cx_local = m["m10"] / m["m00"]
            cy_local = m["m01"] / m["m00"]
            dist_centro = np.hypot(cx_local - rw / 2, cy_local - rh / 2)
            puntuacion = area / (1.0 + 0.01 * dist_centro)

            if mejor is None or puntuacion > mejor["puntuacion"]:
                c_global = c + np.array([[[x1, y1]]])
                mejor = {
                    "figura": figura,
                    "contorno": c_global,
                    "area": area,
                    "puntuacion": puntuacion,
                    "centro": (int(cx_local) + x1, int(cy_local) + y1),
                }
                mascara_usada = mascara

        if mejor is not None:
            break

    return mejor, mascara_usada


# ---------------------------------------------------------------- cámara (IVCam)
def abrir_camara(indice, ancho, alto):
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(indice, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(10):
                cap.read()
            return cap
        cap.release()
    return None


def listar_camaras(maximo=6):
    print("Buscando cámaras (IVCam suele ser el índice 1 o 2)...")
    for i in range(maximo):
        cap = abrir_camara(i, 640, 480)
        if cap is None:
            continue
        ok, frame = cap.read()
        if ok and frame is not None:
            print(f"  índice {i}: OK ({frame.shape[1]}x{frame.shape[0]})")
            cv2.imshow(f"camara {i}", frame)
            cv2.waitKey(1500)
            cv2.destroyAllWindows()
        cap.release()


# ---------------------------------------------------------------- dibujo
VERDE, ROJO, GRIS, AMARILLO = (0, 170, 0), (0, 0, 210), (90, 90, 90), (0, 220, 255)


def texto_con_borde(img, texto, pos, escala=0.6):
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), 4)
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, (255, 255, 255), 2)


def dibujar(frame, roi_coords, det, mascara, ver_debug, registradas, patron, fase, mensaje, progreso_espera, restante):
    salida = frame.copy()
    alto, ancho = salida.shape[:2]
    n = len(patron)
    pos_actual = len(registradas)
    x1, y1, x2, y2 = roi_coords

    # Recuadro guía donde se coloca la figura
    color_roi = AMARILLO if fase == "esperando" else GRIS
    cv2.rectangle(salida, (x1, y1), (x2, y2), color_roi, 2)

    # Contorno de la figura detectada
    if det is not None and fase == "esperando":
        color_contorno = AMARILLO if restante > 0 else VERDE
        cv2.drawContours(salida, [det["contorno"]], -1, color_contorno, 3)
        cx, cy = det["centro"]
        texto_con_borde(salida, det["figura"], (cx - 40, cy), 0.65)

    # Miniatura de la máscara binaria (tecla 'd')
    if ver_debug and mascara is not None:
        mini = cv2.resize(mascara, (140, 140))
        mini_bgr = cv2.cvtColor(mini, cv2.COLOR_GRAY2BGR)
        salida[92:232, ancho - 150:ancho - 10] = mini_bgr
        cv2.rectangle(salida, (ancho - 150, 92), (ancho - 10, 232), AMARILLO, 1)

    # Estado de cada posición del patrón
    estados = [
        coincide(patron[i], registradas[i]) if i < pos_actual else None
        for i in range(n)
    ]

    # Barra superior
    cv2.rectangle(salida, (0, 0), (ancho, 84), (30, 30, 30), -1)
    cv2.putText(salida, "Patron:", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    x = 90
    for i, (esperada, est) in enumerate(zip(patron, estados)):
        fondo = GRIS if est is None else (VERDE if est else ROJO)
        etiqueta = f"{i + 1}.{esperada}"
        (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(salida, (x, 14), (x + tw + 14, 14 + th + 14), fondo, -1)
        if i == pos_actual and fase == "esperando":
            cv2.rectangle(salida, (x, 14), (x + tw + 14, 14 + th + 14), AMARILLO, 2)
        cv2.putText(salida, etiqueta, (x + 7, 14 + th + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        x += tw + 22

    reg_txt = ", ".join(registradas) or "(ninguna)"
    cv2.putText(salida, f"Registradas: {reg_txt}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, AMARILLO, 1)

    # Barra de progreso (amarilla durante los 2s de espera, verde al confirmar)
    if fase == "esperando" and progreso_espera > 0:
        color_barra = AMARILLO if restante > 0 else VERDE
        cv2.rectangle(salida, (0, 80), (int(ancho * min(progreso_espera, 1.0)), 84), color_barra, -1)

    # Ayuda inferior
    if fase == "esperando":
        if restante > 0:
            texto_con_borde(salida, f"Manten quieta la figura... ({restante:.1f}s)", (10, alto - 10), 0.58)
        elif progreso_espera >= 1.0:
            texto_con_borde(salida, "Leyendo figura...", (10, alto - 10), 0.58)
        else:
            texto_con_borde(salida, f"Pon la figura {pos_actual + 1} de {n} en el recuadro", (10, alto - 10), 0.58)
    elif fase == "retirar":
        texto_con_borde(salida, "Retira la figura del recuadro para continuar", (10, alto - 10), 0.58)

    # Banner central
    if mensaje:
        texto, color = mensaje
        (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 3)
        y0 = alto // 2
        cv2.rectangle(salida, (0, y0 - th - 22), (ancho, y0 + 22), color, -1)
        cv2.putText(salida, texto, ((ancho - tw) // 2, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 3)

    return salida


# ---------------------------------------------------------------- main
def modo_camara(args, patron, patron_txt):
    cap = abrir_camara(args.camara, args.ancho, args.alto)
    if cap is None:
        sys.exit(f"No se pudo abrir la cámara {args.camara}. Prueba con --listar y abre antes IVCam.")

    fase = "esperando"                     # esperando | registrada | retirar | veredicto
    registradas = []
    fig_prev, racha, vacios = None, 0, 0
    inicio_espera, sin_fig = None, 0
    mensaje, hasta = None, 0.0
    patron_correcto = False
    espejo = args.espejo
    ver_debug = False
    fondo_gris = None
    fallos = 0
    print(f"Patrón: {patron_txt}")
    print("q = salir | p = nuevo patrón | r = reiniciar | m = espejo | d = ver máscara | b = fijar fondo | s = captura")

    def reiniciar():
        nonlocal fase, registradas, fig_prev, racha, vacios, inicio_espera, sin_fig, mensaje, patron_correcto
        fase, registradas, fig_prev, racha, vacios = "esperando", [], None, 0, 0
        inicio_espera, sin_fig, mensaje, patron_correcto = None, 0, None, False

    fps_counter = FPSCounter()
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            fallos += 1
            if fallos > 30:
                print("Se perdió la conexión con la cámara (¿IVCam desconectado?).")
                break
            continue
        fallos = 0
        fps = fps_counter.tick()
        if espejo:
            frame = cv2.flip(frame, 1)

        n = len(patron)
        roi_coords = obtener_roi(frame)
        det, mascara = detectar_figura_en_roi(frame, roi_coords, args.area_min, fondo_gris)
        fig_actual = det["figura"] if det is not None else None

        progreso_espera, restante = 0.0, 0.0

        if fase == "registrada":
            if time.time() >= hasta:
                fase, mensaje, vacios = "retirar", None, 0

        elif fase == "veredicto":
            if time.time() >= hasta:
                if patron_correcto:
                    break
                reiniciar()

        elif fase == "retirar":
            vacios = vacios + 1 if fig_actual is None else 0
            if vacios >= args.frames_vacio:
                fase, fig_prev, racha, vacios = "esperando", None, 0, 0
                inicio_espera, sin_fig = None, 0

        else:  # esperando
            if fig_actual is not None:
                sin_fig = 0
                if inicio_espera is None:
                    inicio_espera = time.time()

                transcurrido = time.time() - inicio_espera
                if transcurrido < args.espera:
                    progreso_espera = transcurrido / args.espera
                    restante = args.espera - transcurrido
                    fig_prev, racha = None, 0
                else:
                    progreso_espera = 1.0
                    restante = 0.0
                    if fig_actual == fig_prev:
                        racha += 1
                    else:
                        fig_prev, racha = fig_actual, 1

                    if racha >= args.frames:
                        pos = len(registradas)
                        es_ok = coincide(patron[pos], fig_actual)
                        registradas.append(fig_actual)
                        estado_txt = "CORRECTA" if es_ok else "INCORRECTA"
                        print(f"  [{pos + 1}/{n}] Figura registrada: {fig_actual} ({estado_txt})")

                        fig_prev, racha, inicio_espera = None, 0, None

                        if len(registradas) == n:
                            aciertos = [coincide(e, d) for e, d in zip(patron, registradas)]
                            if all(aciertos):
                                patron_correcto = True
                                mensaje = ("PATRON CORRECTO", VERDE)
                                print(">>> PATRON CORRECTO:", ", ".join(registradas))
                            else:
                                patron_correcto = False
                                mensaje = ("PATRON INCORRECTO", ROJO)
                                print(">>> PATRON INCORRECTO")
                                print("    esperado  :", ", ".join(patron))
                                print("    registrado:", ", ".join(registradas))
                            fase, hasta = "veredicto", time.time() + args.segundos
                        else:
                            mensaje = (f"FIGURA REGISTRADA: {fig_actual}", VERDE if es_ok else ROJO)
                            fase, hasta = "registrada", time.time() + args.segundos_figura
            else:
                sin_fig += 1
                fig_prev, racha = None, 0
                if sin_fig >= 5:
                    inicio_espera = None
                elif inicio_espera is not None:
                    transcurrido = time.time() - inicio_espera
                    progreso_espera = min(transcurrido / args.espera, 1.0)
                    restante = max(args.espera - transcurrido, 0.0)

        salida = dibujar(
            frame, roi_coords, det, mascara, ver_debug,
            registradas, patron, fase, mensaje, progreso_espera, restante
        )
        cv2.imshow("Reconocimiento de patron", draw_fps(salida, fps))

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            break
        if tecla == ord("r"):
            reiniciar()
        if tecla == ord("m"):
            espejo = not espejo
            fondo_gris = None
        if tecla == ord("d"):
            ver_debug = not ver_debug
        if tecla == ord("b"):
            x1, y1, x2, y2 = roi_coords
            fondo_gris = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            print("Fondo de referencia guardado (pulsa 'b' de nuevo con el recuadro vacío para actualizar).")
        if tecla == ord("s"):
            cv2.imwrite("captura.png", salida)
            print("Guardado captura.png")
        if tecla == ord("p"):
            nuevo = input("Nuevo patrón (ej: triangulo, circulo, estrella, cuadrado): ")
            try:
                patron, patron_txt = parsear_patron(nuevo), nuevo
                reiniciar()
            except ValueError as e:
                print(e)

    cap.release()
    cv2.destroyAllWindows()
    return patron_correcto                 # True si se ha desbloqueado (lo usa main.py)


def main():
    ap = argparse.ArgumentParser(description="Reconoce un patrón de figuras una a una.")
    ap.add_argument("--patron", help='Ej: "triangulo, circulo, estrella, cuadrado"')
    ap.add_argument("--camara", type=int, default=1, help="Índice de la cámara (IVCam suele ser 1 o 2)")
    ap.add_argument("--listar", action="store_true", help="Muestra las cámaras disponibles y sale")
    ap.add_argument("--espejo", action="store_true", help="Voltea la imagen horizontalmente")
    ap.add_argument("--ancho", type=int, default=640)
    ap.add_argument("--alto", type=int, default=480)
    ap.add_argument("--area-min", type=int, default=1200, help="Área mínima en píxeles de una figura")
    ap.add_argument("--espera", type=float, default=2.0, help="Segundos de espera antes de leer la figura")
    ap.add_argument("--frames", type=int, default=8, help="Frames seguidos para confirmar tras la espera")
    ap.add_argument("--frames-vacio", type=int, default=6, help="Frames sin figura para pasar a la siguiente")
    ap.add_argument("--segundos-figura", type=float, default=1.2, help="Segundos de 'FIGURA REGISTRADA'")
    ap.add_argument("--segundos", type=float, default=3.0, help="Segundos del veredicto final")
    args = ap.parse_args()

    if args.listar:
        listar_camaras()
        return

    if args.patron:
        try:
            patron = parsear_patron(args.patron)
        except ValueError as e:
            sys.exit(str(e))
    else:
        print("Figuras:", ", ".join(sorted(FIGURAS)))
        while True:
            args.patron = input("Escribe el patrón (ej: triangulo, circulo, estrella, cuadrado): ")
            try:
                patron = parsear_patron(args.patron)
                break
            except ValueError as e:
                print(e)

    modo_camara(args, patron, args.patron)


if __name__ == "__main__":
    main()