import cv2
import numpy as np
from typing import Optional, List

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

# Misma lógica que en la P3 (vecindad en cruz), vectorizada para tiempo real
def custom_dilate(img):
    padded = np.pad(img, 1)
    return np.maximum.reduce([padded[1:-1, 1:-1], padded[:-2, 1:-1], padded[2:, 1:-1],
                              padded[1:-1, :-2], padded[1:-1, 2:]])

def custom_erode(img):
    padded = np.pad(img, 1)
    return np.minimum.reduce([padded[1:-1, 1:-1], padded[:-2, 1:-1], padded[2:, 1:-1],
                              padded[1:-1, :-2], padded[1:-1, 2:]])

cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise RuntimeError("No se pudo abrir la cámara (¿iVCam conectado? ¿índice correcto?)")

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Resolución: {frame_width}x{frame_height}")

# Rojo: dos rangos de tono
lower1 = np.array([0, 120, 70])
upper1 = np.array([10, 255, 255])
lower2 = np.array([170, 120, 70])
upper2 = np.array([180, 255, 255])

while True:
    ret, frame = cap.read()
    if not ret:
        print("No llega imagen de la cámara")
        break

    _, blurred = gaussian_blur(frame, sigma=2, filter_shape=[11, 11])
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower1, upper1) + cv2.inRange(hsv, lower2, upper2)
    mask = custom_dilate(custom_erode(mask))   # apertura
    mask = custom_erode(custom_dilate(mask))   # cierre

    # Detección de la bola: contorno más grande
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        (x, y), r = cv2.minEnclosingCircle(c)
        if r > 8:
            cv2.circle(frame, (int(x), int(y)), int(r), (0, 255, 0), 2)
            cv2.circle(frame, (int(x), int(y)), 3, (255, 0, 0), -1)

    cv2.imshow("Camara", frame)
    cv2.imshow("Mascara", mask)
    if cv2.waitKey(1) & 0xFF == ord('q'):   # q para salir
        break

cap.release()
cv2.destroyAllWindows()
