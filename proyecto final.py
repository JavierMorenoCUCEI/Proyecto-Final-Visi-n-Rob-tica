#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Proyecto Final - Procesamiento Digital de Imágenes (PDI)
=========================================================
Programa único controlado por un menú en Tkinter.

  * Modo Tiempo Real (webcam): 8 módulos. Se sale de cada uno con la tecla 'q'
    y se vuelve al menú sin cerrar la aplicación.
  * Modo Imágenes Estáticas: 3 módulos que piden las imágenes con el
    explorador de archivos del sistema.

Dependencias:
    pip install opencv-python numpy matplotlib scikit-image
(tkinter viene con Python; en Linux: sudo apt install python3-tk)
"""

import sys
from contextlib import contextmanager
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np

import matplotlib
matplotlib.use("TkAgg")  # Las figuras se incrustan en ventanas Tk (sin bloquear el menú)
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

try:
    from skimage.transform import hough_line, hough_line_peaks
    HAY_SKIMAGE = True
except ImportError:  # Se avisa al usuario cuando intente abrir el módulo de Hough
    HAY_SKIMAGE = False


# =============================================================================
# UTILIDADES COMUNES
# =============================================================================
TIPOS_IMAGEN = [("Imágenes", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
                ("Todos los archivos", "*.*")]

# Kernels de Sobel compartidos por varios módulos
HX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
HY = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)


def nada(_valor):
    """Callback vacío requerido por createTrackbar."""
    pass


def aviso(mensaje):
    """Alerta no bloqueante para el programa (en lugar de lanzar excepciones)."""
    messagebox.showwarning("Aviso", mensaje)


def cerrar_ventana(nombre):
    """Cierra una ventana de OpenCV si existe, sin lanzar error si no."""
    try:
        cv2.destroyWindow(nombre)
    except cv2.error:
        pass


def abrir_camara(ancho, alto, indice=0):
    """Abre la webcam. Devuelve None (y avisa) si no se puede."""
    cap = None
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(indice)
    if not cap.isOpened():
        cap.release()
        aviso("No se detectó la webcam.\nRevisa que esté conectada, que no la "
              "use otra aplicación y que los permisos de cámara estén activos.")
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
    return cap


@contextmanager
def camara(ancho, alto):
    """
    Context manager: garantiza cap.release() y cv2.destroyAllWindows()
    al salir del módulo (con 'q', por error o por cámara no disponible).
    Entrega None si la cámara no pudo abrirse.
    """
    cap = abrir_camara(ancho, alto)
    try:
        yield cap
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


def pedir_imagen(titulo):
    """Abre el explorador de archivos. Devuelve la ruta o None si se cancela."""
    ruta = filedialog.askopenfilename(title=titulo, filetypes=TIPOS_IMAGEN)
    return ruta or None


def leer_imagen(ruta):
    """
    Lee una imagen a color (BGR). Usa imdecode para soportar rutas con acentos
    o caracteres especiales (cv2.imread falla con ellas en Windows).
    """
    try:
        img = cv2.imdecode(np.fromfile(ruta, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        img = None
    if img is None:
        aviso(f"No se pudo leer la imagen:\n{ruta}")
    return img


def cargar_imagen(titulo):
    """Pide una imagen y la lee. Devuelve None si el usuario cancela o falla."""
    ruta = pedir_imagen(titulo)
    if not ruta:
        return None
    return leer_imagen(ruta)


def mostrar_figura(root, fig, titulo):
    """Muestra una figura de Matplotlib en una ventana Tk independiente."""
    top = tk.Toplevel(root)
    top.title(titulo)
    canvas = FigureCanvasTkAgg(fig, master=top)
    canvas.draw()
    NavigationToolbar2Tk(canvas, top).update()
    canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)


def sobel_binario(gray, umbral=50):
    """Magnitud de Sobel |Gx|+|Gy| umbralizada (usada en varios módulos)."""
    sx = cv2.filter2D(gray, cv2.CV_32F, HX)
    sy = cv2.filter2D(gray, cv2.CV_32F, HY)
    mag = cv2.convertScaleAbs(np.abs(sx) + np.abs(sy))
    return cv2.inRange(mag, umbral, 255)


def mascara_gaussiana(shape, cutoff):
    """Máscara gaussiana centrada (para usar con fftshift). shape = (filas, cols)."""
    filas, cols = shape
    y = np.arange(filas) - filas // 2
    x = np.arange(cols) - cols // 2
    X, Y = np.meshgrid(x, y)
    return np.exp(-(X ** 2 + Y ** 2) / (2.0 * cutoff ** 2)).astype(np.float32)


def poner_texto(img, texto, y=20):
    """Texto de ayuda sobre una imagen."""
    cv2.putText(img, texto, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 255, 255), 1, cv2.LINE_AA)


# =============================================================================
# MODO TIEMPO REAL (WEBCAM)
# =============================================================================

# -----------------------------------------------------------------------------
# 1. Fundamentos del PDI: transformaciones afines
# -----------------------------------------------------------------------------
def modulo_fundamentos():
    with camara(320, 240) as cap:
        if cap is None:
            return

        win_orig, win_dst = "Figura 1 - Original", "Figura 2 - Transformada"
        cv2.namedWindow(win_dst)
        cv2.createTrackbar('theta', win_dst, 0, 360, nada)
        cv2.createTrackbar('tx', win_dst, 200, 400, nada)
        cv2.createTrackbar('ty', win_dst, 200, 400, nada)
        cv2.createTrackbar('s', win_dst, 100, 200, nada)

        dst_w, dst_h = 720, 640

        while True:
            ret, src = cap.read()
            if not ret:
                aviso("No se pudo leer un fotograma de la cámara.")
                break

            src = cv2.resize(src, (320, 240))
            gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
            cx, cy = gray.shape[1] / 2, gray.shape[0] / 2  # Centro de la imagen

            # 1. Parámetros desde los trackbars
            angle = np.radians(cv2.getTrackbarPos('theta', win_dst))
            tx = cv2.getTrackbarPos('tx', win_dst) - 200
            ty = cv2.getTrackbarPos('ty', win_dst) - 200
            scale = max(cv2.getTrackbarPos('s', win_dst) / 100.0, 0.1)

            # 2. Matrices 3x3 en coordenadas homogéneas
            T_origin = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], np.float32)
            S = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]], np.float32)
            c, s = np.cos(angle), np.sin(angle)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
            T_final = np.array([[1, 0, tx + dst_w // 2],
                                [0, 1, ty + dst_h // 2],
                                [0, 0, 1]], np.float32)

            # 3. Composición: M = T_final * R * S * T_origin
            M = (T_final @ R @ S @ T_origin)[:2, :]  # warpAffine pide 2x3

            # 4. Transformación
            dst = cv2.warpAffine(gray, M, (dst_w, dst_h), flags=cv2.INTER_LINEAR)

            cv2.imshow(win_orig, gray)
            cv2.imshow(win_dst, dst)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break


# -----------------------------------------------------------------------------
# 2. Histogramas: contraste/brillo, auto-contraste, ecualización, alpha blending
# -----------------------------------------------------------------------------
def dibujar_histograma(img_gray, color=(255, 255, 255), alto=150, ancho=256):
    """Devuelve una imagen BGR con el histograma de una imagen en grises."""
    hist = cv2.calcHist([img_gray], [0], None, [256], [0, 256]).flatten()
    cv2.normalize(hist, hist, 0, alto, cv2.NORM_MINMAX)
    canvas = np.zeros((alto, ancho, 3), dtype=np.uint8)
    for i in range(1, 256):
        cv2.line(canvas, (i - 1, alto - int(hist[i - 1])),
                 (i, alto - int(hist[i])), color, 1)
    return canvas


def modulo_histogramas():
    ANCHO, ALTO = 320, 240

    # Imagen secundaria para el alpha blending (se pide ANTES de abrir la cámara)
    img_overlay = cargar_imagen("Selecciona la imagen secundaria para Alpha Blending "
                                "(Cancelar = círculo amarillo)")
    if img_overlay is None:
        img_overlay = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
        cv2.circle(img_overlay, (ANCHO // 2, ALTO // 2), 80, (0, 255, 255), -1)
    img_overlay = cv2.resize(img_overlay, (ANCHO, ALTO))
    overlay_gray = cv2.cvtColor(img_overlay, cv2.COLOR_BGR2GRAY)

    with camara(ANCHO, ALTO) as cap:
        if cap is None:
            return

        w1 = 'Ej 1 - Contraste y Brillo'
        w1h = 'Histograma - Contraste y Brillo'
        w2 = 'Ej 2 - Adaptacion Aut. Contraste'
        w3 = 'Ej 3 - Ecualizacion de Histograma'
        w3h = 'Histograma - Ecualizado'
        w4 = 'alphablend'

        cv2.namedWindow(w1, cv2.WINDOW_AUTOSIZE)
        cv2.createTrackbar('Contraste (x10)', w1, 10, 30, nada)
        cv2.createTrackbar('Brillo (+/-)', w1, 100, 200, nada)
        cv2.namedWindow(w4, cv2.WINDOW_AUTOSIZE)
        cv2.createTrackbar('alpha', w4, 50, 100, nada)

        while True:
            ret, src = cap.read()
            if not ret:
                aviso("No se pudo leer un fotograma de la cámara.")
                break

            # Muchas webcams ignoran cap.set(): se fuerza el tamaño para que
            # addWeighted no falle por tamaños distintos.
            src = cv2.resize(src, (ANCHO, ALTO))
            gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

            # Ej 1: contraste y brillo
            alpha_c = cv2.getTrackbarPos('Contraste (x10)', w1) / 10.0
            beta_b = cv2.getTrackbarPos('Brillo (+/-)', w1) - 100
            graymod = cv2.convertScaleAbs(gray, alpha=alpha_c, beta=beta_b)
            cv2.imshow(w1, graymod)
            cv2.imshow(w1h, dibujar_histograma(graymod, (0, 255, 0)))

            # Ej 2: adaptación automática del contraste (auto-stretching)
            bajo, alto_v = int(graymod.min()), int(graymod.max())
            if alto_v != bajo:
                grayad = np.uint8((graymod.astype(np.float32) - bajo)
                                  * 255.0 / (alto_v - bajo))
            else:
                grayad = graymod.copy()
            cv2.imshow(w2, grayad)

            # Ej 3: ecualización de histograma
            gray_eq = cv2.equalizeHist(gray)
            cv2.imshow(w3, gray_eq)
            cv2.imshow(w3h, dibujar_histograma(gray_eq, (255, 255, 0)))

            # Ej 4: alpha blending
            a = cv2.getTrackbarPos('alpha', w4) / 100.0
            cv2.imshow(w4, cv2.addWeighted(gray, a, overlay_gray, 1.0 - a, 0))

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break


# -----------------------------------------------------------------------------
# 3. Convolución y filtros espaciales
# -----------------------------------------------------------------------------
def agregar_ruido_sal_pimienta(img, num_pixeles=2000):
    """Ruido sal y pimienta rápido (indexación vectorizada)."""
    ruidosa = img.copy()
    filas, cols = ruidosa.shape
    ruidosa[np.random.randint(0, filas, num_pixeles),
            np.random.randint(0, cols, num_pixeles)] = 255
    ruidosa[np.random.randint(0, filas, num_pixeles),
            np.random.randint(0, cols, num_pixeles)] = 0
    return ruidosa


def modulo_convolucion():
    h_suave = np.ones((5, 5), np.float32) / 25
    hl = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)

    with camara(640, 480) as cap:
        if cap is None:
            return

        while True:
            ret, src = cap.read()
            if not ret:
                aviso("No se pudo leer un fotograma de la cámara.")
                break

            gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

            dst_suave = cv2.filter2D(src, -1, h_suave)                     # Suavizado
            sobel = sobel_binario(gray, 50)                                # Sobel
            laplace = cv2.inRange(                                         # Laplaciano
                cv2.convertScaleAbs(cv2.filter2D(gray, cv2.CV_32F, hl)), 30, 255)
            gray_ruido = agregar_ruido_sal_pimienta(gray)                  # Ruido
            dst_mediana = cv2.medianBlur(gray_ruido, 5)                    # Mediana

            cv2.imshow("1. Suavizado", dst_suave)
            cv2.imshow("2. Sobel", sobel)
            cv2.imshow("3. Laplace", laplace)
            cv2.imshow("4. Ruido sal y pimienta", gray_ruido)
            cv2.imshow("5. Filtro Mediana", dst_mediana)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break


# -----------------------------------------------------------------------------
# 4. Filtrado de frecuencia en tiempo real (LPF / HPF con FFT)
# -----------------------------------------------------------------------------
def modulo_frecuencia_rt():
    ANCHO, ALTO = 320, 240  # Tamaño reducido para que la FFT corra fluida
    cache = {}              # Las máscaras se recalculan solo si cambia el radio

    def gauss(radio):
        if radio not in cache:
            if len(cache) > 300:
                cache.clear()
            cache[radio] = mascara_gaussiana((ALTO, ANCHO), radio)
        return cache[radio]

    with camara(ANCHO, ALTO) as cap:
        if cap is None:
            return

        w_orig, w_lpf, w_hpf, w_esp = ("Original", "Pasa-bajas (LPF)",
                                       "Pasa-altas (HPF)", "Espectro FFT")
        cv2.namedWindow(w_lpf)
        cv2.createTrackbar('Radio LPF', w_lpf, 30, 120, nada)
        cv2.namedWindow(w_hpf)
        cv2.createTrackbar('Radio HPF', w_hpf, 10, 120, nada)

        while True:
            ret, src = cap.read()
            if not ret:
                aviso("No se pudo leer un fotograma de la cámara.")
                break

            gray = cv2.cvtColor(cv2.resize(src, (ANCHO, ALTO)), cv2.COLOR_BGR2GRAY)
            r_lpf = max(1, cv2.getTrackbarPos('Radio LPF', w_lpf))
            r_hpf = max(1, cv2.getTrackbarPos('Radio HPF', w_hpf))

            # FFT 2D con el origen de frecuencias al centro
            F = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))

            lpf = np.real(np.fft.ifft2(np.fft.ifftshift(F * gauss(r_lpf))))
            hpf = np.real(np.fft.ifft2(np.fft.ifftshift(F * (1.0 - gauss(r_hpf)))))

            lpf_img = np.clip(lpf, 0, 255).astype(np.uint8)
            hpf_img = np.clip(np.abs(hpf) * 2.0, 0, 255).astype(np.uint8)  # x2 para verlo mejor

            # Espectro (escala log) con los radios de corte dibujados
            esp = cv2.normalize(np.log1p(np.abs(F)), None, 0, 255,
                                cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            esp = cv2.cvtColor(esp, cv2.COLOR_GRAY2BGR)
            centro = (ANCHO // 2, ALTO // 2)
            cv2.circle(esp, centro, r_lpf, (0, 255, 0), 1)   # verde = LPF
            cv2.circle(esp, centro, r_hpf, (0, 0, 255), 1)   # rojo  = HPF

            cv2.imshow(w_orig, gray)
            cv2.imshow(w_lpf, lpf_img)
            cv2.imshow(w_hpf, hpf_img)
            cv2.imshow(w_esp, esp)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break


# -----------------------------------------------------------------------------
# 5. Detección de esquinas: Harris y Hessiano
# -----------------------------------------------------------------------------
def modulo_esquinas():
    MAX_PUNTOS = 400  # Límite de marcadores Hessiano por fotograma (rendimiento)

    h_box = np.ones((5, 5), np.float32) / 25
    hxx = np.array([[1, -2, 1]], dtype=np.float32)
    hyy = np.array([[1], [-2], [1]], dtype=np.float32)
    hxy = np.array([[1, -1], [-1, 1]], dtype=np.float32)

    with camara(640, 480) as cap:
        if cap is None:
            return

        ctrl = 'Controles'
        cv2.namedWindow(ctrl)
        cv2.createTrackbar('Alpha (x100)', ctrl, 4, 25, nada)    # k de Harris
        cv2.createTrackbar('Umbral (% Max)', ctrl, 1, 50, nada)  # Umbral relativo
        cv2.createTrackbar('Vecindario', ctrl, 3, 25, nada)      # Bloque / NMS
        panel = np.zeros((50, 420, 3), np.uint8)
        poner_texto(panel, "Ajusta los parametros. 'q' para salir", 30)
        cv2.imshow(ctrl, panel)

        while True:
            ret, frame = cap.read()
            if not ret:
                aviso("No se pudo leer un fotograma de la cámara.")
                break

            alpha = cv2.getTrackbarPos('Alpha (x100)', ctrl) / 100.0
            th_factor = cv2.getTrackbarPos('Umbral (% Max)', ctrl) / 100.0
            vecindad = cv2.getTrackbarPos('Vecindario', ctrl)
            if vecindad % 2 == 0:
                vecindad += 1
            vecindad = max(vecindad, 3)

            Ig = np.float32(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            Ig_blur = cv2.filter2D(Ig, -1, h_box)

            # ---- Harris ----
            dst_harris = cv2.cornerHarris(Ig, vecindad, 3, alpha)
            harris_mapa = cv2.applyColorMap(
                cv2.normalize(dst_harris, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U),
                cv2.COLORMAP_JET)
            harris_frame = frame.copy()
            h_max = dst_harris.max()
            th_h = h_max * th_factor if h_max > 0 else 0
            mascara = cv2.dilate((dst_harris > th_h).astype(np.uint8),
                                 np.ones((3, 3), np.uint8))  # Puntos más visibles
            harris_frame[mascara > 0] = (0, 0, 255)

            # ---- Hessiano: det(H) = Ixx*Iyy - Ixy^2 ----
            Ixx = cv2.filter2D(Ig_blur, -1, hxx)
            Iyy = cv2.filter2D(Ig_blur, -1, hyy)
            Ixy = cv2.filter2D(Ig_blur, -1, hxy)
            det_H = Ixx * Iyy - Ixy ** 2

            hessian_frame = frame.copy()
            d_max = det_H.max()
            th_hes = d_max * th_factor if d_max > 0 else 0
            U = det_H > th_hes
            V_max = cv2.dilate(det_H, np.ones((vecindad, vecindad), np.uint8))
            S = (det_H == V_max) & U            # Supresión de no-máximos

            filas, cols = np.nonzero(S)
            if filas.size > MAX_PUNTOS:         # Solo los más fuertes
                orden = np.argsort(det_H[filas, cols])[::-1][:MAX_PUNTOS]
                filas, cols = filas[orden], cols[orden]
            for r, c in zip(filas, cols):
                cv2.drawMarker(hessian_frame, (int(c), int(r)), (0, 255, 0),
                               cv2.MARKER_CROSS, 10, 2)

            cv2.imshow("1. Webcam Original", frame)
            cv2.imshow("2. Harris (Esquinas)", harris_frame)
            cv2.imshow("2b. Harris (Mapa de respuesta)", harris_mapa)
            cv2.imshow("3. Hessiano (Puntos de interes)", hessian_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break


# -----------------------------------------------------------------------------
# 6. Segmentación por color (ROI + HSV)
# -----------------------------------------------------------------------------
def modulo_segmentacion_color():
    with camara(640, 480) as cap:
        if cap is None:
            return

        # Se descartan unos fotogramas para que la cámara estabilice exposición
        frame_inicial = None
        for _ in range(5):
            ret, frame_inicial = cap.read()
        if not ret or frame_inicial is None:
            aviso("No se pudo leer un fotograma de la cámara.")
            return

        # Selección de la ROI con el ratón (ENTER/ESPACIO confirma, 'c' cancela)
        win_roi = "Selecciona la ROI y pulsa ENTER"
        x, y, w, h = [int(v) for v in cv2.selectROI(win_roi, frame_inicial,
                                                     fromCenter=False)]
        cerrar_ventana(win_roi)

        if w == 0 or h == 0:
            aviso("No se seleccionó ninguna región (ROI).\nVuelve a intentarlo "
                  "y arrastra el ratón sobre el objeto a rastrear.")
            return

        # Estadísticas del recorte en HSV
        hsv_crop = cv2.cvtColor(frame_inicial[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)
        medias = hsv_crop.reshape(-1, 3).mean(axis=0)
        desvs = hsv_crop.reshape(-1, 3).std(axis=0)
        maximos = np.array([179, 255, 255], dtype=np.float32)

        win = 'Deteccion HSV'
        cv2.namedWindow(win)
        cv2.createTrackbar('s (Tolerancia)', win, 2, 5, nada)
        kernel = np.ones((5, 5), np.uint8)

        while True:
            ret, frame = cap.read()
            if not ret:
                aviso("No se pudo leer un fotograma de la cámara.")
                break

            factor = max(1, cv2.getTrackbarPos('s (Tolerancia)', win))
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            inferior = np.clip(medias - factor * desvs, 0, maximos).astype(np.uint8)
            superior = np.clip(medias + factor * desvs, 0, maximos).astype(np.uint8)

            IBW = cv2.inRange(hsv, inferior, superior)
            IBW = cv2.morphologyEx(IBW, cv2.MORPH_OPEN, kernel)  # Quita ruido aislado

            # Caja delimitadora y centroide del objeto
            puntos = cv2.findNonZero(IBW)
            if puntos is not None:
                bx, by, bw, bh = cv2.boundingRect(puntos)
                cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
                cv2.circle(frame, (bx + bw // 2, by + bh // 2), 8, (0, 255, 255), -1)

            cv2.imshow(win, frame)
            cv2.imshow("Mascara IBW", IBW)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break


# -----------------------------------------------------------------------------
# 7. Operaciones morfológicas + detección de movimiento (tecla 'c')
# -----------------------------------------------------------------------------
def modulo_morfologia():
    # Detector de blobs para localizar las zonas de movimiento
    params = cv2.SimpleBlobDetector_Params()
    params.filterByColor = True
    params.blobColor = 0            # Blobs negros (la máscara se invierte)
    params.filterByArea = True
    params.minArea = 100
    params.filterByCircularity = False
    params.filterByConvexity = False
    params.filterByInertia = False
    detector = cv2.SimpleBlobDetector_create(params)

    kernel = np.ones((5, 5), np.uint8)

    with camara(640, 480) as cap:
        if cap is None:
            return

        win_live = "Webcam Original"
        win_ero, win_dil = "Erosion", "Dilatacion"
        win_bordes = "Bordes Morfologicos"
        win_result = "Resultado: Movimiento Resaltado en Verde"

        cv2.namedWindow(win_ero)
        cv2.createTrackbar("Iteraciones", win_ero, 1, 20, nada)
        cv2.namedWindow(win_dil)
        cv2.createTrackbar("Iteraciones", win_dil, 1, 20, nada)

        img_ref_gray = None  # Primera captura (referencia)

        while True:
            ret, frame = cap.read()
            if not ret:
                aviso("No se pudo leer un fotograma de la cámara.")
                break

            # Webcam con instrucciones
            vista = frame.copy()
            if img_ref_gray is None:
                poner_texto(vista, "'c': capturar referencia | 'q': salir")
            else:
                poner_texto(vista, "Referencia lista. Mueve el objeto y pulsa 'c'")
            cv2.imshow(win_live, vista)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _, src_bin = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY)

            # Erosión y dilatación con iteraciones ajustables
            it_e = max(1, cv2.getTrackbarPos("Iteraciones", win_ero))
            it_d = max(1, cv2.getTrackbarPos("Iteraciones", win_dil))
            cv2.imshow(win_ero, cv2.erode(src_bin, kernel, iterations=it_e))
            cv2.imshow(win_dil, cv2.dilate(src_bin, kernel, iterations=it_d))

            # Borde morfológico: A AND NOT(erosión(A))
            erosion = cv2.erode(src_bin, kernel, iterations=1)
            cv2.imshow(win_bordes, cv2.bitwise_and(src_bin, cv2.bitwise_not(erosion)))

            key = cv2.waitKey(1) & 0xFF
            if key == ord('c'):
                if img_ref_gray is None:
                    # Captura 1: referencia
                    img_ref_gray = gray.copy()
                    cerrar_ventana(win_result)
                else:
                    # Captura 2: diferencia y detección de movimiento
                    diff = cv2.absdiff(img_ref_gray, gray)
                    _, diff_bin = cv2.threshold(diff, 50, 255, cv2.THRESH_BINARY)
                    morf = cv2.erode(diff_bin, kernel, iterations=1)
                    morf = cv2.dilate(morf, kernel, iterations=4)

                    keypoints = detector.detect(cv2.bitwise_not(morf))
                    resultado = cv2.drawKeypoints(
                        frame, keypoints, None, (0, 255, 0),
                        cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
                    cv2.imshow(win_result, resultado)
                    img_ref_gray = None
            elif key == ord('q'):
                break


# -----------------------------------------------------------------------------
# 8. Transformada de Hough en tiempo real (visualización con OpenCV)
# -----------------------------------------------------------------------------
def modulo_hough():
    if not HAY_SKIMAGE:
        aviso("Este módulo requiere scikit-image.\nInstálalo con:\n\n"
              "    pip install scikit-image")
        return

    ANCHO, ALTO = 320, 240      # Resolución de trabajo (Hough es costosa)
    ACC_W, ACC_H = 540, 360     # Tamaño con el que se muestra el acumulador

    with camara(640, 480) as cap:
        if cap is None:
            return

        w_lineas = "Hough - Lineas detectadas"
        w_canny = "Hough - Bordes (Canny)"
        w_acc = "Hough - Acumulador (rho vs theta)"

        cv2.namedWindow(w_lineas)
        cv2.createTrackbar('Canny min', w_lineas, 50, 255, nada)
        cv2.createTrackbar('Canny max', w_lineas, 200, 255, nada)
        cv2.createTrackbar('Picos max', w_lineas, 8, 20, nada)
        cv2.createTrackbar('Umbral %', w_lineas, 50, 100, nada)

        while True:
            ret, src = cap.read()
            if not ret:
                aviso("No se pudo leer un fotograma de la cámara.")
                break

            frame = cv2.resize(src, (ANCHO, ALTO))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            c_min = cv2.getTrackbarPos('Canny min', w_lineas)
            c_max = max(c_min + 1, cv2.getTrackbarPos('Canny max', w_lineas))
            n_picos = max(1, cv2.getTrackbarPos('Picos max', w_lineas))
            umbral = cv2.getTrackbarPos('Umbral %', w_lineas) / 100.0

            bordes = cv2.Canny(gray, c_min, c_max, None, 3)

            # Transformada de Hough y detección de picos
            h, theta, d = hough_line(bordes)
            salida = frame.copy()
            acc_img = np.zeros((ACC_H, ACC_W, 3), np.uint8)

            h_max = h.max()
            if h_max > 0:
                acc = cv2.normalize(np.log1p(h), None, 0, 255,
                                    cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                acc_img = cv2.cvtColor(cv2.resize(acc, (ACC_W, ACC_H)),
                                       cv2.COLOR_GRAY2BGR)

                _, t_pk, d_pk = hough_line_peaks(h, theta, d, num_peaks=n_picos,
                                                 threshold=umbral * h_max)
                for ang, dist in zip(t_pk, d_pk):
                    # Recta: x*cos(t) + y*sin(t) = rho
                    a, b = np.cos(ang), np.sin(ang)
                    x0, y0 = a * dist, b * dist
                    p1 = (int(x0 - 1000 * b), int(y0 + 1000 * a))
                    p2 = (int(x0 + 1000 * b), int(y0 - 1000 * a))
                    cv2.line(salida, p1, p2, (0, 0, 255), 2)

                    # Marca del pico en el acumulador
                    col = int((ang - theta[0]) / (theta[-1] - theta[0]) * (ACC_W - 1))
                    fil = int((dist - d[0]) / (d[-1] - d[0]) * (ACC_H - 1))
                    cv2.circle(acc_img, (col, fil), 5, (0, 0, 255), 1)

            poner_texto(acc_img, "theta: -90 a 90 grados (x)  |  rho (y)", 18)
            salida = cv2.resize(salida, (ANCHO * 2, ALTO * 2))

            cv2.imshow(w_lineas, salida)
            cv2.imshow(w_canny, bordes)
            cv2.imshow(w_acc, acc_img)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break


# =============================================================================
# MODO IMÁGENES ESTÁTICAS (EXPLORADOR DE ARCHIVOS)
# =============================================================================

# -----------------------------------------------------------------------------
# A. Especificación de histograma + suavizado gaussiano
# -----------------------------------------------------------------------------
def histograma_acumulado(img):
    """Histograma acumulado normalizado por canal (256 x 3)."""
    H = np.zeros((256, 3))
    n_pixeles = img.shape[0] * img.shape[1]
    for i in range(3):
        hist = cv2.calcHist([img], [i], None, [256], [0, 256])
        H[:, i] = np.cumsum(hist.ravel()) / n_pixeles
    return H


def estatico_especificacion_histograma(root):
    bgr1 = cargar_imagen("1/2 - Selecciona la imagen ORIGEN")
    if bgr1 is None:
        return
    bgr2 = cargar_imagen("2/2 - Selecciona la imagen de REFERENCIA")
    if bgr2 is None:
        return

    I1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2RGB)
    I2 = cv2.cvtColor(bgr2, cv2.COLOR_BGR2RGB)

    H1, H2 = histograma_acumulado(I1), histograma_acumulado(I2)

    # Tabla LUT: para cada nivel del origen, el nivel de la referencia con la
    # misma probabilidad acumulada
    lut = np.zeros((256, 3), dtype=np.uint8)
    for k in range(3):
        idx = np.searchsorted(H2[:, k], H1[:, k], side='left')
        lut[:, k] = np.minimum(idx, 255)

    I3 = np.stack([cv2.LUT(np.ascontiguousarray(I1[:, :, k]),
                           np.ascontiguousarray(lut[:, k])) for k in range(3)], axis=-1)

    ksize = (5, 5)
    I3_suave = cv2.GaussianBlur(I3, ksize, sigmaX=0)
    H3 = histograma_acumulado(I3_suave)

    colores = ['r', 'g', 'b']
    fig = Figure(figsize=(14, 8))
    ax = fig.subplots(2, 3)

    ax[0, 0].imshow(I1)
    ax[0, 0].set_title('src (Origen)')
    ax[0, 1].imshow(I2)
    ax[0, 1].set_title('dst (Referencia)')
    ax[0, 2].imshow(I3_suave)
    ax[0, 2].set_title(f'out (Especificada + Gaussiano {ksize})')
    for a in ax[0]:
        a.axis('off')

    for a, H, titulo in ((ax[1, 0], H1, 'Hist Acc. Src'),
                         (ax[1, 1], H2, 'Hist Acc. Dst'),
                         (ax[1, 2], H3, 'Hist Acc. Out (Suavizada)')):
        for i, col in enumerate(colores):
            a.plot(H[:, i], color=col)
        a.set_title(titulo)

    fig.tight_layout()
    mostrar_figura(root, fig, "Especificación de histograma + Gaussiano")


# -----------------------------------------------------------------------------
# B. Imágenes híbridas (filtrado en frecuencia)
# -----------------------------------------------------------------------------
def estatico_imagen_hibrida(root):
    bgr1 = cargar_imagen("1/2 - Imagen de BAJAS frecuencias (se ve de lejos)")
    if bgr1 is None:
        return
    bgr2 = cargar_imagen("2/2 - Imagen de ALTAS frecuencias (se ve de cerca)")
    if bgr2 is None:
        return

    SIZE = (400, 400)  # (ancho, alto)
    I1 = cv2.cvtColor(cv2.resize(bgr1, SIZE), cv2.COLOR_BGR2RGB).astype(np.float32)
    I2 = cv2.cvtColor(cv2.resize(bgr2, SIZE), cv2.COLOR_BGR2RGB).astype(np.float32)

    cutoff_lpf, cutoff_hpf = 15, 35
    forma = (SIZE[1], SIZE[0])
    lpf = mascara_gaussiana(forma, cutoff_lpf)
    hpf = 1.0 - mascara_gaussiana(forma, cutoff_hpf)

    canales = []
    for c in range(3):
        F1 = np.fft.fftshift(np.fft.fft2(I1[:, :, c]))
        F2 = np.fft.fftshift(np.fft.fft2(I2[:, :, c]))
        combinada = F1 * lpf + F2 * hpf
        canales.append(np.real(np.fft.ifft2(np.fft.ifftshift(combinada))))

    hibrida = np.stack(canales, axis=-1)
    hibrida = cv2.normalize(hibrida, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    fig = Figure(figsize=(13, 8))
    ax = fig.subplots(2, 3)
    ax[0, 0].imshow(I1.astype(np.uint8))
    ax[0, 0].set_title('Imagen 1 (bajas frecuencias)')
    ax[0, 1].imshow(I2.astype(np.uint8))
    ax[0, 1].set_title('Imagen 2 (altas frecuencias)')
    ax[0, 2].imshow(hibrida)
    ax[0, 2].set_title('Imagen híbrida')
    ax[1, 0].imshow(lpf, cmap='gray')
    ax[1, 0].set_title(f'Filtro LPF (radio {cutoff_lpf})')
    ax[1, 1].imshow(hpf, cmap='gray')
    ax[1, 1].set_title(f'Filtro HPF (radio {cutoff_hpf})')
    ax[1, 2].axis('off')
    for a in (ax[0, 0], ax[0, 1], ax[0, 2]):
        a.axis('off')

    fig.tight_layout()
    mostrar_figura(root, fig, "Imagen híbrida")


# -----------------------------------------------------------------------------
# C. Detección de bordes: Sobel normal vs. Sobel con perfilado (sharpen)
# -----------------------------------------------------------------------------
def estatico_bordes_sobel(root):
    bgr = cargar_imagen("Selecciona la imagen para detectar bordes")
    if bgr is None:
        return

    h_sharpen = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_perfilado = cv2.filter2D(gray, -1, h_sharpen)

    sobel_normal = sobel_binario(gray, 50)
    sobel_realzado = sobel_binario(gray_perfilado, 50)

    fig = Figure(figsize=(11, 9))
    ax = fig.subplots(2, 2)
    ax[0, 0].imshow(gray, cmap='gray')
    ax[0, 0].set_title('Original')
    ax[0, 1].imshow(gray_perfilado, cmap='gray')
    ax[0, 1].set_title('Perfilada (sharpen)')
    ax[1, 0].imshow(255 - sobel_normal, cmap='gray', vmin=0, vmax=255)
    ax[1, 0].set_title('Sobel normal')
    ax[1, 1].imshow(255 - sobel_realzado, cmap='gray', vmin=0, vmax=255)
    ax[1, 1].set_title('Sobel + bordes realzados')
    for a in ax.ravel():
        a.axis('off')

    fig.tight_layout()
    mostrar_figura(root, fig, "Detección de bordes (Sobel + realzado)")


# =============================================================================
# INTERFAZ GRÁFICA (MENÚ PRINCIPAL)
# =============================================================================
class MenuPrincipal:
    MODULOS_TIEMPO_REAL = [
        ("1. Fundamentos del PDI (Afines)", modulo_fundamentos),
        ("2. Histogramas", modulo_histogramas),
        ("3. Convolución y Filtros Espaciales", modulo_convolucion),
        ("4. Filtrado de Frecuencia (FFT)", modulo_frecuencia_rt),
        ("5. Detección de Esquinas", modulo_esquinas),
        ("6. Segmentación por Color", modulo_segmentacion_color),
        ("7. Operaciones Morfológicas", modulo_morfologia),
        ("8. Transformada de Hough", modulo_hough),
    ]

    MODULOS_ESTATICOS = [
        ("A. Especificación de Histograma + Gaussiano", estatico_especificacion_histograma),
        ("B. Filtrado de Frecuencia (Imágenes Híbridas)", estatico_imagen_hibrida),
        ("C. Detección de Bordes (Sobel + Realzado)", estatico_bordes_sobel),
    ]

    def __init__(self, root):
        self.root = root
        root.title("Proyecto Final - Procesamiento Digital de Imágenes")
        root.resizable(False, False)

        principal = ttk.Frame(root, padding=14)
        principal.grid(row=0, column=0)

        ttk.Label(principal, text="Procesamiento Digital de Imágenes",
                  font=("Segoe UI", 15, "bold")).grid(row=0, column=0, pady=(0, 10))

        # --- Sección 1: tiempo real ---
        marco_rt = ttk.LabelFrame(principal, text=" Modo Tiempo Real (Webcam) ",
                                  padding=10)
        marco_rt.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        for i, (texto, funcion) in enumerate(self.MODULOS_TIEMPO_REAL):
            ttk.Button(marco_rt, text=texto, width=34,
                       command=lambda f=funcion: self.ejecutar_tiempo_real(f)
                       ).grid(row=i // 2, column=i % 2, padx=4, pady=4)

        # --- Sección 2: imágenes estáticas ---
        marco_st = ttk.LabelFrame(principal, text=" Modo Imágenes Estáticas "
                                  "(Explorador de archivos) ", padding=10)
        marco_st.grid(row=2, column=0, sticky="ew")
        for i, (texto, funcion) in enumerate(self.MODULOS_ESTATICOS):
            ttk.Button(marco_st, text=texto, width=50,
                       command=lambda f=funcion: self.ejecutar_estatico(f)
                       ).grid(row=i, column=0, padx=4, pady=4)

        ttk.Label(principal, foreground="gray",
                  text="En tiempo real, presiona 'q' en una ventana de OpenCV "
                       "para volver a este menú."
                  ).grid(row=3, column=0, pady=(10, 0))

        ttk.Button(principal, text="Salir", command=root.destroy
                   ).grid(row=4, column=0, pady=(8, 0))

    def ejecutar_tiempo_real(self, funcion):
        """Oculta el menú, corre el módulo (bucle OpenCV) y lo vuelve a mostrar."""
        self.root.withdraw()
        try:
            funcion()
        except Exception as exc:
            messagebox.showerror("Error", f"Ocurrió un error en el módulo:\n{exc}")
        finally:
            cv2.destroyAllWindows()   # Garantiza volver al menú sin ventanas colgadas
            self.root.deiconify()
            self.root.lift()

    def ejecutar_estatico(self, funcion):
        """Los módulos estáticos abren sus resultados en ventanas Tk (el menú sigue activo)."""
        try:
            funcion(self.root)
        except Exception as exc:
            messagebox.showerror("Error", f"Ocurrió un error en el módulo:\n{exc}")


def main():
    root = tk.Tk()
    MenuPrincipal(root)
    root.mainloop()


if __name__ == "__main__":
    main()