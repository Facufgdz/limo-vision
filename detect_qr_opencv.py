import cv2
import os
import sys
import numpy as np
try:
    import main_vision
except ImportError:
    main_vision = None
import distance_utils # Cambiado de color_detection

def detect_markers(frame):
    """Detecta QR, ArUco y AprilTags en un frame y dibuja los resultados."""
    # (El resto del código de detección de marcadores sigue igual...)
    qr_detector = cv2.QRCodeDetector()
    data_qr, bbox_qr, _ = qr_detector.detectAndDecode(frame)
    if bbox_qr is not None and data_qr:
        for i in range(len(bbox_qr[0])):
            pt1 = tuple(bbox_qr[0][i].astype(int))
            pt2 = tuple(bbox_qr[0][(i + 1) % len(bbox_qr[0])].astype(int))
            cv2.line(frame, pt1, pt2, color=(0, 255, 0), thickness=2)
        cv2.putText(frame, f"QR: {data_qr}", (int(bbox_qr[0][0][0]), int(bbox_qr[0][0][1]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        print(f"[QR] {data_qr}")

    dictionaries = [
        cv2.aruco.DICT_4X4_50,
        cv2.aruco.DICT_6X6_250,
        cv2.aruco.DICT_APRILTAG_36h11
    ]
    
    for dict_id in dictionaries:
        aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
        parameters = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
        corners, ids, rejected = detector.detectMarkers(frame)
        
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            for i in range(len(ids)):
                print(f"[ArUco/Tag ID: {ids[i][0]}] detectado")
    
    return frame

def process_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("No se pudo abrir la cámara.")
        return

    print("Iniciando cámara. Presione 'q' para salir.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        annotated_frame = detect_markers(frame)
        cv2.imshow('Detector Multi-Marker (QR, ArUco, AprilTag)', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

def process_image():
    path = input("Ingrese la ruta de la imagen: ").strip('"')
    if not os.path.exists(path):
        print(f"Error: El archivo '{path}' no existe.")
        return

    img = cv2.imread(path)
    if img is None:
        print("Error: No se pudo cargar la imagen.")
        return

    annotated_img = detect_markers(img)
    cv2.imshow('Resultado - Imagen', annotated_img)
    print("Presione cualquier tecla en la ventana de la imagen para cerrar.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def main():
    while True:
        print("\n--- SISTEMA DE VISIÓN ARTIFICIAL ---")
        print("1. Marcadores (QR, ArUco, AprilTag) - Cámara")
        print("2. Marcadores (QR, ArUco, AprilTag) - Imagen")
        print("3. Sistema Integrado (QR + YOLO + Medidas) - Cámara")
        print("4. Salir")
        
        opcion = input("Seleccione una opción (1-4): ")
        
        if opcion == '1':
            process_camera()
        elif opcion == '2':
            process_image()
        elif opcion == '3':
            if main_vision:
                main_vision.main()
            else:
                print("Error: No se pudo cargar el sistema integrado.")
        elif opcion == '4':
            print("Saliendo...")
            break
        else:
            print("Opción no válida.")

if __name__ == "__main__":
    main()
