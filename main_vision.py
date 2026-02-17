import cv2
import numpy as np
from detect_qr_opencv import detect_markers
from yolo_detection import YOLODetector

def main():
    # Inicializar detectores
    # El YOLODetector ahora maneja internamente la segmentación OpenCV y medidas
    yolo_detector = YOLODetector("best.pt")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: No se pudo acceder a la cámara.")
        return

    print("\n--- SISTEMA INTEGRADO DE VISIÓN (QR + YOLO SEGMENTACIÓN) ---")
    print("El sistema utiliza YOLO para detectar y OpenCV para segmentar/medir.")
    print("Presione 'q' para salir.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. Detección YOLO + Segmentación OpenCV + Medidas
        # annotated_frame ya traerá las cajas, contornos y dimensiones
        annotated_frame = yolo_detector.process_frame(frame)

        # 2. Detección de Marcadores (QR, ArUco, AprilTag)
        # detect_markers dibuja directamente sobre el frame
        annotated_frame = detect_markers(annotated_frame)

        # Mostrar el frame integrado
        cv2.imshow('LIMO Vision System - Integrated', annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
