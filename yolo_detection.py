from ultralytics import YOLO
import cv2
import numpy as np
from distance_utils import DistanceEstimator

class YOLODetector:
    def __init__(self, model_path="best.pt"):
        self.model = YOLO(model_path)
        self.estimator = DistanceEstimator(known_width=10.0, focal_length=700)
        
    def process_frame(self, frame):
        """
        Detecta objetos, los segmenta con OpenCV y calcula sus dimensiones reales.
        """
        results = self.model(frame, verbose=False)
        annotated_frame = frame.copy()
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Obtener coordenadas del box
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = box.conf[0].item()
                cls = int(box.cls[0].item())
                label = self.model.names[cls]
                
                # 1. Segmentar el objeto dentro de la box usando OpenCV
                contour = self.estimator.segment_object_in_box(frame, (x1, y1, x2, y2))
                
                if contour is not None:
                    # 2. Dibujar contorno segmentado
                    cv2.drawContours(annotated_frame, [contour], -1, (255, 0, 255), 2)
                    
                    # 3. Obtener dimensiones del objeto segmentado (en píxeles)
                    rect = cv2.minAreaRect(contour)
                    (cx, cy), (pw, ph), angle = rect
                    
                    # 4. Calcular distancia (usando el ancho del box como referencia inicial o el del contorno)
                    # Usamos el ancho del box para la distancia por estabilidad, o el pw si es confiable
                    dist = self.estimator.get_distance(x2 - x1)
                    
                    # 5. Calcular dimensiones reales
                    real_w = self.estimator.get_real_dimension(pw, dist)
                    real_h = self.estimator.get_real_dimension(ph, dist)
                    
                    # 6. Dibujar info
                    info_text = f"{label} {conf:.2f} | Dist: {dist:.1f}cm"
                    dim_text = f"Dim: {real_w:.1f}x{real_h:.1f}cm"
                    
                    cv2.putText(annotated_frame, info_text, (int(x1), int(y1) - 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
                    cv2.putText(annotated_frame, dim_text, (int(x1), int(y1) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                else:
                    # Si no hay contorno claro, solo dibujar box estándar
                    cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(annotated_frame, f"{label} {conf:.2f}", (int(x1), int(y1) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return annotated_frame

def main():
    detector = YOLODetector()
    cap = cv2.VideoCapture(0)
    
    print("\n--- DETECTOR YOLO CON SEGMENTACIÓN Y MEDIDAS ---")
    print("Usando 'best.pt' para detección y OpenCV para dimensiones.")
    print("Presione 'q' para salir.")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        processed = detector.process_frame(frame)
        cv2.imshow('YOLO + OpenCV Measurements', processed)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
