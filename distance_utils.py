import cv2
import numpy as np

class DistanceEstimator:
    def __init__(self, known_width=10.0, focal_length=700):
        self.KNOWN_WIDTH = known_width  # Ancho real del objeto en cm
        self.FOCAL_LENGTH = focal_length
        
    def get_distance(self, pixel_width):
        """Calcula la distancia al objeto dado su ancho en píxeles."""
        if pixel_width == 0: return 0
        return (self.KNOWN_WIDTH * self.FOCAL_LENGTH) / pixel_width

    def get_real_dimension(self, pixel_dim, distance):
        """Calcula dimensiones reales (ancho/alto) en cm dado su tamaño en píxeles y distancia."""
        if self.FOCAL_LENGTH == 0: return 0
        return (pixel_dim * distance) / self.FOCAL_LENGTH

    def segment_object_in_box(self, frame, box):
        """
        Intenta segmentar el objeto dentro de una bounding box usando OpenCV.
        box: (x1, y1, x2, y2)
        Retorna el contorno más grande encontrado dentro del área.
        """
        x1, y1, x2, y2 = map(int, box)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0: return None
        
        # Preprocesamiento simple para segmentación
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Usamos un umbral adaptativo o Canny para encontrar el objeto
        # (Dependiendo del fondo, esto puede variar, pero Canny es un buen inicio)
        edged = cv2.Canny(blurred, 30, 150)
        edged = cv2.dilate(edged, None, iterations=1)
        edged = cv2.erode(edged, None, iterations=1)
        
        contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
            
        # El contorno más grande suele ser el objeto
        c = max(contours, key=cv2.contourArea)
        
        # Ajustar coordenadas al frame original
        c[:, :, 0] += x1
        c[:, :, 1] += y1
        
        return c

def main():
    # Este módulo ahora es solo de utilidad, pero dejamos un test básico
    print("Módulo DistanceEstimator cargado.")
    print("Usa esta clase para cálculos de distancia y dimensiones basados en YOLO.")

if __name__ == "__main__":
    main()
