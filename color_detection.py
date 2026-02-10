import cv2
import numpy as np

class ColorDetector:
    def __init__(self):
        # Parámetros para estimación de distancia
        self.KNOWN_WIDTH = 10.0  # cm
        self.FOCAL_LENGTH = 700
        
    def get_distance(self, pixel_width):
        if pixel_width == 0: return 0
        return (self.KNOWN_WIDTH * self.FOCAL_LENGTH) / pixel_width

    def get_color_name(self, h, s, v):
        """Traduce valores HSV a un nombre de color de forma autónoma."""
        if s < 40:
            if v < 50: return "Negro", (0, 0, 0)
            if v > 200: return "Blanco", (240, 240, 240)
            return "Gris/Neutro", (128, 128, 128)

        # Mapeo de matiz (Hue) en OpenCV (0-180)
        if h < 10 or h > 170: return "Rojo", (0, 0, 255)
        if h < 22: return "Naranja", (0, 165, 255)
        if h < 33: return "Amarillo", (0, 255, 255)
        if h < 85: return "Verde", (0, 255, 0)
        if h < 100: return "Cyan/Celeste", (255, 255, 0)
        if h < 130: return "Azul", (255, 0, 0)
        if h < 160: return "Morado/Violeta", (255, 0, 255)
        
        return "Desconocido", (255, 255, 255)

    def process_frame(self, frame):
        """Detecta objetos de CUALQUIER color de manera autónoma."""
        # Preprocesamiento para encontrar 'objetos'
        blurred = cv2.GaussianBlur(frame, (7, 7), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        
        # Usamos Canny para encontrar bordes de cualquier objeto
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        edged = cv2.Canny(gray, 50, 150)
        edged = cv2.dilate(edged, None, iterations=1)
        edged = cv2.erode(edged, None, iterations=1)
        
        # Encontrar contornos de objetos presentes
        contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        annotated_frame = frame.copy()
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 1500:  # Evitar ruidos pequeños
                # Bounding box
                x, y, w, h = cv2.boundingRect(contour)
                
                # Crear máscara para este objeto específico para analizar su color
                mask = np.zeros(gray.shape, dtype="uint8")
                cv2.drawContours(mask, [contour], -1, 255, -1)
                
                # Calcular el promedio del color HSV solo dentro del objeto
                mean_val = cv2.mean(hsv, mask=mask)
                h_mean, s_mean, v_mean = mean_val[0], mean_val[1], mean_val[2]
                
                # Obtener nombre de color y color para dibujar
                color_name, draw_color = self.get_color_name(h_mean, s_mean, v_mean)
                
                # Calcular distancia
                dist = self.get_distance(w)
                
                # Visualización
                cv2.drawContours(annotated_frame, [contour], -1, draw_color, 2)
                cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), draw_color, 1)
                
                # Etiqueta
                label = f"{color_name} | Dist: {dist:.1f}cm"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(annotated_frame, (x, y - 20), (x + tw, y), draw_color, -1)
                cv2.putText(annotated_frame, label, (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0) if s_mean > 50 else (255,255,255), 1)
        
        return annotated_frame

def main():
    detector = ColorDetector()
    cap = cv2.VideoCapture(0)
    
    print("\n--- DETECTOR AUTÓNOMO DE OBJETOS Y COLOR ---")
    print("El sistema detectará cualquier objeto y analizará su color dominante.")
    print("Presione 'q' para salir.")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        processed = detector.process_frame(frame)
        cv2.imshow('Deteccion Autonoma', processed)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
