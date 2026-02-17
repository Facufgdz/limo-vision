# Sistema de Visión Artificial LIMO

Este proyecto utiliza Python y OpenCV para realizar diversas tareas de visión artificial en tiempo real.

## Características

- **Detección de Marcadores**: Identifica códigos QR, ArUco y AprilTags.
- **YOLO + Segmentación OpenCV**: Utiliza YOLO para localizar objetos y OpenCV para encontrar sus contornos exactos.
- **Medición de Dimensiones**: Calcula el ancho y largo real (en cm) de los objetos detectados.
- **Estimación de Distancia**: Calcula a qué distancia se encuentra el objeto de la cámara.
- **Sistema Integrado**: Ejecuta todas las detecciones y mediciones de forma simultánea.

## Requisitos

- Python 3.x
- Cámara web funcional
- Dependencias en `requirements.txt` (`opencv-python`, `numpy`, `ultralytics`)

## Instalación

1. Instala las dependencias necesarias:
   ```bash
   pip install -r requirements.txt
   ```

## Uso

Ejecuta el script principal:
```bash
python detect_qr_opencv.py
```

### Opciones del Menú:
1. **Marcadores**: Solo QR, ArUco y AprilTags.
2. **Imagen**: Procesa una imagen estática para buscar marcadores.
3. **Sistema Integrado**: **YOLO + Medidas + QR**. (Muestra contornos, dimensiones y distancia).
4. **Salir**.

- Presiona la tecla **'q'** para cerrar la ventana de la cámara o salir del programa.
