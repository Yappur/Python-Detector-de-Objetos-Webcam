# Detector de Objetos con Webcam

Esta aplicación utiliza la cámara web para detectar objetos comunes en tiempo real, mostrándolos en una interfaz gráfica atractiva y robusta.

## Características

- Detección de objetos en tiempo real usando TensorFlow y MobileNetV2
- Interfaz gráfica moderna y fácil de usar
- Visualización de objetos detectados con cuadros delimitadores
- Ajuste del umbral de confianza para la detección
- Soporte para múltiples cámaras
- Información detallada sobre los objetos detectados

## Requisitos

- Python 3.6 o superior
- Entorno virtual (ya creado)
- Dependencias:
  - TensorFlow
  - OpenCV
  - Pillow
  - NumPy
  - tkinter (incluido en la mayoría de instalaciones de Python)

## Instalación

1. Activa el entorno virtual:
   ```
   venv\Scripts\activate
   ```

2. Instala las dependencias:
   ```
   pip install tensorflow opencv-python pillow numpy
   ```

## Uso

1. Activa el entorno virtual:
   ```
   venv\Scripts\activate
   ```

2. Ejecuta la aplicación:
   ```
   python app.py
   ```

3. Utiliza la interfaz para:
   - Iniciar/detener la cámara
   - Cambiar entre cámaras disponibles
   - Ajustar el umbral de confianza para la detección

## Funcionamiento

La aplicación utiliza un modelo pre-entrenado MobileNetV2 para identificar objetos comunes. Cuando se detecta un objeto con una confianza superior al umbral establecido, se dibuja un cuadro alrededor del objeto y se muestra su etiqueta con el porcentaje de confianza.

## Limitaciones

- El modelo MobileNetV2 está entrenado para reconocer 1000 clases de objetos de ImageNet
- La detección de objetos es aproximada y puede variar según las condiciones de iluminación
- La ubicación de los cuadros delimitadores es simulada en esta versión

## Mejoras futuras

- Implementar un modelo de detección de objetos más preciso (como YOLO o SSD)
- Añadir la capacidad de guardar imágenes o videos de las detecciones
- Implementar seguimiento de objetos en movimiento
- Añadir estadísticas y análisis de los objetos detectados