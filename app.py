import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk
import threading
import time
import os
from translations import translate_label

class ObjectDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Detector de Objetos - Webcam")
        self.root.geometry("1200x800")
        self.root.configure(bg="#2c3e50")
        
        # Configuración de estilo
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.style.configure('TButton', font=('Helvetica', 12), background='#3498db', foreground='white')
        self.style.configure('TLabel', font=('Helvetica', 12), background='#2c3e50', foreground='white')
        self.style.configure('TFrame', background='#2c3e50')
        
        # Variables de control
        self.is_running = False
        self.camera_index = 0
        self.confidence_threshold = 0.5
        
        # Cargar modelo pre-entrenado
        self.load_model()
        
        # Crear interfaz
        self.create_ui()
        
    def load_model(self):
        """Carga el modelo de detección de objetos"""
        try:
            print("Cargando modelo de detección de objetos...")
            # Usamos MobileNetV2 como modelo base para la detección de objetos
            self.model = MobileNetV2(weights='imagenet')
            print("Modelo cargado correctamente")
        except Exception as e:
            print(f"Error al cargar el modelo: {e}")
            self.model = None
    
    def create_ui(self):
        """Crea la interfaz de usuario"""
        # Panel principal
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Panel izquierdo - Controles
        control_frame = ttk.Frame(main_frame, width=300)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        
        # Título
        title_label = ttk.Label(control_frame, text="DETECTOR DE OBJETOS", font=('Helvetica', 16, 'bold'))
        title_label.pack(pady=20)
        
        # Controles de cámara
        camera_frame = ttk.LabelFrame(control_frame, text="Control de Cámara")
        camera_frame.pack(fill=tk.X, pady=10)
        
        # Botón de inicio/parada
        self.toggle_button = ttk.Button(camera_frame, text="Iniciar Cámara", command=self.toggle_camera)
        self.toggle_button.pack(fill=tk.X, pady=5)
        
        # Selector de cámara
        camera_select_frame = ttk.Frame(camera_frame)
        camera_select_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(camera_select_frame, text="Cámara:").pack(side=tk.LEFT)
        self.camera_var = tk.StringVar(value="0")
        camera_combo = ttk.Combobox(camera_select_frame, textvariable=self.camera_var, values=["0", "1", "2"], width=5)
        camera_combo.pack(side=tk.RIGHT)
        camera_combo.bind("<<ComboboxSelected>>", self.change_camera)
        
        # Control de umbral de confianza
        threshold_frame = ttk.Frame(camera_frame)
        threshold_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(threshold_frame, text="Umbral:").pack(side=tk.LEFT)
        self.threshold_var = tk.DoubleVar(value=0.5)
        threshold_scale = ttk.Scale(threshold_frame, from_=0.1, to=0.9, variable=self.threshold_var, orient=tk.HORIZONTAL)
        threshold_scale.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        threshold_scale.bind("<ButtonRelease-1>", lambda e: self.update_threshold())
        
        # Información de detección
        info_frame = ttk.LabelFrame(control_frame, text="Información")
        info_frame.pack(fill=tk.X, pady=10)
        
        self.info_text = tk.Text(info_frame, height=10, width=30, bg="#34495e", fg="white", font=('Courier', 10))
        self.info_text.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Panel derecho - Vista de cámara
        camera_view_frame = ttk.Frame(main_frame)
        camera_view_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Canvas para mostrar la imagen de la cámara
        self.canvas = tk.Canvas(camera_view_frame, bg="black")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Etiqueta de estado
        self.status_var = tk.StringVar(value="Listo para iniciar")
        status_label = ttk.Label(self.root, textvariable=self.status_var, font=('Helvetica', 10))
        status_label.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=5)
        
    def toggle_camera(self):
        """Inicia o detiene la captura de la cámara"""
        if self.is_running:
            self.is_running = False
            self.toggle_button.config(text="Iniciar Cámara")
            self.status_var.set("Cámara detenida")
        else:
            self.is_running = True
            self.toggle_button.config(text="Detener Cámara")
            self.status_var.set("Cámara activa - Detectando objetos")
            
            # Iniciar captura en un hilo separado
            threading.Thread(target=self.process_camera, daemon=True).start()
    
    def change_camera(self, event=None):
        """Cambia la cámara seleccionada"""
        was_running = self.is_running
        if was_running:
            self.toggle_camera()  # Detener la cámara actual
        
        try:
            self.camera_index = int(self.camera_var.get())
            self.status_var.set(f"Cámara cambiada a índice {self.camera_index}")
        except ValueError:
            self.camera_index = 0
            self.status_var.set("Índice de cámara inválido, usando cámara 0")
        
        if was_running:
            self.toggle_camera()  # Reiniciar con la nueva cámara
    
    def update_threshold(self):
        """Actualiza el umbral de confianza"""
        self.confidence_threshold = self.threshold_var.get()
        self.status_var.set(f"Umbral de confianza: {self.confidence_threshold:.2f}")
    
    def process_camera(self):
        """Procesa el video de la cámara y detecta objetos"""
        try:
            cap = cv2.VideoCapture(self.camera_index)
            if not cap.isOpened():
                self.status_var.set(f"Error: No se pudo abrir la cámara {self.camera_index}")
                self.is_running = False
                self.toggle_button.config(text="Iniciar Cámara")
                return
            
            # Configurar la cámara para mejor rendimiento
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            
            # Variables para control de FPS y procesamiento
            last_update_time = time.time()
            frame_count = 0
            skip_frames = 1  # Procesar 1 de cada N frames
            process_this_frame = True
            last_processed_frame = None
            
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Decidir si procesar este frame o no
                if frame_count % skip_frames == 0:
                    process_this_frame = True
                else:
                    process_this_frame = False
                
                # Procesar el frame para detección de objetos solo cuando sea necesario
                if process_this_frame:
                    processed_frame = self.detect_objects(frame)
                    last_processed_frame = processed_frame
                else:
                    # Usar el último frame procesado pero dibujar el nuevo frame de la cámara
                    if last_processed_frame is not None:
                        # Solo dibujar los rectángulos del último procesamiento en el nuevo frame
                        processed_frame = frame.copy()
                    else:
                        processed_frame = frame
                
                # Convertir de OpenCV a formato para Tkinter
                cv2image = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(cv2image)
                
                # Ajustar tamaño al canvas
                canvas_width = self.canvas.winfo_width()
                canvas_height = self.canvas.winfo_height()
                if canvas_width > 1 and canvas_height > 1:  # Asegurarse de que el canvas tenga tamaño
                    img = self.resize_image(img, canvas_width, canvas_height)
                
                # Usar PhotoImage.paste si es posible para evitar parpadeos
                if hasattr(self, 'photo') and self.photo.width() == img.width and self.photo.height() == img.height:
                    # Actualizar la imagen existente en lugar de crear una nueva
                    self.photo.paste(img)
                else:
                    # Crear una nueva imagen si es necesario
                    self.photo = ImageTk.PhotoImage(image=img)
                    self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)
                
                # Calcular y mostrar FPS cada segundo
                current_time = time.time()
                if current_time - last_update_time >= 1.0:
                    fps = frame_count / (current_time - last_update_time)
                    self.status_var.set(f"Cámara activa - {fps:.1f} FPS")
                    frame_count = 0
                    last_update_time = current_time
                
                # Limitar la actualización de la interfaz para evitar sobrecarga
                self.root.update_idletasks()
                self.root.update()
                
                # Pequeña pausa para evitar consumo excesivo de CPU
                time.sleep(0.01)
                
            cap.release()
            
        except Exception as e:
            self.status_var.set(f"Error: {str(e)}")
            self.is_running = False
            self.toggle_button.config(text="Iniciar Cámara")
    
    def detect_objects(self, frame):
        """Detecta objetos en el frame usando el modelo cargado"""
        if self.model is None:
            return frame
        
        try:
            # Preparar la imagen para el modelo
            img = cv2.resize(frame, (224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)
            
            # Realizar la predicción
            preds = self.model.predict(img_array)
            results = decode_predictions(preds, top=3)[0]
            
            # Limpiar el texto de información
            self.info_text.delete(1.0, tk.END)
            
            # Mostrar resultados en el frame
            height, width, _ = frame.shape
            y_offset = 50
            
            for i, (imagenet_id, label, score) in enumerate(results):
                if score >= self.confidence_threshold:
                    # Traducir la etiqueta al español
                    label_es = translate_label(label)
                    
                    # Añadir información al panel de texto
                    self.info_text.insert(tk.END, f"{label_es}: {score:.2f}\n")
                    
                    # Dibujar un rectángulo alrededor del objeto detectado (simulado)
                    # En un modelo real de detección de objetos, tendríamos las coordenadas exactas
                    # Aquí simulamos un rectángulo en el centro con tamaño proporcional a la confianza
                    rect_size = int(min(width, height) * 0.5 * score)
                    x_center = width // 2
                    y_center = height // 2
                    
                    # Ajustar posición vertical para múltiples detecciones
                    y_center += i * y_offset - len(results) * y_offset // 2
                    
                    x1 = max(0, x_center - rect_size // 2)
                    y1 = max(0, y_center - rect_size // 2)
                    x2 = min(width, x_center + rect_size // 2)
                    y2 = min(height, y_center + rect_size // 2)
                    
                    # Color basado en la confianza (verde = alta, rojo = baja)
                    color = (0, int(255 * score), int(255 * (1 - score)))
                    
                    # Dibujar rectángulo
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Añadir etiqueta en español
                    label_text = f"{label_es}: {score:.2f}"
                    cv2.putText(frame, label_text, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            return frame
            
        except Exception as e:
            print(f"Error en la detección: {e}")
            return frame
    
    def resize_image(self, img, width, height):
        """Redimensiona la imagen manteniendo la relación de aspecto"""
        img_width, img_height = img.size
        ratio = min(width/img_width, height/img_height)
        new_size = (int(img_width * ratio), int(img_height * ratio))
        return img.resize(new_size, Image.LANCZOS)

if __name__ == "__main__":
    root = tk.Tk()
    app = ObjectDetectionApp(root)
    root.mainloop()