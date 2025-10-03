#Código probando 
#Importar las librerías
from ultralytics import YOLO
import easyocr 
import cv2  
import numpy as np
from cam import get_frames

#Cargamos el modelo en formato .pt
model = YOLO(r'C:\Users\alvar\Documents\LPR\YoloV8\best.pt')

#Simulamos una base de datos para comparar el acceso
PLV = ["ABC123", "XYZ789", "FGH456", "GRN147"]

#Especificamos el idioma
reader = easyocr.Reader(['en']) #, model_storage_directory=r"C:\Users\alvar\Documents\LPR\models"

def procesar_imagen(ruta_imagen):
    # Leer la imagen
    frame = cv2.imread(ruta_imagen)
    # Realizar la detección de matrículas
    results = model(frame)

    for result in results:
        for box in result.boxes:
            # Obtener las coordenadas del bounding box
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Recortar la región de la matrícula
            placa_recortada = frame[y1:y2, x1:x2]

            # Realizar OCR en la matrícula recortada
            resultado_ocr = reader.readtext(placa_recortada)

            if resultado_ocr:
                texto_placa = resultado_ocr[0][-2]
                texto_placa_limpio = ''.join(filter(str.isalnum, texto_placa)).upper()

                # Validar la matrícula
                if texto_placa_limpio in PLV:
                    print(f"Placa VÁLIDA detectada: {texto_placa_limpio}")
                    # Dibujar un rectángulo verde para placas válidas
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, texto_placa_limpio, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                else:
                    print(f"Placa NO VÁLIDA detectada: {texto_placa_limpio}")
                    # Dibujar un rectángulo rojo para placas no válidas
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, texto_placa_limpio, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)


    # Mostrar la imagen con los resultados
    if 'placa_recortada' in locals() and placa_recortada is not None:
        cv2.imshow('Placa recortada', placa_recortada)
    Rframe = cv2.resize(frame, (800, 600)) # Redimensionar la imagen para que quepa en la pantalla
    cv2.imshow('Resultado', Rframe)
    cv2.waitKey(0)              # Espera una tecla
    cv2.destroyAllWindows()
# Llama a la función con la ruta de tu imagen de prueba
procesar_imagen(r'C:\Users\alvar\Documents\LPR\Dataset\test\images\76.jpg')