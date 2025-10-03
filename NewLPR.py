
# --- IMPORTS Y MODELO ---
from ultralytics import YOLO
import easyocr
import cv2
from cam import get_frames

model = YOLO(r'C:\Users\alvar\Documents\LPR\YoloV8\best.pt')
reader = easyocr.Reader(['en'])
placas_detectadas = []

def get_frame_source():
    mode = int(input("Selecciona el modo de entrada (1 para cámara IP, 2 para video local): "))
    if mode == 1:
        return get_frames(fps=4)
    elif mode == 2:
        video_path = r'C:\Users\alvar\Videos\bambu.mp4' #input("Introduce la ruta del video local: ")
        cap = cv2.VideoCapture(video_path)
        def frame_gen():
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                yield frame
            cap.release()
        return frame_gen()
    else:
        raise ValueError("Modo no válido")

def process_frame(frame):
    results = model(frame)
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            placa_recortada = frame[y1:y2, x1:x2]
            if placa_recortada.size > 0:
                resultado_ocr = reader.readtext(placa_recortada)
            else:
                resultado_ocr = None
            if resultado_ocr:
                texto_placa = resultado_ocr[0][-2]
                texto_placa_limpio = ''.join(filter(str.isalnum, texto_placa)).upper()
                if len(texto_placa_limpio) > 4:
                    if texto_placa_limpio not in placas_detectadas:
                        placas_detectadas.append(texto_placa_limpio)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                    cv2.putText(frame, texto_placa_limpio, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    return frame

def main():
    frame_source = get_frame_source()
    for frame in frame_source:
        frame_proc = process_frame(frame)
        cv2.imshow("Detección de placas", frame_proc)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()
    print("Placas detectadas:", placas_detectadas)

if __name__ == "__main__":
    main()