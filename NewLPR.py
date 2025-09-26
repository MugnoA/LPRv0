# NewLPR.py
from cam import get_frames
import cv2

def procesar_stream():
    for frame in get_frames(fps=20):  # ajusta la tasa de FPS aquí
        cv2.imshow("Frame recibido", frame)

        # salir con 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    procesar_stream()