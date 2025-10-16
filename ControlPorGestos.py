import cv2
import mediapipe as mp
import pyautogui
import time

mp_hands = mp.solutions.hands  #Modelo detección de manos
mp_draw = mp.solutions.drawing_utils  #Modelo para dibujar puntos y conexiones sobre las manos

# Hands() Inicializa el modelo de detección de manos
    # min_detection_confidence: Probabilidad mínima para que se considere que realmente hay una mano.
    # min_tracking_confidence: nivel mínimo de confianza para seguir los puntos ya detectados (tracking).
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.9)

#Captura el video, parámetro 0 toma la cámara por defecto del sistema
cap = cv2.VideoCapture(0) 

last_action_time = 0
cooldown_time = 1.0  # segundos de espera entre acciones

deteccion_activa = True  # Estado inicial de la detección

def fingers_up(hand_landmarks):
    """
    Determinar que dedos están levantados.
    
    Parámetros:
        hand_landmarks: Marcas dibujadas en la mano.
    
    Retorna:
        fingers (list): Lista de 5 elementos [pulgar, índice, medio, anular, meñique].
    """
    fingers = []

    # Puntos de referencia de cada dedo
    tips = [4, 8, 12, 16, 20]  # pulgar, índice, medio, anular, meñique

    # Detecta si el pulgar esta levantado en eje X
    if hand_landmarks.landmark[tips[0]].x < hand_landmarks.landmark[tips[0] - 1].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Comparación del resto de dedos en eje Y
    for id in range(1, 5):
        if hand_landmarks.landmark[tips[id]].y < hand_landmarks.landmark[tips[id] - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers
    # Ej:
    # [1, 0, 0, 0, 0]  # solo pulgar
    # [0, 1, 0, 0, 0]  # solo índice
    # [1, 1, 1, 1, 1]  # mano abierta

def detectar_gesto_y_accion(fingers, frame):
    """
    Detecta el gesto basado en los dedos levantados y ejecuta una acción multimedia.
    - Subir volumen: dedo índice arriba (cualquier mano)
    - Bajar volumen: pulgar levantado con mano IZQUIERDA
    - Pausar: mano abierta
    - Play: índice y medio levantados
    - Mute: puño cerrado
    
    Parámetros:
        fingers (list): Lista de 5 elementos [pulgar, índice, medio, anular, meñique].
        frame (numpy.ndarray): Imagen actual de la cámara.
    
    Retorna:
        frame (numpy.ndarray): Imagen con el texto de la acción dibujado.
    """
    global last_action_time, cooldown_time

    current_time = time.time()
    
    # Verifica si ya pasó el tiempo mínimo entre acciones
    if current_time - last_action_time < cooldown_time:
        return frame
    
    if fingers == [1, 0, 0, 0, 0]:  # solo pulgar levantado
        pyautogui.press("volumeup")
        cv2.putText(frame, "Subir volumen", (50,100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    elif fingers == [0, 0, 0, 0, 1]:  # solo meñique levantado
        pyautogui.press("volumedown")
        cv2.putText(frame, "Bajar volumen", (50,100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    elif fingers == [1,1,1,1,1]:  # mano abierta
        pyautogui.press("playpause")
        cv2.putText(frame, "Pausa", (50,100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    elif fingers == [0,0,0,0,0]:  # puño cerrado
        pyautogui.press("volumemute")
        cv2.putText(frame, "Mute", (50,100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,165,0), 2)
    
    last_action_time = current_time
    return frame

def alternar_deteccion(fingers):
    """
    Activa o desactiva la detección al hacer el gesto de dedo índice, meñique y pulgar levantados.
    
    Parámetros:
        fingers (list): Lista de 5 elementos [pulgar, índice, medio, anular, meñique].
    
    Retorna:
        frame (numpy.ndarray): Imagen con el texto de la acción dibujado.
    """
    global deteccion_activa
    if fingers == [1, 1, 0, 0, 1]:
        deteccion_activa = not deteccion_activa
        time.sleep(1)  # pequeña pausa para evitar múltiples cambios seguidos
        
        
   

print("\033[42m" + "Iniciado programa Control por Gestos... (Presiona ESC para salir)" + "\033[0m")

while True:
    ret, frame = cap.read() #lee fotograma por fotograma
    frame = cv2.flip(frame, 1) #efecto espejo
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
    result = hands.process(rgb)
    # result contiene:
    #   result.multi_hand_landmarks: lista con los 21 puntos de cada mano
    #   result.multi_handedness: si la mano es izquierda o derecha
    
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            fingers = fingers_up(hand_landmarks)
            
            alternar_deteccion(fingers)
            
            if deteccion_activa:
                frame = detectar_gesto_y_accion(fingers, frame)
    
    # Mostrar estado de detección en pantalla
    estado = "DETECCION ACTIVADA" if deteccion_activa else "DETECCION DESACTIVADA"
    color = (0,255,0) if deteccion_activa else (0,0,255)
    cv2.putText(frame, estado, (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    
    cv2.imshow("Control de Gestos", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()