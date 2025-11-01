import cv2
import dlib
import math
import pyttsx3
import time
import threading

# --- Threaded Speak Function ---
is_speaking = False

def speak(text):
    global is_speaking
    if is_speaking:   # skip if already speaking
        return

    def run_speech():
        global is_speaking
        is_speaking = True
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        engine.stop()
        is_speaking = False

    threading.Thread(target=run_speech, daemon=True).start()


# --- OpenCV + Dlib Setup ---
cap = cv2.VideoCapture(0)

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

def euclidean_dist(p1, p2):
    return math.dist(p1, p2)

def calculate_ear(eye_points):
    A = euclidean_dist(eye_points[1], eye_points[5])
    B = euclidean_dist(eye_points[2], eye_points[4])
    C = euclidean_dist(eye_points[0], eye_points[3])
    ear = (A + B) / (2.0 * C)
    return ear

def calculate_mar(mouth_points):
    A = euclidean_dist(mouth_points[13], mouth_points[19])
    B = euclidean_dist(mouth_points[14], mouth_points[18])
    C = euclidean_dist(mouth_points[15], mouth_points[17])
    D = euclidean_dist(mouth_points[12], mouth_points[16])
    mar = (A + B + C) / (3.0 * D)
    return mar


# --- Thresholds ---
EAR_THRESH = 0.25
MAR_THRESH = 0.2
CONSEC_FRAMES = 15

blink_counter = 0
yawn_counter = 0


while True:
    ret, frame = cap.read()
    if not ret:
        print("No video capture")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    if not faces:
        cv2.putText(frame, 'Please see the road', (60, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        speak("Please see the road")
        time.sleep(2)

    for face in faces:
        landmarks = predictor(gray, face)

        left_eye = [(landmarks.part(n).x, landmarks.part(n).y) for n in range(36, 42)]
        right_eye = [(landmarks.part(n).x, landmarks.part(n).y) for n in range(42, 48)]
        mouth = [(landmarks.part(n).x, landmarks.part(n).y) for n in range(48, 68)]

        left_ear = calculate_ear(left_eye)
        right_ear = calculate_ear(right_eye)
        ear = (left_ear + right_ear) / 2.0
        mar = calculate_mar(mouth)

        if ear < EAR_THRESH:
            blink_counter += 1
            if blink_counter >= 3:
                cv2.putText(frame, "Eyes Closed!", (30, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                
                speak("Eyes Closed! Wake up!")
        else:
            blink_counter = 0

        if mar > MAR_THRESH:
            yawn_counter += 1
            if yawn_counter >= CONSEC_FRAMES:
                cv2.putText(frame, "Yawning!", (30, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                speak("Yawning detected! Please stay alert!")
        else:
            yawn_counter = 0

        # Draw facial landmarks
        for n in range(68):
            x = landmarks.part(n).x
            y = landmarks.part(n).y
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

        # Show EAR & MAR values
        cv2.putText(frame, f"EAR: {ear:.2f}", (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"MAR: {mar:.2f}", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Facial Landmarks with Actions", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()
