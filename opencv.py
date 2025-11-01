import cv2
import dlib
import math
import pyttsx3
import time
import threading
import speech_recognition as sr
import queue
import serial
import serial.tools.list_ports
from collections import deque
from datetime import datetime
from typing import Dict, Any, Optional, List
from enum import Enum
from pydantic import BaseModel, Field
import logging
import os
from dotenv import load_dotenv
import tkinter as tk
from add_tools import get_location

# Load environment variables
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============= Enhanced State Management =============

class DriverStatus(str, Enum):
    AWAKE = "awake"
    DROWSY = "drowsy"
    DISTRACTED = "distracted"
    ALERT = "alert"
    UNKNOWN = "unknown"

class AlertLevel(str, Enum):
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"

class EnhancedDriverState(BaseModel):
    messages: List[str] = Field(default_factory=list)
    driver_status: DriverStatus = DriverStatus.AWAKE
    alert_level: AlertLevel = AlertLevel.NORMAL
    active_task: Optional[str] = None
    tool_results: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    # Safety metrics from computer vision
    drowsiness_score: float = Field(default=0.0, ge=0.0, le=1.0)
    ear_value: float = 0.0
    mar_value: float = 0.0
    head_tilt_value: float = 0.0
    
    # Real-time detection states
    blink_counter: int = 0
    yawn_counter: int = 0
    no_face_counter: int = 0
    
    last_alert_time: Optional[datetime] = None
    consecutive_warnings: int = 0
    
    conversation_context: List[str] = Field(default_factory=list)
    last_interaction_time: Optional[datetime] = None
    current_location: Optional[Dict[str, Any]] = None

# ============= Tools =============

def get_weather(location: str = "current") -> Dict[str, Any]:
    return {
        "location": location,
        "temperature": "22°C",
        "conditions": "Clear",
        "visibility": "Good"
    }

def play_music(genre: str = "energetic") -> Dict[str, Any]:
    return {
        "action": "playing_music",
        "genre": genre,
        "status": "success"
    }

def send_alert(message: str, level: str = "warning") -> Dict[str, Any]:
    return {
        "alert_sent": True,
        "message": message,
        "level": level,
        "timestamp": datetime.now().isoformat()
    }

def suggest_rest_stop() -> Dict[str, Any]:
    return {
        "rest_stops": [
            {"name": "Highway Rest Area", "distance": "5 km"},
            {"name": "Service Station", "distance": "8 km"}
        ]
    }

tools = [get_location, get_weather, play_music, send_alert, suggest_rest_stop]

# ============= Voice Recognition System =============

class VoiceCommandProcessor:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        self.voice_queue = queue.Queue()
        self.is_listening = False
        self.wake_words = ["hey assistant", "hello assistant", "assistant"]
        
        # Adjust for ambient noise
        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=1)
            
    def start_listening(self):
        """Start continuous voice recognition in background"""
        self.is_listening = True
        thread = threading.Thread(target=self._listen_continuously)
        thread.daemon = True
        thread.start()
        
    def stop_listening(self):
        """Stop voice recognition"""
        self.is_listening = False
        
    def _listen_continuously(self):
        """Continuously listen for voice commands"""
        while self.is_listening:
            try:
                with self.microphone as source:
                    audio = self.recognizer.listen(source, timeout=1, phrase_time_limit=3)
                    
                try:
                    text = self.recognizer.recognize_google(audio).lower()
                    
                    if any(wake_word in text for wake_word in self.wake_words):
                        command = text
                        for wake_word in self.wake_words:
                            command = command.replace(wake_word, "").strip()
                        
                        if command:
                            self.voice_queue.put(command)
                        else:
                            self.voice_queue.put("listening")
                    
                    elif any(emergency in text for emergency in ["help", "emergency", "pull over"]):
                        self.voice_queue.put(text)
                        
                except sr.UnknownValueError:
                    continue
                except sr.RequestError as e:
                    logger.error(f"Speech recognition error: {e}")
                    
            except sr.WaitTimeoutError:
                continue
            except Exception as e:
                logger.error(f"Voice processing error: {e}")
                time.sleep(1)
    
    def get_voice_command(self):
        """Get voice command from queue if available"""
        try:
            return self.voice_queue.get_nowait()
        except queue.Empty:
            return None


class IntegratedDrowsinessDetector:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
        self.voice_processor = VoiceCommandProcessor()
        
        # Arduino connection
        self.arduino = None
        self.init_arduino()
        
        self.last_speech_time = {}
        self.speech_intervals = {
            "Please keep your eyes on the road": 5.0,
            "Wake up! Eyes detected closed": 2.0,
            "Yawning detected! Please stay alert": 4.0,
            "Head position alert": 3.0,
        }
        
        self.EAR_THRESH = 0.25
        self.MAR_THRESH = 0.65
        self.HEAD_TILT_THRESH = 15
        self.CONSEC_FRAMES = 20
        self.ALERT_FRAMES = 3
        
        self.alert_state = {
            'drowsy': False,
            'yawning': False,
            'no_face': False,
            'head_tilt': False
        }
        
        # Speech engine and queue
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 150)
        self.engine.setProperty('volume', 1)
        self.speech_queue = queue.Queue()
        self.speech_thread = threading.Thread(target=self.speech_worker, daemon=True)
        self.speech_thread.start()
        
        # UI overlay state for OpenCV window
        self.last_location_text = ""
        self.last_location_time = 0.0
        self.button_rect = None
    
    def init_arduino(self):
        """Initialize Arduino connection"""
        try:
            ports = serial.tools.list_ports.comports()
            arduino_port = None
            
            for port in ports:
                if 'Arduino' in port.description or 'CH340' in port.description or 'USB' in port.description:
                    arduino_port = port.device
                    break
            
            if arduino_port:
                self.arduino = serial.Serial(arduino_port, 9600, timeout=1)
                time.sleep(2)  # Wait for Arduino to initialize
                logger.info(f"Arduino connected on {arduino_port}")
                print(f"✓ Arduino connected on {arduino_port}")
            else:
                logger.warning("Arduino not found. Buzzer alerts disabled.")
                print("⚠ Arduino not found. Buzzer alerts disabled.")
                
        except Exception as e:
            logger.error(f"Failed to connect to Arduino: {e}")
            print(f"✗ Failed to connect to Arduino: {e}")
            self.arduino = None
    
    def send_arduino_command(self, command: str):
        """Send a command to Arduino if connected"""
        if self.arduino:
            try:
                self.arduino.write((command + '\n').encode())
                time.sleep(0.05)
                if self.arduino.in_waiting > 0:
                    response = self.arduino.readline().decode().strip()
                    if response:
                        logger.info(f"Arduino response: {response}")
            except Exception as e:
                logger.error(f"Arduino communication error: {e}")
    
    def speak_async(self, text):
        current_time = time.time()
        min_interval = self.speech_intervals.get(text, 3.0)
        if text in self.last_speech_time:
            if current_time - self.last_speech_time[text] < min_interval:
                return
        self.last_speech_time[text] = current_time
        self.speech_queue.put(text)

    def speech_worker(self):
        while True:
            text = self.speech_queue.get()
            if text is None:
                break
            try:
                self.engine.say(text)
                self.engine.runAndWait()
            except Exception as e:
                logger.error(f"Speech error: {e}")
            self.speech_queue.task_done()
    
    def euclidean_dist(self, p1, p2):
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    
    def calculate_ear(self, eye_points):
        A = self.euclidean_dist(eye_points[1], eye_points[5])
        B = self.euclidean_dist(eye_points[2], eye_points[4])
        C = self.euclidean_dist(eye_points[0], eye_points[3])
        return (A + B) / (2.0 * C)
    
    def calculate_mar(self, mouth_points):
        A = self.euclidean_dist(mouth_points[13], mouth_points[19])
        B = self.euclidean_dist(mouth_points[14], mouth_points[18])
        C = self.euclidean_dist(mouth_points[15], mouth_points[17])
        D = self.euclidean_dist(mouth_points[12], mouth_points[16])
        return (A + B + C) / (3.0 * D)
    
    def calculate_head_pose(self, landmarks):
        left_eye_corner = (landmarks.part(36).x, landmarks.part(36).y)
        right_eye_corner = (landmarks.part(45).x, landmarks.part(45).y)
        dx = right_eye_corner[0] - left_eye_corner[0]
        dy = right_eye_corner[1] - left_eye_corner[1]
        angle = math.degrees(math.atan2(dy, dx))
        return abs(angle)
    
    def process_voice_command(self, command, current_state):
        """Simple, local processing for voice commands"""
        cmd = command.lower()

        try:
            if "location" in cmd or "where" in cmd:
                loc = get_location()
                current_state.current_location = loc
                text = f"Your current location is {loc.get('location')} at {loc.get('coordinates')}"
                self.speak_async(text)

            elif "weather" in cmd:
                w = get_weather()
                text = f"Weather: {w.get('temperature')}, {w.get('conditions')}"
                self.speak_async(text)

            elif "music" in cmd or "play" in cmd:
                res = play_music()
                self.speak_async(f"Playing {res.get('genre')} music")

            else:
                self.speak_async("Sorry, I couldn't process that command locally.")

            return current_state

        except Exception as e:
            logger.error(f"Error processing voice command: {e}")
            self.speak_async("Sorry, I couldn't process that command")
            return current_state
    
    def analyze_driver_state(self, state):
        """Analyze driver state from computer vision data and update status"""
        drowsiness_factors = 0
        
        if state.ear_value < self.EAR_THRESH:
            drowsiness_factors += 0.4
        if state.mar_value > self.MAR_THRESH:
            drowsiness_factors += 0.3
        if state.head_tilt_value > self.HEAD_TILT_THRESH:
            drowsiness_factors += 0.2
        if state.no_face_counter > 60:
            drowsiness_factors += 0.5
        
        state.drowsiness_score = min(1.0, drowsiness_factors)
        
        if state.drowsiness_score > 0.7:
            state.driver_status = DriverStatus.DROWSY
            state.alert_level = AlertLevel.CRITICAL
        elif state.drowsiness_score > 0.4:
            state.driver_status = DriverStatus.DROWSY
            state.alert_level = AlertLevel.WARNING
        else:
            state.driver_status = DriverStatus.AWAKE
            state.alert_level = AlertLevel.NORMAL
        
        return state
    
    def on_get_location(self):
        """Handle location button click"""
        try:
            loc = get_location()
            text = f"Location: {loc.get('location')} ({loc.get('coordinates')})"
            if hasattr(self, 'current_state'):
                self.current_state.current_location = loc
            print(text)
            self.last_location_text = text
            self.last_location_time = time.time()
            self.speak_async(text)
        except Exception as e:
            logger.error(f"Error getting location: {e}")
            self.speak_async("Unable to retrieve location")

    def start_ui(self):
        """Start Tkinter UI in separate thread"""
        def ui_thread():
            root = tk.Tk()
            root.title("Assistant Controls")
            btn = tk.Button(root, text="Get Location", command=self.on_get_location)
            btn.pack(padx=10, pady=10)
            root.mainloop()

        t = threading.Thread(target=ui_thread, daemon=True)
        t.start()

    def _on_mouse(self, event, x, y, flags, param):
        """Mouse callback for OpenCV window to detect button clicks"""
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.button_rect:
                x1, y1, x2, y2 = self.button_rect
                if x1 <= x <= x2 and y1 <= y <= y2:
                    try:
                        self.on_get_location()
                    except Exception as e:
                        logger.error(f"Error handling on-screen button click: {e}")
    
    def run(self):
        """Main execution loop"""
        print("=" * 60)
        print("Integrated Voice-Controlled Drowsiness Detection System")
        print("=" * 60)
        print("Voice commands: 'Hey assistant [command]' or emergency words")
        print("Press 'ESC' to exit, 'R' to reset")
        print("=" * 60)
        
        # Start voice recognition
        self.voice_processor.start_listening()
        self.speak_async("Voice controlled drowsiness detection system started")
        
        # Initialize state
        current_state = EnhancedDriverState(
            messages=[],
            driver_status=DriverStatus.AWAKE
        )
        self.current_state = current_state
        self.start_ui()
        
        blink_counter = 0
        yawn_counter = 0
        no_face_counter = 0
        
        fps_counter = 0
        start_time = time.time()
        current_fps = 0
        
        window_name = "Voice-Controlled Drowsiness Detection System"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, self._on_mouse)

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to capture video")
                    break
                
                frame = cv2.flip(frame, 1)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.detector(gray)
                
                # Calculate FPS
                fps_counter += 1
                if fps_counter % 30 == 0:
                    elapsed_time = time.time() - start_time
                    current_fps = fps_counter / elapsed_time if elapsed_time > 0 else 0
                    fps_counter = 0
                    start_time = time.time()
                
                ear = mar = head_tilt = 0.0
                
                # Process faces
                if not faces:
                    no_face_counter += 1
                    if no_face_counter >= 60:
                        cv2.putText(frame, 'ATTENTION: Keep eyes on road!', (50, 70), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                        if not self.alert_state['no_face']:
                            self.speak_async("Please keep your eyes on the road")
                            self.alert_state['no_face'] = True
                    else:
                        cv2.putText(frame, f'Searching for face... ({no_face_counter}/60)', 
                                   (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                else:
                    no_face_counter = 0
                    self.alert_state['no_face'] = False
                    
                    for face in faces:
                        landmarks = self.predictor(gray, face)
                        
                        # Extract features
                        left_eye = [(landmarks.part(n).x, landmarks.part(n).y) for n in range(36, 42)]
                        right_eye = [(landmarks.part(n).x, landmarks.part(n).y) for n in range(42, 48)]
                        mouth = [(landmarks.part(n).x, landmarks.part(n).y) for n in range(48, 68)]
                        
                        # Calculate metrics
                        left_ear = self.calculate_ear(left_eye)
                        right_ear = self.calculate_ear(right_eye)
                        ear = (left_ear + right_ear) / 2.0
                        mar = self.calculate_mar(mouth)
                        head_tilt = self.calculate_head_pose(landmarks)
                        
                        # Drowsiness detection with Arduino buzzer
                        if ear < self.EAR_THRESH:
                            blink_counter += 1
                            if blink_counter >= self.ALERT_FRAMES:
                                cv2.putText(frame, "DROWSY: Eyes closed!", (30, 140), 
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
                                if not self.alert_state['drowsy']:
                                    self.speak_async("Wake up! Eyes detected closed")
                                    self.send_arduino_command("DROWSY")  # Turn ON buzzer
                                    self.alert_state['drowsy'] = True
                        else:
                            if blink_counter > 0:
                                blink_counter = max(0, blink_counter - 1)
                            if blink_counter == 0:
                                if self.alert_state['drowsy']:
                                    self.send_arduino_command("ALERT_OFF")  # Turn OFF buzzer
                                self.alert_state['drowsy'] = False
                        
                        # Yawning detection
                        if mar > self.MAR_THRESH:
                            yawn_counter += 1
                            if yawn_counter >= self.CONSEC_FRAMES:
                                cv2.putText(frame, "YAWNING: Stay alert!", (30, 200), 
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 3)
                                if not self.alert_state['yawning']:
                                    self.speak_async("Yawning detected! Please stay alert")
                                    self.alert_state['yawning'] = True
                        else:
                            if yawn_counter > 0:
                                yawn_counter = max(0, yawn_counter - 1)
                            if yawn_counter == 0:
                                self.alert_state['yawning'] = False
                        
                        # Draw landmarks
                        for point in left_eye + right_eye:
                            cv2.circle(frame, point, 2, (0, 255, 0), -1)
                        for i in [48, 54, 51, 57]:
                            point = (landmarks.part(i).x, landmarks.part(i).y)
                            cv2.circle(frame, point, 2, (255, 0, 0), -1)
                
                # Update state
                current_state.ear_value = ear
                current_state.mar_value = mar
                current_state.head_tilt_value = head_tilt
                current_state.blink_counter = blink_counter
                current_state.yawn_counter = yawn_counter
                current_state.no_face_counter = no_face_counter
                
                # Process voice commands
                voice_command = self.voice_processor.get_voice_command()
                if voice_command:
                    print(f"Voice command received: {voice_command}")
                    
                    if voice_command == "listening":
                        self.speak_async("I'm listening")
                    else:
                        current_state = self.process_voice_command(voice_command, current_state)
                
                # Draw interface
                self.draw_interface(frame, ear, mar, head_tilt, current_fps, faces)
                
                # Draw location button
                h, w = frame.shape[:2]
                bx1, by1 = w - 220, 10
                bx2, by2 = w - 10, 50
                
                self.button_rect = (bx1, by1, bx2, by2)
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), (50, 50, 200), -1)
                cv2.putText(frame, "Get Location", (bx1 + 10, by1 + 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Show location text
                if self.last_location_text and (time.time() - self.last_location_time) < 30:
                    cv2.putText(frame, self.last_location_text, (10, 60), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 50), 2)
                
                cv2.imshow(window_name, frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
                elif key == ord('r') or key == ord('R'):
                    blink_counter = yawn_counter = no_face_counter = 0
                    self.alert_state = {k: False for k in self.alert_state}
                    self.last_speech_time.clear()
                    self.send_arduino_command("ALERT_OFF")  # Turn off buzzer on reset
                    print("System reset")
                    
        except KeyboardInterrupt:
            print("\nShutting down...")
        finally:
            self.cleanup()
    
    def draw_interface(self, frame, ear, mar, head_tilt, fps, faces):
        """Draw the user interface"""
        # Metrics display
        if faces:
            ear_color = (0, 0, 255) if ear < self.EAR_THRESH else (0, 255, 0)
            cv2.putText(frame, f"EAR: {ear:.3f}", (30, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, ear_color, 2)
            
            mar_color = (255, 0, 0) if mar > self.MAR_THRESH else (0, 255, 0)
            cv2.putText(frame, f"MAR: {mar:.3f}", (300, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, mar_color, 2)
        else:
            cv2.putText(frame, "EAR: --- (No face)", (30, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
        
        # FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 120, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Voice and Arduino status
        voice_status = "Voice: Active"
        cv2.putText(frame, voice_status, (30, frame.shape[0] - 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        arduino_status = "Arduino: Connected" if self.arduino else "Arduino: Disconnected"
        arduino_color = (0, 255, 0) if self.arduino else (0, 0, 255)
        cv2.putText(frame, arduino_status, (250, frame.shape[0] - 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, arduino_color, 2)
        
        # Status
        status_y = frame.shape[0] - 40
        status_color = (0, 255, 0)
        status_text = "DRIVER ALERT & FOCUSED"
        
        if any(self.alert_state.values()):
            status_color = (0, 0, 255)
            status_text = "DROWSINESS DETECTED!"
        
        cv2.putText(frame, status_text, (50, status_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 3)
        
        # Instructions
        cv2.putText(frame, "Say: 'Hey assistant [command]' | ESC: Exit | R: Reset", 
                    (50, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    def cleanup(self):
        """Clean up resources"""
        print("\nCleaning up...")
        self.voice_processor.stop_listening()
        
        # Turn off buzzer before closing
        if self.arduino:
            self.send_arduino_command("ALERT_OFF")
            time.sleep(0.5)
            self.arduino.close()
            logger.info("Arduino connection closed")
            print("✓ Arduino connection closed")
        
        self.cap.release()
        cv2.destroyAllWindows()
        self.speech_queue.put(None)
        self.speech_thread.join(timeout=2)
        print("✓ System shutdown complete")

# ============= Main Execution =============

def main():
    """Main execution function"""
    try:
        detector = IntegratedDrowsinessDetector()
        detector.run()
    except Exception as e:
        logger.error(f"System error: {e}")
        print(f"Error: {e}")

if __name__ == "__main__":
    main()