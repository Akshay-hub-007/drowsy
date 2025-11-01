import serial
import time

arduino_port = 'COM3'
baud_rate = 9600

try:
    arduino = serial.Serial(arduino_port, baud_rate, timeout=1)
    time.sleep(2)
    print("✅ Arduino connected successfully!")
except Exception as e:
    print("⚠️ Could not connect to Arduino:", e)
    arduino = None

if arduino:
    while True:
        command = input("Enter command for Arduino (DROWSY / ALERT_OFF / exit): ").strip().upper()
        if command == "EXIT":
            break
        elif command in ["DROWSY", "ALERT_OFF"]:
            arduino.write((command + '\n').encode())
            time.sleep(0.1)
            response = arduino.readline().decode().strip()
            if response:
                print("Arduino says:", response)
        else:
            print("Unknown command.")

    arduino.close()
