# src/wpreal/arduino_initialization.py
import serial
import serial.tools.list_ports
import time


def find_arduino_port():
    ports = serial.tools.list_ports.comports()
    for port in ports:
        if "Arduino" in port.description or "Arduino" in port.manufacturer:
            return port.device
        # if port.vid == 0x2341 and port.pid == 0x8037:  # Pro Micro
        #     return port.device

    print(" Не удалось найти Arduino.")
    return None


def connect_to_arduino(baud_rate=115200):
    arduino_port = find_arduino_port()
    if not arduino_port:
        return None

    try:
        ser = serial.Serial(arduino_port, baud_rate, timeout=1, write_timeout=5)
        time.sleep(2)
        print(f" Подключено к {arduino_port} со скоростью {baud_rate}")
        return ser
    except serial.SerialException as e:
        print(f" Не удалось открыть порт {arduino_port}: {e}")
        return None