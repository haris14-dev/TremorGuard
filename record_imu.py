
import serial
import csv
import time

# Configuration
PORT = "COM3"
BAUD = 115200
DURATION = 10
FILENAME = "relaxed.csv"

print("Connecting to ESP32...")

try:
    ser = serial.Serial(PORT, BAUD, timeout=2)
    time.sleep(2)
    ser.reset_input_buffer()

    print("Connected successfully!")
    print("Keep the MPU6050 completely stationary.")
    print("Recording starts in 3 seconds...")

    time.sleep(3)

    count = 0
    start = time.time()

    with open(FILENAME, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow(["Time_us", "AccX", "AccY", "AccZ"])

        print("\nRECORDING...")

        while time.time() - start < DURATION:

            line = ser.readline().decode(
                "utf-8", errors="ignore"
            ).strip()

            try:
                values = [float(x) for x in line.split(",")]

                if len(values) == 4:
                    writer.writerow(values)
                    count += 1

            except ValueError:
                continue

    elapsed = time.time() - start
    ser.close()

    print("\nRecording complete!")
    print(f"Saved: {FILENAME}")
    print(f"Samples: {count}")
    print(f"Duration: {elapsed:.2f} seconds")
    print(f"Approximate rate: {count / elapsed:.2f} Hz")

except serial.SerialException as e:
    print(f"Serial connection error: {e}")

except Exception as e:
    print(f"Error: {e}")
