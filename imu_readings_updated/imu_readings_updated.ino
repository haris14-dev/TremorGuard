
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>

Adafruit_MPU6050 mpu;

const unsigned long INTERVAL_US = 20000;
unsigned long nextSample;

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);

  if (!mpu.begin(0x68)) {
  if (!mpu.begin(0x69)) {
    Serial.println("ERROR: MPU6050 not detected!");
    while (1) delay(100);
  }
}

  mpu.setAccelerometerRange(MPU6050_RANGE_4_G);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);

  delay(1000);

  Serial.println("Time_us,AccX,AccY,AccZ");

  nextSample = micros();
}

void loop() {
  if ((long)(micros() - nextSample) >= 0) {

    unsigned long timestamp = micros();
    nextSample += INTERVAL_US;

    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp);

    Serial.print(timestamp);
    Serial.print(",");
    Serial.print(a.acceleration.x, 5);
    Serial.print(",");
    Serial.print(a.acceleration.y, 5);
    Serial.print(",");
    Serial.println(a.acceleration.z, 5);
  }
}
