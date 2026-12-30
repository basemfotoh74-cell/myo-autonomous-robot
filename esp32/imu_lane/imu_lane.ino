// Task 1: follow the lane centre line sent by the Pi, using IMU + encoders at 200 Hz.
// If the Pi or the tape disappears, the robot keeps following the last known line.
// Task 2: the ultrasonic sensor starts a lane change here, without waiting for the Pi.
// BOOT starts a prepared run, and stops a running one.
#include <Arduino.h>
#include <Wire.h>
#include <MPU6050_light.h>
#include "lane_core.h"

const int ENA = 25, IN1 = 26, IN2 = 27;
const int ENB = 23, IN3 = 32, IN4 = 33;
const int LEFT_A = 18, LEFT_B = 19, RIGHT_A = 21, RIGHT_B = 22;
const float LEFT_COUNTS_PER_METER = 1889.0, RIGHT_COUNTS_PER_METER = -1896.0;
const int TRIG_PIN = 4, ECHO_PIN = 34;
const int SDA_PIN = 13, SCL_PIN = 14;

MPU6050 mpu(Wire);
LaneCore core;
volatile long leftCount = 0, rightCount = 0;
long previousLeft = 0, previousRight = 0;
portMUX_TYPE encoderMux = portMUX_INITIALIZER_UNLOCKED;
bool imuReady = false;
float yawOffset = 0;
int imuErrors = 0;
unsigned long previousUs = 0, lastTelemetry = 0;
char input[100];
size_t inputLength = 0;

void IRAM_ATTR leftISR() {
  portENTER_CRITICAL_ISR(&encoderMux);
  leftCount += digitalRead(LEFT_B) ? 1 : -1;
  portEXIT_CRITICAL_ISR(&encoderMux);
}
void IRAM_ATTR rightISR() {
  portENTER_CRITICAL_ISR(&encoderMux);
  rightCount += digitalRead(RIGHT_B) ? 1 : -1;
  portEXIT_CRITICAL_ISR(&encoderMux);
}

// The echo pulse is timed by an interrupt, so measuring never delays the steering.
volatile unsigned long echoRise = 0, echoWidth = 0, echoDelay = 0, pingUs = 0;
volatile int echoEdges = 0;
bool showPings = false;  // message P: report every raw pulse, for testing the sensor
volatile bool echoHigh = false, echoReady = false;
unsigned long lastPing = 0, lastPulse = 0;
bool waitingEcho = false;

void say(const char *text);

void IRAM_ATTR echoISR() {
  unsigned long now = micros();
  portENTER_CRITICAL_ISR(&encoderMux);
  ++echoEdges;
  if (digitalRead(ECHO_PIN)) { echoRise = now; echoHigh = true; }
  else if (echoHigh) { echoWidth = now - echoRise; echoDelay = echoRise - pingUs; echoHigh = false; echoReady = true; }
  portEXIT_CRITICAL_ISR(&encoderMux);
}

void updateRange(unsigned long now) {
  portENTER_CRITICAL(&encoderMux);
  bool ready = echoReady, high = echoHigh;
  unsigned long width = echoWidth, late = echoDelay;
  echoReady = false;
  portEXIT_CRITICAL(&encoderMux);
  if (ready) {
    lastPulse = now;
    if (showPings && core.state != LaneCore::RUNNING) {
      char text[50];
      snprintf(text, sizeof(text), "PING,%lu,%lu,%d", late, width, echoEdges);
      say(text);
    }
    if (waitingEcho) {
      waitingEcho = false;
      float metres = width / 5800.0f;
      core.range(metres >= 0.02f && metres <= 4.0f ? metres : -1.0f);
    }
  }
  if (now - lastPing < 60) return;
  if (waitingEcho) { waitingEcho = false; core.range(now - lastPulse > 1000 ? -2.0f : -1.0f); }
  if (high && now - lastPing < 300) return;  // Still finishing the previous pulse.
  lastPing = now;
  waitingEcho = true;
  echoEdges = 0;
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  pingUs = micros();
}

void setMotor(int en, int in1, int in2, int pwm) {
  if (pwm > 0) { digitalWrite(in1, LOW); digitalWrite(in2, HIGH); }
  if (pwm < 0) { digitalWrite(in1, HIGH); digitalWrite(in2, LOW); }
  ledcWrite(en, constrain(abs(pwm), 0, 255));
}
void applyMotors() {
  setMotor(ENA, IN1, IN2, core.left);
  setMotor(ENB, IN3, IN4, core.right);
}

void say(const char *text) {
  char body[60], out[80];
  snprintf(body, sizeof(body), "E,%s", text);
  int n = core.frame(out, sizeof(out), body);
  Serial.write((const uint8_t *)out, n);
}

void takeCounts(float &dl, float &dr) {
  portENTER_CRITICAL(&encoderMux);
  long l = leftCount, r = rightCount;
  portEXIT_CRITICAL(&encoderMux);
  dl = (l - previousLeft) / LEFT_COUNTS_PER_METER;
  dr = (r - previousRight) / RIGHT_COUNTS_PER_METER;
  previousLeft = l; previousRight = r;
}

void calibrate() {
  applyMotors();
  say("CALIBRATING");
  imuReady = false;
  for (int i = 0; i < 5 && !imuReady; ++i) {
    imuReady = mpu.begin() == 0;
    if (!imuReady) delay(100);
  }
  if (imuReady) {
    delay(500);
    mpu.calcOffsets(true, true);
    mpu.update();
    yawOffset = mpu.getAngleZ();
  }
  float a, b;
  takeCounts(a, b);
  imuErrors = 0;
  core.calibrated(imuReady);
  previousUs = micros();
}

bool bootPressed() {
  static bool previous = false;
  static unsigned long changed = 0;
  bool pressed = digitalRead(0) == LOW;
  if (pressed != previous && millis() - changed >= 40) {
    previous = pressed; changed = millis();
    return pressed;
  }
  return false;
}

void setup() {
  Serial.setRxBufferSize(1024);
  Serial.setTxBufferSize(1024);
  Serial.begin(115200);
  for (int pin : {IN1, IN2, IN3, IN4}) pinMode(pin, OUTPUT);
  pinMode(0, INPUT_PULLUP);
  pinMode(TRIG_PIN, OUTPUT);
  digitalWrite(TRIG_PIN, LOW);
  pinMode(ECHO_PIN, INPUT);
  attachInterrupt(ECHO_PIN, echoISR, CHANGE);
  for (int pin : {LEFT_A, LEFT_B, RIGHT_A, RIGHT_B}) pinMode(pin, INPUT_PULLUP);
  attachInterrupt(LEFT_A, leftISR, RISING);
  attachInterrupt(RIGHT_A, rightISR, RISING);
  bool ok = ledcAttach(ENA, 1000, 8);
  ok = ledcAttach(ENB, 1000, 8) && ok;
  applyMotors();
  Wire.begin(SDA_PIN, SCL_PIN, 100000);
  Wire.setTimeOut(20);
  if (!ok) core.stop(LaneCore::FAULT, "PWM_FAILED");
  say("HELLO_LANE1");
  previousUs = micros();
}

void loop() {
  unsigned long now = millis();
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') { input[inputLength] = 0; if (input[0] == '$' && input[1] == 'P') showPings = !showPings; else core.receive(input, now); inputLength = 0; }
    else if (c == '$') { input[0] = c; inputLength = 1; }
    else if (c != '\r' && inputLength > 0 && inputLength < sizeof(input) - 1) input[inputLength++] = c;
  }
  if (bootPressed()) {
    if (core.state == LaneCore::RUNNING) core.stop(LaneCore::DONE, "BOOT_STOP");
    else if (core.state == LaneCore::READY) core.start(now);
  }
  if (core.calibrationRequested) calibrate();
  updateRange(now);

  unsigned long us = micros(), elapsed = us - previousUs;
  if (elapsed >= 5000) {
    previousUs = us;
    if (imuReady) {
      Wire.beginTransmission(mpu.getAddress());
      if (Wire.endTransmission() == 0) { mpu.update(); imuErrors = 0; }
      else if (++imuErrors >= 20 && core.state == LaneCore::RUNNING) core.stop(LaneCore::FAULT, "IMU_LOST");
    }
    float dl, dr;
    takeCounts(dl, dr);
    double yaw = imuReady ? (mpu.getAngleZ() - yawOffset) * DEG_TO_RAD : 0.0;
    core.step(now, elapsed / 1000000.0f, dl, dr, yaw, imuReady ? mpu.getGyroZ() : 0.0f);
    applyMotors();
  }
  if (core.event) { say(core.event); core.event = nullptr; }
  if (now - lastTelemetry >= 20 && Serial.availableForWrite() > 160) {
    lastTelemetry = now;
    char out[150];
    int n = core.telemetry(out, sizeof(out), now);
    Serial.write((const uint8_t *)out, n);
  }
}
