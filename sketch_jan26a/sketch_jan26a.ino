#include <TMCStepper.h>
#include <Servo.h>

/************** STEPPER SETUP ****************/
#define EN_PIN 7
#define DIR_PIN 8
#define STEP_PIN 9

#define CS_PIN 10
#define MOSI_PIN 11
#define MISO_PIN 12
#define SCK_PIN 13

#define R_SENSE 0.075f

TMC5160Stepper tmc = TMC5160Stepper(CS_PIN, R_SENSE);

const long stepsPerRevolution = 200 * 16;
const long halfRotationSteps = stepsPerRevolution * 0.49;

long currentPosition = halfRotationSteps;
bool stepperEnabled = true;

/************** BLTOUCH SETUP ****************/
Servo bltouch;
const int servoPin = 4;
const int probePin = 3;

bool lastPressed = false;
bool bltouchEnabled = false;

/* --- Proper BLTouch Command Angles --- */
#define BL_DEPLOY 10
#define BL_STOW   60
#define BL_RESET  90

void deployProbe() {
  bltouch.write(BL_DEPLOY);
  delay(300);
}

void retractProbe() {
  bltouch.write(BL_STOW);
  delay(300);
}

void clearProbeError() {
  bltouch.write(BL_RESET);
  delay(300);
}

void fullProbeResetCycle() {
  clearProbeError();
  retractProbe();
  delay(300);
  deployProbe();
  delay(300);
}

/************** VACUUM SETUP ****************/
const int VACUUM_PIN = 5;
bool vacuumOn = false;

/************** HELPER FUNCTIONS ****************/
void moveTo(long targetPosition) {
  long stepsToMove = targetPosition - currentPosition;
  if (stepsToMove == 0) return;

  digitalWrite(DIR_PIN, stepsToMove > 0 ? HIGH : LOW);

  for (long i = 0; i < abs(stepsToMove); i++) {
    digitalWrite(STEP_PIN, HIGH);
    delayMicroseconds(500);
    digitalWrite(STEP_PIN, LOW);
    delayMicroseconds(500);
  }

  currentPosition = targetPosition;
}

void setup() {

  /************ STEPPER INIT *************/
  pinMode(EN_PIN, OUTPUT);
  digitalWrite(EN_PIN, HIGH);

  pinMode(DIR_PIN, OUTPUT);
  digitalWrite(DIR_PIN, LOW);

  pinMode(STEP_PIN, OUTPUT);
  digitalWrite(STEP_PIN, LOW);

  pinMode(CS_PIN, OUTPUT);
  digitalWrite(CS_PIN, HIGH);

  pinMode(MOSI_PIN, OUTPUT);
  digitalWrite(MOSI_PIN, LOW);

  pinMode(MISO_PIN, INPUT);
  digitalWrite(MISO_PIN, HIGH);

  pinMode(SCK_PIN, OUTPUT);
  digitalWrite(SCK_PIN, LOW);

  tmc.begin();
  tmc.toff(4);
  tmc.blank_time(24);
  tmc.microsteps(16);
  tmc.rms_current(400);

  digitalWrite(EN_PIN, LOW);

  /************ BLTOUCH INIT *************/
  bltouch.attach(servoPin);
  pinMode(probePin, INPUT_PULLUP);

  delay(1000);             // allow BLTouch self-test
  clearProbeError();       // clear possible alarm
  retractProbe();          // start safely stowed

  /************ VACUUM INIT *************/
  pinMode(VACUUM_PIN, OUTPUT);
  digitalWrite(VACUUM_PIN, LOW);

  /************ SERIAL INIT *************/
  Serial.begin(115200);
  while (!Serial);

  Serial.println("Ready. Commands: l/m/r/+/- (stepper), b (BLTouch), s (stepper), d/u/p (probe), v/x (vacuum)");
}

void loop() {

  if (Serial.available() > 0) {
    char command = Serial.read();

    /* Mode switching */
    if (command == 'b') {
      bltouchEnabled = true;
      stepperEnabled = false;
      deployProbe();
      Serial.println("BLTouch mode ON");
    }

    else if (command == 's') {
      bltouchEnabled = false;
      stepperEnabled = true;
      retractProbe();
      Serial.println("Stepper mode ON");
    }

    /* Stepper controls */
    if (stepperEnabled) {
      if (command == 'l') {
        moveTo(-halfRotationSteps);
        Serial.println("Left");
      }
      else if (command == 'r') {
        moveTo(halfRotationSteps);
        Serial.println("Right");
      }
      else if (command == 'm') {
        moveTo(0);
        Serial.println("Middle");
      }
      else if (command == '+') {
        // Step up 38 full steps (608 microsteps)
        moveTo(currentPosition + (38 * 16));
        Serial.println("Step+38");
      }
      else if (command == '-') {
        // Step down 38 full steps (608 microsteps)
        moveTo(currentPosition - (38 * 16));
        Serial.println("Step-38");
      }
    }

    /* Manual BLTouch controls */
    if (command == 'd') {
      deployProbe();
      Serial.println("Deployed");
    }

    else if (command == 'u') {
      retractProbe();
      Serial.println("Retracted");
    }

    else if (command == 'p') {
      fullProbeResetCycle();
      lastPressed = false;
      Serial.write('R');
    }

    /* Vacuum controls */
    if (command == 'v') {
      digitalWrite(VACUUM_PIN, HIGH);
      vacuumOn = true;
      Serial.println("Vacuum ON");
    }

    else if (command == 'x') {
      digitalWrite(VACUUM_PIN, LOW);
      vacuumOn = false;
      Serial.println("Vacuum OFF");
    }
  }

  /************** BLTOUCH TRIGGER DETECTION (UNCHANGED) **************/
  if (bltouchEnabled) {
    bool pressed = (digitalRead(probePin) == HIGH);

    if (pressed && !lastPressed) {
      Serial.write('T');
    }

    lastPressed = pressed;
  }

  /************** STEPPER ERROR CHECKING **************/
  static uint32_t last_time = 0;
  uint32_t ms = millis();

  if ((ms - last_time) > 1000) {
    last_time = ms;

    if (tmc.diag0_error()) { Serial.println(F("ERR: DIAG0")); }
    if (tmc.ot()) { Serial.println(F("ERR: Overtemp")); }
    if (tmc.otpw()) { Serial.println(F("ERR: Overtemp PW")); }
    if (tmc.s2ga()) { Serial.println(F("ERR: Short GND A")); }
    if (tmc.s2gb()) { Serial.println(F("ERR: Short GND B")); }
    if (tmc.ola()) { Serial.println(F("ERR: Open Load A")); }
    if (tmc.olb()) { Serial.println(F("ERR: Open Load B")); }
  }
}
