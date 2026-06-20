/*
  SilentStepStick TMC5160 Example
  Rsense: 0.075 Ohm
*/

#include <TMCStepper.h>

#define EN_PIN    7
#define DIR_PIN   8
#define STEP_PIN  9

#define CS_PIN   10
#define MOSI_PIN 11
#define MISO_PIN 12
#define SCK_PIN  13

#define R_SENSE   0.075f

TMC5160Stepper tmc = TMC5160Stepper(CS_PIN, R_SENSE);

const long stepsPerRevolution = 200 * 16; // 200 steps * 16 microsteps
const long halfRotationSteps = stepsPerRevolution * 0.49; // 0.49 rotation

long currentPosition = 0; // middle = 0

void moveTo(long targetPosition) {
  long stepsToMove = targetPosition - currentPosition;

  if (stepsToMove == 0) return;

  digitalWrite(DIR_PIN, stepsToMove > 0 ? HIGH : LOW);

  for (long i = 0; i < abs(stepsToMove); i++) {
    digitalWrite(STEP_PIN, HIGH);
    delayMicroseconds(500); // slower speed
    digitalWrite(STEP_PIN, LOW);
    delayMicroseconds(500);
  }

  currentPosition = targetPosition; // update position
}

void setup()
{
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

  Serial.begin(9600);
  while(!Serial);
  Serial.println("\nStart... Type l, m, or r to move the motor.");

  tmc.begin();
  tmc.toff(4);
  tmc.blank_time(24);
  tmc.microsteps(16);
  tmc.rms_current(400);

  digitalWrite(EN_PIN, LOW);
}

void loop()
{
  // check for errors every 1s
  static uint32_t last_time = 0;
  uint32_t ms = millis();

  if((ms-last_time) > 1000)
  {
    last_time = ms;

    if(tmc.diag0_error()){ Serial.println(F("DIAG0 error"));    }
    if(tmc.ot())         { Serial.println(F("Overtemp."));      }
    if(tmc.otpw())       { Serial.println(F("Overtemp. PW"));   }
    if(tmc.s2ga())       { Serial.println(F("Short to Gnd A")); }
    if(tmc.s2gb())       { Serial.println(F("Short to Gnd B")); }
    if(tmc.ola())        { Serial.println(F("Open Load A"));    }
    if(tmc.olb())        { Serial.println(F("Open Load B"));    }
  }

  // check for serial commands
  if (Serial.available() > 0) {
    char command = Serial.read();

    if (command == 'l') { // move left (-0.49 rotation)
      moveTo(-halfRotationSteps);
      Serial.println("Moved left 0.49 rotation.");
    } 
    else if (command == 'r') { // move right (+0.49 rotation)
      moveTo(halfRotationSteps);
      Serial.println("Moved right 0.49 rotation.");
    } 
    else if (command == 'm') { // return to middle
      moveTo(0);
      Serial.println("Returned to middle.");
    }
  }
}