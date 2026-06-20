#include <Servo.h>

Servo bltouch;
const int servoPin = 4;   // Orange wire (control)
const int probePin = 3;   // White wire (signal)

bool lastPressed = false;

void setup() {
  Serial.begin(115200);
  while (!Serial);

  bltouch.attach(servoPin);
  pinMode(probePin, INPUT_PULLUP);

  Serial.println("=== BLTouch Diagnostic ===");
  Serial.println();
  Serial.println("Commands:");
  Serial.println("  d - Deploy probe (extend pin)");
  Serial.println("  u - Retract probe (pull pin up)");
  Serial.println("  r - Reset (retract then deploy)");
  Serial.println("  p - Read probe pin state");
  Serial.println();

  // Start with deploy
  Serial.println("Deploying probe...");
  bltouch.write(10);
  delay(500);
  Serial.println("Probe deployed. Touch the pin to test trigger detection.");
  Serial.println("Trigger events will print automatically.");
  Serial.println();
}

void loop() {
  // Check serial commands
  if (Serial.available()) {
    char c = Serial.read();

    if (c == 'd') {
      bltouch.write(10);
      Serial.println("DEPLOYED (servo=10)");
    } else if (c == 'u') {
      bltouch.write(90);
      Serial.println("RETRACTED (servo=90)");
    } else if (c == 'r') {
      Serial.println("RESETTING...");
      bltouch.write(90);
      delay(120);
      bltouch.write(10);
      Serial.println("RESET complete (deployed)");
    } else if (c == 'p') {
      int val = digitalRead(probePin);
      Serial.print("Probe pin (D3) = ");
      Serial.print(val);
      Serial.println(val == HIGH ? " (TRIGGERED)" : " (not triggered)");
    }
  }

  // Auto-detect trigger
  bool pressed = (digitalRead(probePin) == HIGH);

  if (pressed && !lastPressed) {
    Serial.println(">>> TRIGGER DETECTED! <<<");
    // Reset probe after trigger
    bltouch.write(90);
    delay(120);
    bltouch.write(10);
    Serial.println("Probe reset and redeployed.");
  }

  lastPressed = pressed;
}
