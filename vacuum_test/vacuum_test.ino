const int VACUUM_PIN = 5;

void setup() {
  Serial.begin(115200);
  while (!Serial);

  pinMode(VACUUM_PIN, OUTPUT);
  digitalWrite(VACUUM_PIN, LOW);

  Serial.println("=== Vacuum Diagnostic ===");
  Serial.println();
  Serial.println("Commands:");
  Serial.println("  v - Vacuum ON");
  Serial.println("  x - Vacuum OFF");
  Serial.println();
  Serial.println("Ready.");
}

void loop() {
  if (Serial.available()) {
    char c = Serial.read();

    if (c == 'v') {
      digitalWrite(VACUUM_PIN, HIGH);
      Serial.println("Vacuum ON");
    } else if (c == 'x') {
      digitalWrite(VACUUM_PIN, LOW);
      Serial.println("Vacuum OFF");
    }
  }
}
