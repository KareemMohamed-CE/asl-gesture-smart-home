#define LED_A 2
#define LED_B 3
#define LED_L 4
#define LED_V 5

void setup() {
  Serial.begin(9600);

  pinMode(LED_A, OUTPUT);
  pinMode(LED_B, OUTPUT);
  pinMode(LED_L, OUTPUT);
  pinMode(LED_V, OUTPUT);

  allOff();
}

void loop() {
  if (Serial.available()) {
    char gesture = Serial.read();
    allOff();

    if (gesture == 'A') digitalWrite(LED_A, HIGH);
    if (gesture == 'B') digitalWrite(LED_B, HIGH);
    if (gesture == 'L') digitalWrite(LED_L, HIGH);
    if (gesture == 'V') digitalWrite(LED_V, HIGH);
  }
}

void allOff() {
  digitalWrite(LED_A, LOW);
  digitalWrite(LED_B, LOW);
  digitalWrite(LED_L, LOW);
  digitalWrite(LED_V, LOW);
}

