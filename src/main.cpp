#include <Arduino.h>
#include <WiFi.h>
#include "esp_camera.h"

#include "secrets.h"
#define HAS_WIFI_CONFIG 1

namespace {
constexpr uint16_t HTTP_PORT = 80;
constexpr char STREAM_BOUNDARY[] = "frame";
constexpr uint8_t TORCH_PIN = 4;
constexpr uint8_t TORCH_CHANNEL = 1;
WiFiServer server(HTTP_PORT);
uint32_t lastWiFiCheck = 0;
uint8_t consecutiveCaptureFailures = 0;

void setTorchLevel(int level) {
  level = constrain(level, 0, 100);
  ledcWrite(TORCH_CHANNEL, map(level, 0, 100, 0, 255));
}

void configureTorch() {
  ledcSetup(TORCH_CHANNEL, 5000, 8);
  ledcAttachPin(TORCH_PIN, TORCH_CHANNEL);
  setTorchLevel(0);
}

void configureCamera() {
  camera_config_t config{};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = 5;
  config.pin_d1 = 18;
  config.pin_d2 = 19;
  config.pin_d3 = 21;
  config.pin_d4 = 36;
  config.pin_d5 = 39;
  config.pin_d6 = 34;
  config.pin_d7 = 35;
  config.pin_xclk = 0;
  config.pin_pclk = 22;
  config.pin_vsync = 25;
  config.pin_href = 23;
  config.pin_sccb_sda = 26;
  config.pin_sccb_scl = 27;
  config.pin_pwdn = 32;
  config.pin_reset = -1;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_VGA;
  config.jpeg_quality = 10;
  config.fb_count = 2;
  config.grab_mode = CAMERA_GRAB_LATEST;

  if (psramFound()) {
    config.fb_location = CAMERA_FB_IN_PSRAM;
  } else {
    config.fb_count = 1;
    config.fb_location = CAMERA_FB_IN_DRAM;
  }

  const esp_err_t result = esp_camera_init(&config);
  if (result != ESP_OK) {
    Serial.printf("Camera initialization failed: 0x%08lx\n", (unsigned long)result);
    while (true) {
      delay(1000);
    }
  }

  sensor_t* sensor = esp_camera_sensor_get();
  if (sensor != nullptr) {
    Serial.printf("Camera sensor PID: 0x%04x (OV2640 expected)\n", sensor->id.PID);
  }
  Serial.printf("PSRAM: %u bytes total, %u bytes free\n",
                ESP.getPsramSize(), ESP.getFreePsram());
}

void startAccessPoint() {
  const String ssid = "ESP32-CAM-" + String((uint32_t)ESP.getEfuseMac(), HEX);
  WiFi.mode(WIFI_AP);
  WiFi.softAP(ssid.c_str(), WIFI_AP_PASSWORD);
  Serial.println("Wi-Fi mode: access point");
  Serial.printf("AP SSID: %s\n", ssid.c_str());
  Serial.printf("AP password: %s\n", WIFI_AP_PASSWORD);
  Serial.printf("Assigned IP: %s\n", WiFi.softAPIP().toString().c_str());
}

void connectWiFi() {
#if HAS_WIFI_CONFIG
  if (strlen(WIFI_SSID) > 0 && strcmp(WIFI_SSID, "your-2.4GHz-network") != 0) {
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    Serial.printf("Connecting to Wi-Fi SSID: %s\n", WIFI_SSID);
    const uint32_t deadline = millis() + 20000;
    while (WiFi.status() != WL_CONNECTED && millis() < deadline) {
      delay(250);
      Serial.print('.');
    }
    Serial.println();
    if (WiFi.status() == WL_CONNECTED) {
      Serial.println("Wi-Fi mode: station");
      Serial.printf("Assigned IP: %s\n", WiFi.localIP().toString().c_str());
      return;
    }
    Serial.println("Station connection timed out; starting access point.");
  } else {
    Serial.println("Wi-Fi credentials are still placeholders; starting access point.");
  }
#else
  Serial.println("include/config.h not found; starting access point.");
#endif
  startAccessPoint();
}

void sendIndex(WiFiClient& client) {
  client.println("HTTP/1.1 200 OK");
  client.println("Content-Type: text/html; charset=utf-8");
  client.println("Connection: close");
  client.println();
  client.println("<!doctype html><html><body><h1>ESP32-CAM</h1>");
  client.println("<img src=\"/stream\" alt=\"MJPEG stream\">");
  client.println("</body></html>");
}

void sendTorchResponse(WiFiClient& client, int level) {
  const String body = "{\"torch_level\":" + String(level) + "}\n";
  client.println("HTTP/1.1 200 OK");
  client.println("Content-Type: application/json");
  client.printf("Content-Length: %u\r\n", body.length());
  client.println("Connection: close");
  client.println();
  client.print(body);
}

void serveClient(WiFiClient& client);

void streamMjpeg(WiFiClient& client) {
  client.println("HTTP/1.1 200 OK");
  client.print("Content-Type: multipart/x-mixed-replace; boundary=");
  client.println(STREAM_BOUNDARY);
  client.println("Cache-Control: no-cache");
  client.println("Connection: close");
  client.println();

  while (client.connected()) {
    // Keep the control endpoint responsive while the long-lived MJPEG
    // connection is occupying the main HTTP server loop.
    WiFiClient controlClient = server.accept();
    if (controlClient) {
      serveClient(controlClient);
    }
    camera_fb_t* frame = esp_camera_fb_get();
    if (frame == nullptr) {
      Serial.println("Camera frame capture failed");
      ++consecutiveCaptureFailures;
      if (consecutiveCaptureFailures >= 3) {
        Serial.println("Recovering camera after repeated capture failures");
        esp_camera_deinit();
        delay(100);
        configureCamera();
        consecutiveCaptureFailures = 0;
      }
      delay(20);
      continue;
    }
    consecutiveCaptureFailures = 0;

    client.printf("--%s\r\n", STREAM_BOUNDARY);
    client.println("Content-Type: image/jpeg");
    client.printf("Content-Length: %u\r\n\r\n", frame->len);
    client.write(frame->buf, frame->len);
    client.print("\r\n");
    esp_camera_fb_return(frame);
    delay(10);
  }
}

void serveClient(WiFiClient& client) {
  client.setTimeout(250);
  const String requestLine = client.readStringUntil('\n');
  if (requestLine.length() == 0) {
    client.stop();
    return;
  }
  while (client.connected() && client.readStringUntil('\n') != "\r") {
  }

  if (requestLine.startsWith("GET /stream ")) {
    streamMjpeg(client);
  } else if (requestLine.startsWith("GET /torch?level=")) {
    const int start = strlen("GET /torch?level=");
    const int end = requestLine.indexOf(' ', start);
    const int level = requestLine.substring(start, end > start ? end : requestLine.length()).toInt();
    setTorchLevel(level);
    sendTorchResponse(client, constrain(level, 0, 100));
  } else if (requestLine.startsWith("GET / ")) {
    sendIndex(client);
  } else {
    client.println("HTTP/1.1 404 Not Found");
    client.println("Connection: close");
    client.println();
  }
  client.stop();
}
}  // namespace

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.println();
  Serial.println("ESP32-CAM MJPEG streamer starting");
  Serial.printf("Chip: %s, CPU: %u MHz, flash: %u bytes\n",
                ESP.getChipModel(), ESP.getCpuFreqMHz(), ESP.getFlashChipSize());

  configureCamera();
  configureTorch();
  connectWiFi();
  server.begin();

  const IPAddress address = WiFi.getMode() == WIFI_AP ? WiFi.softAPIP() : WiFi.localIP();
  Serial.printf("Stream URL: http://%s/stream\n", address.toString().c_str());
  Serial.printf("Web page:   http://%s/\n", address.toString().c_str());
}

void loop() {
  if (WiFi.getMode() == WIFI_STA && WiFi.status() != WL_CONNECTED &&
      millis() - lastWiFiCheck >= 5000) {
    lastWiFiCheck = millis();
    Serial.println("Wi-Fi disconnected; attempting reconnect");
    WiFi.reconnect();
  }
  WiFiClient client = server.accept();
  if (client) {
    serveClient(client);
  }
}
