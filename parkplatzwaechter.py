import cv2
from ultralytics import YOLO
import pandas as pd
import numpy as np
import time
import os
import base64
from openai import OpenAI

client = OpenAI(api_key="API-KEY")

EXCEL_DATEI = "lehrerparkplatz_kennzeichen.xlsx"
LOG_DATEI = "erkennungs_log.csv"
YOLO_MODELL = 'best.pt'

# Performance-Einstellungen für Raspberry Pi 5
FRAME_SKIP = 10  # Prüft jeden 10. Frame (spart API-Kosten & Rechenlast)
PAUSE_ZEIT = 0.1  # Pause nach jedem Frame zur CPU-Entlastung
MAX_KENNZEICHEN_LAENGE = 8  # Max. Zeichen für deutsche Kennzeichen
MIN_KENNZEICHEN_LAENGE = 3  # Min. Zeichen

# Excel-Liste mit erlaubten Kennzeichen einlesen
try:
    allowed_plates = pd.read_excel(EXCEL_DATEI)["Kennzeichen"].astype(str).str.replace(" ", "").str.replace("-",
                                                                                                        "").str.upper().tolist()
    print(f"✅ {len(allowed_plates)} Kennzeichen aus Excel geladen.")
except Exception as e:
    print(f"❌ FEHLER beim Laden der Excel-Daten: {e}")
    allowed_plates = []

# Log-Datei mit korrekten Spalten initialisieren, falls nicht vorhanden
if not os.path.exists(LOG_DATEI):
    pd.DataFrame(columns=['Zeitstempel', 'Kennzeichen', 'Status', 'Geprueft']).to_csv(LOG_DATEI, index=False)

# YOLOv8 Modell laden
model = YOLO(YOLO_MODELL)
print("✅ YOLO-Modell geladen. Nutze ChatGPT (Vision) für die Erkennung.")


# --- 2. Hauptlogik Funktionen ---

def encode_image(image_np):
    """Konvertiert den Bildausschnitt in Base64-Format für die API."""
    _, buffer = cv2.imencode('.jpg', image_np)
    return base64.b64encode(buffer).decode('utf-8')


def gpt_read_plate(plate_crop):
    """Sendet den Bildausschnitt an ChatGPT zur Texterkennung."""
    base64_image = encode_image(plate_crop)
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",  # Günstig und schnell
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text",
                         "text": "Lies nur das Kennzeichen auf diesem Bild. Gib nur den Text aus, keine Leerzeichen, keine Bindestriche."},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                    ],
                }
            ],
            max_tokens=15,
        )
        return response.choices[0].message.content.strip().upper()
    except Exception as e:
        print(f"❌ API-Fehler: {e}")
        return None


def schreibe_log(kennzeichen, status):
    """Schreibt den Vorgang in die CSV-Logdatei inkl. Prüf-Status."""
    # Definiert den 'Geprueft' Status für deine Excel-Auswertung
    geprueft_status = "Ja" if status in ["ZUGELASSEN", "NICHT ERLAUBT"] else "Nein"

    df_neu = pd.DataFrame([{
        'Zeitstempel': time.strftime("%Y-%m-%d %H:%M:%S"),
        'Kennzeichen': kennzeichen,
        'Status': status,
        'Geprueft': geprueft_status
    }])
    # Anhängen an CSV ohne Header
    df_neu.to_csv(LOG_DATEI, mode='a', header=False, index=False)


# --- 3. Haupt-Schleife (Video-Verarbeitung) ---

cap = cv2.VideoCapture(0)
# Auflösung auf Pi 5 begrenzen für bessere Performance
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("❌ Fehler beim Starten der Kamera.")
    exit()

print(f"\n▶️ Starte Video-Stream. Prüfung alle {FRAME_SKIP} Frames.")
cv2.namedWindow("Kennzeichen-Pruefung", cv2.WINDOW_NORMAL)

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    current_frame = frame.copy()
    frame_count += 1

    # --- Frame Skipping zur Entlastung ---
    if frame_count % FRAME_SKIP != 0:
        cv2.imshow("Kennzeichen-Pruefung", current_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    # --- YOLO Objekterkennung (CPU-Modus für Pi) ---
    results = model.predict(source=frame, conf=0.5, verbose=False, device='cpu')

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            plate_img = frame[y1:y2, x1:x2]

            erkanntes_kennzeichen = "N/A"
            status = "ERKENNUNG..."
            color = (0, 255, 255)  # Gelb

            if plate_img.size > 0:
                print("☁️ Sende Kennzeichen an OpenAI API...")
                # OCR via ChatGPT Vision
                erkanntes_kennzeichen = gpt_read_plate(plate_img)

                if erkanntes_kennzeichen:
                    # Längenprüfung
                    if MIN_KENNZEICHEN_LAENGE <= len(erkanntes_kennzeichen) <= MAX_KENNZEICHEN_LAENGE:
                        # Bereinigen (Sicherheitshalber)
                        gereinigtes_kz = erkanntes_kennzeichen.replace(" ", "").replace("-", "").upper()

                        # Abgleich mit Excel-Liste
                        if gereinigtes_kz in allowed_plates:
                            status = "ZUGELASSEN"
                            color = (0, 255, 0)  # Grün
                        else:
                            status = "NICHT ERLAUBT"
                            color = (0, 0, 255)  # Rot

                        schreibe_log(gereinigtes_kz, status)
                    else:
                        status = "LAENGE UNGUELTIG"
                        color = (0, 165, 255)  # Orange

            # --- Zeichnen der Ergebnisse ins Bild ---
            cv2.rectangle(current_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(current_frame, f"{erkanntes_kennzeichen}", (x1, y1 - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color,
                        2)
            cv2.putText(current_frame, f"STATUS: {status}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Bild anzeigen
    cv2.imshow("Kennzeichen-Pruefung", current_frame)
    time.sleep(PAUSE_ZEIT)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Ressourcen freigeben
cap.release()
cv2.destroyAllWindows()
print("\nProgramm erfolgreich beendet.")