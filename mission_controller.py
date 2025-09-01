import os, csv, time, random
from datetime import datetime
import cv2
from ultralytics import YOLO
import folium

# ---------- Voice (optional) ----------
try:
    import pyttsx3
    VOICE_ENABLED = True
    tts = pyttsx3.init()
except Exception:
    VOICE_ENABLED = False
    tts = None

# ---------- Twilio SMS Setup ----------
TWILIO_ENABLED = True
try:
    from twilio.rest import Client
    
    # Replace these with your actual Twilio credentials
    ACCOUNT_SID = "AC2190a0e21a964a6b5aaf9c2eb8be8e35"   # <- your Account SID
    AUTH_TOKEN  = "59f1652120d82cbcd7707c8dc1d45871"   # <- your Auth Token
    
    # Twilio phone number you purchased (must support SMS)
    TWILIO_NUMBER = "+17752582947"
    
    # Destination number (must be verified in Twilio if you are on Trial)
    DEST_NUMBER   = "+918946067733"
    
    twilio_client = Client(ACCOUNT_SID, AUTH_TOKEN)
except Exception as e:
    print("⚠️ Twilio setup failed:", e)
    TWILIO_ENABLED = False
    twilio_client = None

# ---------- Files & paths ----------
CSV_FILE = "victims_log.csv"
MAP_FILE = "rescue_map.html"
MODEL_WEIGHTS = "yolov8n.pt"

# ---------- Base location ----------
BASE_LAT, BASE_LON = 11.7447, 79.7680   # Cuddalore approx

# ---------- Environments ----------
ENVIRONMENTS = {
    "flood": {"temp_ok": (35.5, 38.0), "pulse_ok": (60, 100), "notes": "Use inflatable raft..."},
    "snow": {"temp_ok": (35.0, 37.8), "pulse_ok": (55, 100), "notes": "Thermal blanket..."},
    "tsunami": {"temp_ok": (35.5, 38.2), "pulse_ok": (60, 105), "notes": "Fast current..."},
    "land": {"temp_ok": (36.0, 38.0), "pulse_ok": (60, 100), "notes": "First-aid kit..."}
}

# ---------- Helpers ----------
def speak(text: str):
    if VOICE_ENABLED and tts:
        try:
            tts.say(text)
            tts.runAndWait()
        except Exception:
            pass

def send_sms(text: str):
    """Send SMS using Twilio"""
    if not TWILIO_ENABLED or not twilio_client:
        print("📴 SMS disabled or Twilio not configured.")
        return "disabled"
    try:
        resp = twilio_client.messages.create(
            body=text,
            from_=TWILIO_NUMBER,
            to=DEST_NUMBER
        )
        print(f"📩 SMS sent! SID: {resp.sid}, Status: {resp.status}")
        return resp.status
    except Exception as e:
        print("❌ SMS error:", e)
        return "error"

# ---------- CSV Header ----------
def ensure_csv_header():
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["timestamp","env","lat","lon","pulse","temp","status","action","note"])

# ---------- Status Classification ----------
def classify_status(env_key, pulse, temp):
    pmin, pmax = ENVIRONMENTS[env_key]["pulse_ok"]
    tmin, tmax = ENVIRONMENTS[env_key]["temp_ok"]
    if (pulse < pmin-5) or (pulse > pmax+5) or (temp < tmin-0.5) or (temp > tmax+0.5):
        return "Critical"
    if (pulse < pmin) or (pulse > pmax) or (temp < tmin) or (temp > tmax):
        return "Observe"
    return "Stable"

# ---------- Action Decisions ----------
def decide_action(env_key, status):
    if status == "Critical":
        return "Deploy Oxygen + Raft" if env_key in ("flood","tsunami") else "Provide First Aid + Oxygen"
    elif status == "Observe":
        return "Monitor vitals, prepare for evacuation"
    else:
        return "Mark safe & guide"

# ---------- Environment Picker ----------
def pick_environment():
    print("\nChoose environment:")
    for i, k in enumerate(ENVIRONMENTS.keys(), 1):
        print(f"  {i}. {k}")
    choice = input("Enter 1-4 (default flood): ").strip()
    return {"1":"flood","2":"snow","3":"tsunami","4":"land"}.get(choice, "flood")

# ======================== MAIN ========================
def main():
    env_key = pick_environment()
    print(f"\n🚁 Starting mission in environment: {env_key.upper()} (press 'q' to quit)\n")
    speak(f"Starting mission in {env_key}")
    ensure_csv_header()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam.")
        return
    model = YOLO(MODEL_WEIGHTS)

    last_sms_time = 0
    SMS_COOLDOWN = 25.0  # seconds between SMS
    sms_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model(frame, verbose=False)
        annotated = results[0].plot()

        # Person detection
        boxes = results[0].boxes
        if boxes is not None and boxes.cls is not None:
            for i, cls_id in enumerate(boxes.cls.int().tolist()):
                if cls_id == 0:  # 'person'
                    pulse = random.randint(55, 105)
                    temp = round(random.uniform(35.0, 38.5), 1)
                    status = classify_status(env_key, pulse, temp)
                    action = decide_action(env_key, status)

                    # Send SMS if Critical
                    if status == "Critical":
                        now = time.time()
                        if now - last_sms_time > SMS_COOLDOWN:
                            msg = (f"🚨 Victim CRITICAL | ENV: {env_key}\n"
                                   f"Pulse: {pulse} bpm | Temp: {temp} °C\n"
                                   f"Action: {action}")
                            send_sms(msg)
                            sms_count += 1
                            last_sms_time = now

        cv2.imshow("Drone Mission", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    speak("Mission ended. Logs saved.")
    print("✅ Mission complete.")

if __name__ == "__main__":
    main()
