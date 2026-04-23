import os
import cv2
import pickle
import numpy as np
from datetime import datetime

try:
    import face_recognition
except Exception as e:
    raise SystemExit("face_recognition library is required. Install it before running this script.") from e

ENCODINGS_FILE = "encodings.pkl"
TOLERANCE = 0.45
SCALE = 0.25
MODEL = "hog"
AUTO_RELOAD_SECONDS = 3


def load_encodings():
    if not os.path.exists(ENCODINGS_FILE):
        return {"encodings": [], "names": []}, None
    with open(ENCODINGS_FILE, "rb") as f:
        data = pickle.load(f)
    modified = os.path.getmtime(ENCODINGS_FILE)
    return data, modified


def overlay_info(frame, total_known, tolerance):
    cv2.putText(frame, f"Known Faces: {total_known}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Tolerance: {tolerance:.2f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(frame, "Q = Quit | R = Reload encodings | +/- = Tolerance", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)


def main():
    data, last_model_time = load_encodings()
    if len(data["encodings"]) == 0:
        print("[WARNING] No encodings found in encodings.pkl")
        print("Train the model first or add faces and regenerate encodings.")

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("[ERROR] Could not access webcam.")
        return

    print("=" * 60)
    print("          LIVE FACE RECOGNITION SYSTEM")
    print("=" * 60)
    print("Controls:")
    print("- Q : Quit")
    print("- R : Reload encodings file manually")
    print("- + : Increase tolerance")
    print("- - : Decrease tolerance")
    print("The script also auto-reloads encodings when encodings.pkl changes.")
    print("So if you add a new face and retrain, this script can recognize it without restart.\n")

    tolerance = TOLERANCE
    process_frame = True
    boxes = []
    names = []
    face_distances_text = []
    last_reload_check = datetime.now().timestamp()

    while True:
        ret, frame = cam.read()
        if not ret:
            print("[WARNING] Failed to read frame.")
            continue

        now_ts = datetime.now().timestamp()
        if now_ts - last_reload_check >= AUTO_RELOAD_SECONDS:
            last_reload_check = now_ts
            if os.path.exists(ENCODINGS_FILE):
                current_mtime = os.path.getmtime(ENCODINGS_FILE)
                if last_model_time is None or current_mtime != last_model_time:
                    data, last_model_time = load_encodings()
                    print(f"[INFO] Encodings reloaded automatically. Known samples: {len(data['encodings'])}")

        small = cv2.resize(frame, (0, 0), fx=SCALE, fy=SCALE)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        if process_frame:
            boxes = face_recognition.face_locations(rgb, model=MODEL)
            encodings = face_recognition.face_encodings(rgb, boxes)
            names = []
            face_distances_text = []

            for encoding in encodings:
                if len(data["encodings"]) == 0:
                    names.append("No Data")
                    face_distances_text.append("N/A")
                    continue

                distances = face_recognition.face_distance(data["encodings"], encoding)
                if len(distances) == 0:
                    names.append("Unknown")
                    face_distances_text.append("N/A")
                    continue

                best = int(np.argmin(distances))
                best_distance = float(distances[best])
                face_distances_text.append(f"{best_distance:.2f}")

                if best_distance < tolerance:
                    names.append(data["names"][best])
                else:
                    names.append("Unknown")

        process_frame = not process_frame

        for (top, right, bottom, left), name, dist_text in zip(boxes, names, face_distances_text):
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            known = name not in ["Unknown", "No Data"]
            color = (0, 255, 0) if known else (0, 0, 255)

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 45), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, f"D:{dist_text}", (left + 6, bottom - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

        overlay_info(frame, len(data["encodings"]), tolerance)
        cv2.imshow("Fast Face Recognition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            data, last_model_time = load_encodings()
            print(f"[INFO] Encodings reloaded manually. Known samples: {len(data['encodings'])}")
        elif key in (ord('+'), ord('=')):
            tolerance = min(0.70, tolerance + 0.01)
            print(f"[INFO] Tolerance increased to {tolerance:.2f}")
        elif key in (ord('-'), ord('_')):
            tolerance = max(0.30, tolerance - 0.01)
            print(f"[INFO] Tolerance decreased to {tolerance:.2f}")

    cam.release()
    cv2.destroyAllWindows()
    print("\nRecognition session ended.")


if __name__ == "__main__":
    main()
