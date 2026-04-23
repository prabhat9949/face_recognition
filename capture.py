import os
import cv2
from datetime import datetime

DATASET_DIR = "dataset"
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def sanitize_name(name: str) -> str:
    return "_".join(name.strip().split())


def ensure_directory(path: str):
    os.makedirs(path, exist_ok=True)


def count_existing_images(path: str) -> int:
    if not os.path.exists(path):
        return 0
    return len([f for f in os.listdir(path) if f.lower().endswith((".jpg", ".jpeg", ".png"))])


def main():
    print("=" * 55)
    print("        FACE DATASET CAPTURE SYSTEM")
    print("=" * 55)

    raw_name = input("Enter person name: ").strip()
    if not raw_name:
        print("[ERROR] Name cannot be empty.")
        return

    person_name = sanitize_name(raw_name)
    person_path = os.path.join(DATASET_DIR, person_name)
    ensure_directory(person_path)

    start_index = count_existing_images(person_path)
    detector = cv2.CascadeClassifier(CASCADE_PATH)

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("[ERROR] Could not access webcam.")
        return

    print(f"\nPerson Name   : {person_name}")
    print(f"Save Location : {person_path}")
    print(f"Existing Images: {start_index}")
    print("\nInstructions:")
    print("- Press S to save image")
    print("- Press Q to quit")
    print("- Keep face clear and inside the green box")
    print("- Try different angles and lighting for better recognition\n")

    saved_count = 0

    while True:
        ret, frame = cam.read()
        if not ret:
            print("[WARNING] Failed to read frame from camera.")
            continue

        display = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(120, 120))

        best_face = None
        if len(faces) > 0:
            best_face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = best_face
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(display, "Face Detected", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(display, "No Face Detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.putText(display, f"Person: {person_name}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display, f"Saved: {saved_count}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(display, "S = Save | Q = Quit", (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        cv2.imshow("Face Capture", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            if best_face is None:
                print("[WARNING] No clear face detected. Image not saved.")
                continue

            filename = os.path.join(person_path, f"{start_index + saved_count}.jpg")
            cv2.imwrite(filename, frame)
            saved_count += 1
            print(f"[SAVED] {filename}")

        elif key == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 55)
    print("Capture session completed")
    print(f"Person         : {person_name}")
    print(f"New Images     : {saved_count}")
    print(f"Total Images   : {start_index + saved_count}")
    print(f"Saved Folder   : {person_path}")
    print(f"Completed At   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 55)


if __name__ == "__main__":
    main()