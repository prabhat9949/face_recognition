import os
import pickle
from datetime import datetime

import face_recognition

DATASET_DIR = "dataset"
ENCODINGS_FILE = "encodings.pkl"


def is_image_file(filename: str) -> bool:
    return filename.lower().endswith((".jpg", ".jpeg", ".png"))


def main():
    print("=" * 60)
    print("              FACE ENCODINGS TRAINING")
    print("=" * 60)

    if not os.path.exists(DATASET_DIR):
        print(f"[ERROR] Dataset folder '{DATASET_DIR}' not found.")
        return

    encodings = []
    names = []
    total_images = 0
    used_images = 0
    skipped_images = 0

    people = [
        p
        for p in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, p)) and not p.startswith("_")
    ]

    if not people:
        print(f"[WARNING] No person folders found in '{DATASET_DIR}'.")
        return

    print(f"Found {len(people)} person(s) in dataset.\n")

    for person in people:
        person_path = os.path.join(DATASET_DIR, person)
        image_files = [f for f in os.listdir(person_path) if is_image_file(f)]

        if not image_files:
            print(f"[INFO] No images for '{person}', skipping.")
            continue

        print(f"Processing '{person}' ({len(image_files)} image(s))...")
        for img_name in image_files:
            img_path = os.path.join(person_path, img_name)
            total_images += 1

            try:
                image = face_recognition.load_image_file(img_path)
                boxes = face_recognition.face_locations(image, model="hog")
                enc = face_recognition.face_encodings(image, boxes)
            except Exception as e:
                print(f"  [SKIP] {img_name} — error: {e}")
                skipped_images += 1
                continue

            if len(enc) == 1:
                encodings.append(enc[0])
                names.append(person)
                used_images += 1
            else:
                print(
                    f"  [SKIP] {img_name} — expected 1 face, found {len(enc)}"
                )
                skipped_images += 1

    if not encodings:
        print("\n[ERROR] No valid face encodings were generated. Check your dataset.")
        return

    data = {"encodings": encodings, "names": names}

    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(data, f)

    print("\n" + "=" * 60)
    print("Training Completed ✅")
    print(f"People encoded     : {len(set(names))}")
    print(f"Total images seen  : {total_images}")
    print(f"Images used        : {used_images}")
    print(f"Images skipped     : {skipped_images}")
    print(f"Encodings file     : {ENCODINGS_FILE}")
    print(f"Completed at       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)


if __name__ == "__main__":
    main()