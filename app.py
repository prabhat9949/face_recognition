import os
import re
import io
import av
import cv2
import time
import pickle
import shutil
import threading
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from datetime import datetime, timedelta
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode, RTCConfiguration

try:
    import face_recognition
except Exception:
    face_recognition = None

st.set_page_config(page_title="Smart AI Attendance", page_icon="🎯", layout="wide")

DATASET_DIR = "dataset"
MODELS_DIR = "models"
ATTENDANCE_DIR = "attendance"
BEST_CAPTURE_DIR = os.path.join(ATTENDANCE_DIR, "best_captures")
MODEL_PATH = os.path.join(MODELS_DIR, "encodings.pkl")
RTC_CONFIG = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)
os.makedirs(BEST_CAPTURE_DIR, exist_ok=True)


# ----------------- UI -----------------
def inject_styles():
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(99,102,241,0.18), transparent 28%),
                radial-gradient(circle at top right, rgba(34,197,94,0.12), transparent 25%),
                linear-gradient(135deg,#08111f,#0f172a,#111827);
            color: white;
        }
        .block-container {max-width: 1450px; padding-top: 1.2rem; padding-bottom: 2rem;}
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(10,15,26,0.98), rgba(17,24,39,0.98));
            border-right: 1px solid rgba(255,255,255,0.08);
        }
        .hero {
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 24px;
            padding: 1.4rem 1.5rem;
            background: linear-gradient(135deg, rgba(99,102,241,0.18), rgba(56,189,248,0.10));
            box-shadow: 0 20px 40px rgba(0,0,0,0.22);
            margin-bottom: 1rem;
        }
        .hero h1 {margin:0; color:white; font-size:2.15rem; font-weight:800; letter-spacing:-.02em;}
        .hero p {margin:.5rem 0 0 0; color:#d8e3ff; max-width:940px;}
        .card {
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.09);
            border-radius: 20px;
            padding: 1rem 1.1rem;
            box-shadow: 0 10px 24px rgba(0,0,0,0.12);
            backdrop-filter: blur(12px);
        }
        .metric-title {font-size:.9rem; color:#9fb0d0; margin-bottom:.35rem;}
        .metric-value {font-size:1.9rem; color:white; font-weight:800;}
        .footer-note {margin-top:1rem; text-align:center; color:#8ca0c5; font-size:.9rem;}
        .info-chip, .warn-chip, .success-chip {
            display:inline-block; padding:.45rem .75rem; border-radius:999px; font-weight:600; margin-bottom:.5rem;
        }
        .info-chip {background: rgba(99,102,241,0.14); border:1px solid rgba(99,102,241,0.24); color:#c7d2fe;}
        .warn-chip {background: rgba(245,158,11,0.14); border:1px solid rgba(245,158,11,0.24); color:#fde68a;}
        .success-chip {background: rgba(34,197,94,0.14); border:1px solid rgba(34,197,94,0.24); color:#bbf7d0;}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ----------------- HELPERS -----------------
def ensure_face_lib():
    if face_recognition is None:
        st.error("`face_recognition` is not installed. Please install it first.")
        st.stop()


def sanitize_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip())


def folder_name(name: str) -> str:
    return "_".join(sanitize_name(name).split())


def person_path(name: str) -> str:
    return os.path.join(DATASET_DIR, folder_name(name))


def is_image_file(filename: str) -> bool:
    return filename.lower().endswith((".jpg", ".jpeg", ".png"))


def get_today_file() -> str:
    return os.path.join(ATTENDANCE_DIR, f"attendance_{datetime.now().strftime('%Y-%m-%d')}.xlsx")


def registered_people_count() -> int:
    return len([d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))])


def total_dataset_images() -> int:
    count = 0
    for d in os.listdir(DATASET_DIR):
        full = os.path.join(DATASET_DIR, d)
        if os.path.isdir(full):
            count += len([f for f in os.listdir(full) if is_image_file(f)])
    return count


def count_images_for_person(name: str) -> int:
    path = person_path(name)
    if not os.path.isdir(path):
        return 0
    return len([f for f in os.listdir(path) if is_image_file(f)])


def save_camera_registration_image(name: str, image_bytes: bytes):
    path = person_path(name)
    os.makedirs(path, exist_ok=True)
    existing = len([f for f in os.listdir(path) if is_image_file(f)])
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    rgb = np.array(img)
    boxes = face_recognition.face_locations(rgb, model="hog") if face_recognition else []
    if len(boxes) == 0:
        return None, "No face detected. Please keep face clear and centered."
    if len(boxes) > 1:
        return None, "Multiple faces detected. Please keep only one face in frame."
    out_path = os.path.join(path, f"{existing}.jpg")
    cv2.imwrite(out_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return out_path, None


def save_uploaded_registration_images(name: str, uploaded_files):
    path = person_path(name)
    os.makedirs(path, exist_ok=True)
    existing = len([f for f in os.listdir(path) if is_image_file(f)])
    saved = 0
    skipped = 0
    for i, file in enumerate(uploaded_files, start=existing):
        image = Image.open(file).convert("RGB")
        rgb = np.array(image)
        boxes = face_recognition.face_locations(rgb, model="hog")
        if len(boxes) != 1:
            skipped += 1
            continue
        out = os.path.join(path, f"{i}.jpg")
        cv2.imwrite(out, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        saved += 1
    return saved, skipped


def smart_train(progress_bar=None, status_box=None):
    encodings = []
    names = []
    skipped = []
    people = [p for p in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, p))]

    total_images = 0
    for person in people:
        pdir = os.path.join(DATASET_DIR, person)
        total_images += len([f for f in os.listdir(pdir) if is_image_file(f)])

    processed = 0
    for person in people:
        pdir = os.path.join(DATASET_DIR, person)
        for img_name in os.listdir(pdir):
            if not is_image_file(img_name):
                continue
            img_path = os.path.join(pdir, img_name)
            processed += 1
            try:
                if status_box is not None:
                    status_box.info(f"Training model... Processing {processed}/{max(total_images,1)} image(s)")
                if progress_bar is not None:
                    progress_bar.progress(min(processed / max(total_images, 1), 1.0))

                image = face_recognition.load_image_file(img_path)
                boxes = face_recognition.face_locations(image, model="hog")
                enc = face_recognition.face_encodings(image, boxes)
                if len(enc) == 1:
                    encodings.append(enc[0])
                    names.append(person)
                else:
                    skipped.append(img_path)
            except Exception:
                skipped.append(img_path)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"encodings": encodings, "names": names}, f)

    if progress_bar is not None:
        progress_bar.progress(1.0)
    if status_box is not None:
        status_box.success("Model trained successfully. You can now use the Take Attendance system.")

    return {
        "people": len(set(names)),
        "images_used": len(encodings),
        "images_seen": total_images,
        "skipped": skipped,
    }


def load_model():
    if not os.path.exists(MODEL_PATH):
        return {"encodings": [], "names": []}
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def read_attendance_df():
    file = get_today_file()
    if os.path.exists(file):
        return pd.read_excel(file)
    return pd.DataFrame(columns=["Name", "Date", "Time", "Status"])


def write_attendance_df(df: pd.DataFrame):
    file = get_today_file()
    df.to_excel(file, index=False)
    return file


def save_best_capture(name: str, rgb_image: np.ndarray):
    ts = datetime.now().strftime("%H%M%S")
    path = os.path.join(BEST_CAPTURE_DIR, f"{name}_{datetime.now().strftime('%Y-%m-%d')}_{ts}.jpg")
    cv2.imwrite(path, cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
    return path


def mark_attendance_one_hour_gap(name: str, best_rgb=None):
    file = get_today_file()
    now = datetime.now()
    now_date = now.strftime("%Y-%m-%d")
    now_time = now.strftime("%H:%M:%S")

    if os.path.exists(file):
        df = pd.read_excel(file)
    else:
        df = pd.DataFrame(columns=["Name", "Date", "Time", "Status"])

    same_person_today = df[(df["Name"] == name) & (df["Date"] == now_date)] if not df.empty else pd.DataFrame()
    if not same_person_today.empty:
        last_row = same_person_today.iloc[-1]
        last_dt = datetime.strptime(f"{last_row['Date']} {last_row['Time']}", "%Y-%m-%d %H:%M:%S")
        if now - last_dt < timedelta(hours=1):
            return False, file, None, "Present"

    new_row = {"Name": name, "Date": now_date, "Time": now_time, "Status": "Present"}
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_excel(file, index=False)

    capture_path = None
    if best_rgb is not None and best_rgb.size > 0:
        capture_path = save_best_capture(name, best_rgb)
    return True, file, capture_path, "Marked"


def delete_attendance_for(name: str, date_str: str | None = None):
    df = read_attendance_df()
    if df.empty:
        return False, df
    if date_str is None:
        date_str = datetime.now().strftime("%Y-%m-%d")
    before = len(df)
    df = df[~((df["Name"] == name) & (df["Date"] == date_str))]
    after = len(df)
    changed = before != after
    if changed:
        write_attendance_df(df)
    return changed, df


# ----------------- LIVE VIDEO PROCESSOR -----------------
class LiveFaceProcessor(VideoProcessorBase):
    def __init__(self):
        self.model_data = load_model()
        self.last_reload = time.time()
        self.tolerance = 0.45

    def _enlarge_box(self, top, right, bottom, left, img_w, img_h, factor=1.35):
        h = bottom - top
        w = right - left
        cx = left + w / 2
        cy = top + h / 2
        new_h = h * factor
        new_w = w * factor
        new_left = int(max(0, cx - new_w / 2))
        new_right = int(min(img_w, cx + new_w / 2))
        new_top = int(max(0, cy - new_h / 2))
        new_bottom = int(min(img_h, cy + new_h / 2))
        return new_top, new_right, new_bottom, new_left

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        if time.time() - self.last_reload > 3:
            self.model_data = load_model()
            self.last_reload = time.time()

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h_img, w_img = rgb.shape[:2]

        if len(self.model_data.get("encodings", [])) == 0:
            cv2.putText(img, "No trained model found. Register and train first.", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        small = cv2.resize(rgb, (0, 0), fx=0.5, fy=0.5)
        boxes = face_recognition.face_locations(small, model="hog")
        encodings = face_recognition.face_encodings(small, boxes)

        for encoding, (top, right, bottom, left) in zip(encodings, boxes):
            top, right, bottom, left = top * 2, right * 2, bottom * 2, left * 2
            top, right, bottom, left = self._enlarge_box(top, right, bottom, left, w_img, h_img)

            label = "Unknown Person"
            status = "Register First"
            color = (0, 0, 255)

            distances = face_recognition.face_distance(self.model_data["encodings"], encoding)
            if len(distances) > 0:
                best = int(np.argmin(distances))
                best_dist = float(distances[best])
                if best_dist < self.tolerance:
                    label = self.model_data["names"][best]
                    color = (0, 255, 255)
                    status = "Recognized"

                    face_crop = rgb[max(0, top):bottom, max(0, left):right].copy() if bottom > top and right > left else None
                    added, _, _, final_status = mark_attendance_one_hour_gap(label, face_crop)
                    if final_status == "Present":
                        color = (0, 255, 0)
                        status = "Present"
                    elif added:
                        color = (0, 255, 0)
                        status = "Marked"

            cv2.rectangle(img, (left, top), (right, bottom), color, 2)
            cv2.rectangle(img, (left, max(0, bottom - 60)), (right, bottom), color, cv2.FILLED)
            cv2.putText(img, label[:24], (left + 6, bottom - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
            cv2.putText(img, status[:20], (left + 6, bottom - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 2)

        cv2.putText(img, "Green = Present | Yellow = Recognized | Red = Unknown", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        return av.VideoFrame.from_ndarray(img, format="bgr24")


# ----------------- APP -----------------
ensure_face_lib()
inject_styles()

st.markdown(
    """
    <div class="hero">
        <h1>🎯 Smart AI Attendance</h1>
        <p>Fully live in-browser face recognition with colored status boxes, automatic attendance updates, one-hour gap control, and continuous name display directly on the webcam feed.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Navigation")
    menu = st.radio("Go to", ["Dashboard", "Register", "Live Attendance", "Records", "Manage Dataset", "Delete Attendance", "Guide"])
    st.markdown("---")
    st.success(f"Users: {registered_people_count()}")
    st.info(f"Dataset Images: {total_dataset_images()}")
    st.warning(f"Model: {'Ready' if os.path.exists(MODEL_PATH) else 'Not Trained'}")

if menu == "Dashboard":
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"<div class='card'><div class='metric-title'>Registered Users</div><div class='metric-value'>{registered_people_count()}</div></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='card'><div class='metric-title'>Dataset Images</div><div class='metric-value'>{total_dataset_images()}</div></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='card'><div class='metric-title'>Model Status</div><div class='metric-value'>{'Ready' if os.path.exists(MODEL_PATH) else 'Pending'}</div></div>", unsafe_allow_html=True)

    st.markdown("### Today’s Attendance")
    df = read_attendance_df()
    if df.empty:
        st.info("No attendance marked today.")
    else:
        st.dataframe(df, use_container_width=True)

elif menu == "Register":
    st.markdown("### Register Person")
    st.caption("When you click Save Image, the currently shown camera image is captured and saved directly. No separate save flow is needed.")

    name = st.text_input("Full Name")
    method = st.radio("Registration Method", ["Use Camera", "Upload Photos"], horizontal=True)

    if sanitize_name(name):
        saved_count = count_images_for_person(name)
        st.markdown(f"<span class='info-chip'>Saved images for {folder_name(name)}: {saved_count}</span>", unsafe_allow_html=True)
        if saved_count < 5:
            st.markdown("<span class='warn-chip'>Recommended: take at least 5 images for better accuracy.</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span class='success-chip'>Good dataset size. You can train now.</span>", unsafe_allow_html=True)

    if method == "Use Camera":
        camera_file = st.camera_input("Camera Preview")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Save Image", type="primary"):
                if not sanitize_name(name):
                    st.warning("Please enter full name first.")
                elif camera_file is None:
                    st.warning("Please open the camera and keep face ready, then click Save Image.")
                else:
                    path, error = save_camera_registration_image(name, camera_file.getvalue())
                    if error:
                        st.error(error)
                    else:
                        st.success(f"Image captured and saved successfully. Total images now: {count_images_for_person(name)}")
        with col2:
            if st.button("Train Model"):
                if registered_people_count() == 0 or total_dataset_images() == 0:
                    st.warning("No face images found. Please register images first.")
                else:
                    status_box = st.empty()
                    progress_bar = st.progress(0)
                    status_box.info("Training model... Please wait.")
                    result = smart_train(progress_bar=progress_bar, status_box=status_box)
                    st.success(f"Training completed. People: {result['people']} | Images used: {result['images_used']}")
                    if result['skipped']:
                        st.warning(f"Skipped {len(result['skipped'])} image(s) without exactly one clear face.")
                    st.info("Model is trained successfully. Now you can use the Take Attendance system.")

    else:
        uploads = st.file_uploader("Upload multiple face images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Save Uploaded Images", type="primary"):
                if not sanitize_name(name):
                    st.warning("Please enter full name first.")
                elif not uploads:
                    st.warning("Please upload images first.")
                else:
                    saved, skipped = save_uploaded_registration_images(name, uploads)
                    st.success(f"Saved {saved} image(s). Total now: {count_images_for_person(name)}")
                    if skipped:
                        st.warning(f"Skipped {skipped} image(s) due to no face or multiple faces.")
        with col2:
            if st.button("Train Model", key="train_upload"):
                if registered_people_count() == 0 or total_dataset_images() == 0:
                    st.warning("No face images found. Please register images first.")
                else:
                    status_box = st.empty()
                    progress_bar = st.progress(0)
                    status_box.info("Training model... Please wait.")
                    result = smart_train(progress_bar=progress_bar, status_box=status_box)
                    st.success(f"Training completed. People: {result['people']} | Images used: {result['images_used']}")
                    if result['skipped']:
                        st.warning(f"Skipped {len(result['skipped'])} image(s) without exactly one clear face.")
                    st.info("Model is trained successfully. Now you can use the Take Attendance system.")

elif menu == "Live Attendance":
    st.markdown("### Live Attendance")
    st.caption("As soon as the live camera starts, faces are recognized automatically. Green means present, yellow means recognized, and red means unknown person.")
    st.markdown("<span class='info-chip'>Attendance is marked only once per one-hour gap for the same person.</span>", unsafe_allow_html=True)
    st.markdown("<span class='success-chip'>Live camera starts directly inside the website. No capture button needed.</span>", unsafe_allow_html=True)

    webrtc_streamer(
        key="live-attendance",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIG,
        media_stream_constraints={"video": True, "audio": False},
        video_processor_factory=LiveFaceProcessor,
        async_processing=True,
    )

    st.markdown("### Live Attendance Sheet")
    live_df = read_attendance_df()
    if live_df.empty:
        st.info("No attendance marked yet today.")
    else:
        st.dataframe(live_df, use_container_width=True)

elif menu == "Records":
    st.markdown("### Attendance Records")
    files = sorted([f for f in os.listdir(ATTENDANCE_DIR) if f.endswith('.xlsx')], reverse=True)
    if not files:
        st.info("No attendance files found yet.")
    else:
        selected = st.selectbox("Select file", files)
        path = os.path.join(ATTENDANCE_DIR, selected)
        df = pd.read_excel(path)
        st.dataframe(df, use_container_width=True)
        with open(path, 'rb') as f:
            st.download_button("Download Record", data=f.read(), file_name=selected, mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

elif menu == "Manage Dataset":
    st.markdown("### Manage Dataset")
    people = sorted([d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))])
    if not people:
        st.info("No registered users yet.")
    else:
        rows = [{"Name": p, "Images": count_images_for_person(p)} for p in people]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Retrain Full Model", type="primary"):
            if registered_people_count() == 0 or total_dataset_images() == 0:
                st.warning("No face images found. Please register images first.")
            else:
                status_box = st.empty()
                progress_bar = st.progress(0)
                status_box.info("Training model... Please wait.")
                result = smart_train(progress_bar=progress_bar, status_box=status_box)
                st.success(f"Retraining completed. People: {result['people']} | Images used: {result['images_used']}")
    with c2:
        delete_name = st.text_input("Delete user by folder name")
        if st.button("Delete User Dataset"):
            target = os.path.join(DATASET_DIR, delete_name.strip())
            if delete_name.strip() and os.path.isdir(target):
                shutil.rmtree(target)
                st.success(f"Deleted dataset: {delete_name.strip()}")
            else:
                st.warning("User folder not found.")

elif menu == "Delete Attendance":
    st.markdown("### Delete Attendance Entry")
    st.caption("If attendance was taken wrong, delete that row so the person can be marked again live.")

    df = read_attendance_df()
    if df.empty:
        st.info("No attendance for today yet.")
    else:
        st.dataframe(df, use_container_width=True)
        name_to_delete = st.text_input("Person name to delete from today’s attendance")
        date_str = st.text_input("Date (YYYY-MM-DD)", value=datetime.now().strftime("%Y-%m-%d"))
        if st.button("Delete Attendance Row", type="primary"):
            if not name_to_delete.strip():
                st.warning("Enter a name.")
            else:
                changed, new_df = delete_attendance_for(name_to_delete.strip(), date_str or None)
                if changed:
                    st.success("Attendance deleted. Person can now be marked again.")
                    st.dataframe(new_df, use_container_width=True)
                else:
                    st.warning("No matching attendance row found for that name and date.")

elif menu == "Guide":
    st.markdown("### Guide")
    st.markdown(
        """
        - In camera registration, click **Save Image** and the current camera image is saved directly.
        - After clicking **Train Model**, a live training status and progress bar are shown.
        - When training finishes, the app confirms that the model is ready and attendance can now be taken.
        - Live attendance works inside the website using WebRTC.
        - Green box means present, yellow means recognized, red means unknown.
        - Attendance is marked only once in one hour gap for the same person.
        - Wrong attendance can be deleted from the Delete Attendance page.

        Install for live mode:
        `pip install streamlit-webrtc av`
        """
    )

st.markdown("<div class='footer-note'>Professional live in-browser face attendance system with direct save registration and training progress status.</div>", unsafe_allow_html=True)