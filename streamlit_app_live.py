import streamlit as st
import streamlit.components.v1 as components
import face_recognition
import numpy as np
import os
import csv
from datetime import datetime
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_FILE = "attendance.csv"
MATCH_TOLERANCE = 0.5
FRAME_RESIZE_SCALE = 0.5

st.set_page_config(page_title="Face Recognition Attendance", page_icon="🧑‍💻", layout="wide")

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stApp {
        background: linear-gradient(180deg, #0e1117 0%, #161b22 100%);
    }
    h1 {
        font-size: 2.2rem !important;
        font-weight: 700 !important;
        color: #f0f6fc !important;
        padding-bottom: 0.2rem;
    }
    .subtitle {
        color: #8b949e;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    .status-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
    }
    .status-card h3 {
        color: #58a6ff;
        font-size: 1rem;
        margin-bottom: 12px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .person-chip {
        display: inline-block;
        background-color: #21262d;
        border: 1px solid #30363d;
        border-radius: 20px;
        padding: 6px 14px;
        margin: 4px 4px 4px 0;
        color: #c9d1d9;
        font-size: 0.9rem;
    }
    .attendance-row {
        display: flex;
        justify-content: space-between;
        padding: 8px 0;
        border-bottom: 1px solid #21262d;
        color: #c9d1d9;
        font-size: 0.9rem;
    }
    .attendance-row:last-child {
        border-bottom: none;
    }
    .empty-state {
        color: #6e7681;
        font-size: 0.9rem;
        font-style: italic;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_known_faces(known_faces_dir):
    known_encodings = []
    known_names = []

    if not os.path.exists(known_faces_dir):
        os.makedirs(known_faces_dir)
        return known_encodings, known_names

    for filename in os.listdir(known_faces_dir):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        filepath = os.path.join(known_faces_dir, filename)
        image = face_recognition.load_image_file(filepath)
        encodings = face_recognition.face_encodings(image)

        if len(encodings) == 0:
            continue

        known_encodings.append(encodings[0])
        name = os.path.splitext(filename)[0].replace("_", " ")
        known_names.append(name)

    return known_encodings, known_names


def mark_attendance(name):
    today = datetime.now().strftime("%Y-%m-%d")
    now_time = datetime.now().strftime("%H:%M:%S")

    already_marked = False
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 3 and row[0] == name and row[2] == today:
                    already_marked = True
                    break

    if not already_marked:
        file_exists = os.path.exists(ATTENDANCE_FILE)
        with open(ATTENDANCE_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Name", "Time", "Date"])
            writer.writerow([name, now_time, today])


known_encodings, known_names = load_known_faces(KNOWN_FACES_DIR)


import cv2


class FaceRecognitionProcessor(VideoProcessorBase):
    def __init__(self):
        self.known_encodings = known_encodings
        self.known_names = known_names
        self.frame_count = 0
        self.last_boxes = []

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        self.frame_count += 1

        try:
            if self.frame_count % 5 == 0:
                small = img[::4, ::4]
                rgb_small = np.ascontiguousarray(small[:, :, ::-1])

                face_locations = face_recognition.face_locations(rgb_small)
                face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

                boxes = []
                for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                    name = "Unknown"

                    if len(self.known_encodings) > 0:
                        matches = face_recognition.compare_faces(
                            self.known_encodings, face_encoding, tolerance=MATCH_TOLERANCE
                        )
                        face_distances = face_recognition.face_distance(self.known_encodings, face_encoding)
                        best_match_index = np.argmin(face_distances)

                        if matches[best_match_index]:
                            name = self.known_names[best_match_index]
                            mark_attendance(name)

                    top, right, bottom, left = top * 4, right * 4, bottom * 4, left * 4
                    boxes.append((top, right, bottom, left, name))

                self.last_boxes = boxes

            for (top, right, bottom, left, name) in self.last_boxes:
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(img, (left, top), (right, bottom), color, 2)
                cv2.rectangle(img, (left, bottom - 25), (right, bottom), color, cv2.FILLED)
                cv2.putText(img, name, (left + 6, bottom - 6),
                            cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
        except Exception as e:
            cv2.putText(img, f"Error: {str(e)[:50]}", (10, 30),
                        cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 0, 255), 1)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


st.title("🧑‍💻 Face Recognition Attendance")
st.markdown('<p class="subtitle">Stand in front of the camera — you\'ll be recognized automatically.</p>', unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

with col1:
    webrtc_streamer(
        key="face-recognition",
        video_processor_factory=FaceRecognitionProcessor,
        media_stream_constraints={"video": True, "audio": False},
    )

with col2:
    st.markdown('<div class="status-card"><h3>Known People</h3>', unsafe_allow_html=True)
    if known_names:
        chips = "".join([f'<span class="person-chip">{n}</span>' for n in known_names])
        st.markdown(chips, unsafe_allow_html=True)
    else:
        st.markdown('<p class="empty-state">No known faces loaded. Add photos to the known_faces folder.</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="status-card"><h3>Today\'s Attendance</h3>', unsafe_allow_html=True)
    today = datetime.now().strftime("%Y-%m-%d")
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "r") as f:
            reader = csv.reader(f)
            rows = list(reader)
        today_rows = [row for row in rows[1:] if len(row) >= 3 and row[2] == today]
        if today_rows:
            for row in today_rows:
                st.markdown(f'<div class="attendance-row"><span>✅ {row[0]}</span><span>{row[1]}</span></div>', unsafe_allow_html=True)
        else:
            st.markdown('<p class="empty-state">No attendance marked yet today.</p>', unsafe_allow_html=True)
    else:
        st.markdown('<p class="empty-state">No attendance records yet.</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    components.html(
    """
    <script>
    function clickStartButton() {
        const buttons = window.parent.document.querySelectorAll('button');
        for (const button of buttons) {
            if (button.innerText === 'START') {
                button.click();
                return;
            }
        }
        setTimeout(clickStartButton, 500);
    }
    setTimeout(clickStartButton, 1000);
    </script>
    """,
    height=0,
)