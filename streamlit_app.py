import streamlit as st
import face_recognition
import numpy as np
import os
import csv
from datetime import datetime
from PIL import Image

KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_FILE = "attendance.csv"
MATCH_TOLERANCE = 0.5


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
        return True
    return False


def recognize_face(image, known_encodings, known_names):
    image_np = np.array(image.convert("RGB"))
    face_locations = face_recognition.face_locations(image_np)
    face_encodings = face_recognition.face_encodings(image_np, face_locations)

    results = []
    for face_encoding in face_encodings:
        name = "Unknown"
        if len(known_encodings) > 0:
            matches = face_recognition.compare_faces(
                known_encodings, face_encoding, tolerance=MATCH_TOLERANCE
            )
            face_distances = face_recognition.face_distance(known_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_names[best_match_index]
        results.append(name)

    return results, face_locations


st.set_page_config(page_title="Face Recognition Attendance", page_icon="🧑‍💻")

st.title("🧑‍💻 Face Recognition Attendance")
st.write("Take a photo using your camera below to check in.")

known_encodings, known_names = load_known_faces(KNOWN_FACES_DIR)

with st.sidebar:
    st.header("📋 Known People")
    if known_names:
        for n in known_names:
            st.write(f"- {n}")
    else:
        st.write("No known faces loaded yet. Add photos to the 'known_faces' folder.")

    st.header("📝 Today's Attendance")
    today = datetime.now().strftime("%Y-%m-%d")
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "r") as f:
            reader = csv.reader(f)
            rows = list(reader)
        today_rows = [row for row in rows[1:] if len(row) >= 3 and row[2] == today]
        if today_rows:
            for row in today_rows:
                st.write(f"✅ {row[0]} — {row[1]}")
        else:
            st.write("No attendance marked yet today.")
    else:
        st.write("No attendance records yet.")

photo = st.camera_input("Take a photo")

if photo is not None:
    image = Image.open(photo)
    names, locations = recognize_face(image, known_encodings, known_names)

    if not names:
        st.warning("No face detected. Try again with better lighting or positioning.")
    else:
        for name in names:
            if name == "Unknown":
                st.error(f"❌ Face not recognized.")
            else:
                newly_marked = mark_attendance(name)
                if newly_marked:
                    st.success(f"✅ Welcome, {name}! Attendance marked.")
                else:
                    st.info(f"👋 Hi {name}, you're already marked present today.")