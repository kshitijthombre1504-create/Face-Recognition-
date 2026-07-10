import face_recognition
import cv2
import numpy as np
import os
import csv
from datetime import datetime

KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_FILE = "attendance.csv"
MATCH_TOLERANCE = 0.5
FRAME_RESIZE_SCALE = 0.25


def load_known_faces(known_faces_dir):
    known_encodings = []
    known_names = []

    if not os.path.exists(known_faces_dir):
        os.makedirs(known_faces_dir)
        print(f"Created '{known_faces_dir}' folder. Add reference photos there and re-run.")
        return known_encodings, known_names

    for filename in os.listdir(known_faces_dir):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        filepath = os.path.join(known_faces_dir, filename)
        image = face_recognition.load_image_file(filepath)

        encodings = face_recognition.face_encodings(image)

        if len(encodings) == 0:
            print(f"⚠️  No face found in {filename}, skipping.")
            continue

        known_encodings.append(encodings[0])

        name = os.path.splitext(filename)[0].replace("_", " ")
        known_names.append(name)
        print(f"✅ Loaded: {name}")

    return known_encodings, known_names


def mark_attendance(name):
    today = datetime.now().strftime("%Y-%m-%d")
    now_time = datetime.now().strftime("%H:%M:%S")

    already_marked = False
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2 and row[0] == name and row[2] == today:
                    already_marked = True
                    break

    if not already_marked:
        file_exists = os.path.exists(ATTENDANCE_FILE)
        with open(ATTENDANCE_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Name", "Time", "Date"])
            writer.writerow([name, now_time, today])
        print(f"📝 Attendance marked for {name} at {now_time}")


def run_face_recognition():
    print("Loading known faces...")
    known_encodings, known_names = load_known_faces(KNOWN_FACES_DIR)

    if len(known_encodings) == 0:
        print("No known faces loaded yet. Add photos to 'known_faces/' first.")

    print("Starting webcam... Press 'q' to quit.")
    video_capture = cv2.VideoCapture(0)

    if not video_capture.isOpened():
        print("❌ Could not access the webcam. Check your camera connection/permissions.")
        return

    while True:
        ret, frame = video_capture.read()
        if not ret:
            print("Failed to grab frame.")
            break

        small_frame = cv2.resize(frame, (0, 0), fx=FRAME_RESIZE_SCALE, fy=FRAME_RESIZE_SCALE)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            name = "Unknown"

            if len(known_encodings) > 0:
                matches = face_recognition.compare_faces(
                    known_encodings, face_encoding, tolerance=MATCH_TOLERANCE
                )
                face_distances = face_recognition.face_distance(known_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)

                if matches[best_match_index]:
                    name = known_names[best_match_index]
                    mark_attendance(name)

            scale = int(1 / FRAME_RESIZE_SCALE)
            top, right, bottom, left = top * scale, right * scale, bottom * scale, left * scale

            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 25), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Face Recognition App - press 'q' to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video_capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_face_recognition()