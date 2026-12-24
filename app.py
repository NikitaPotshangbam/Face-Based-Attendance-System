
import streamlit as st
import face_recognition
import numpy as np
import pandas as pd
import pickle
import os
from datetime import datetime
from PIL import Image

st.set_page_config(page_title="Face Attendance System", page_icon="📸")

st.title("Face-Based Attendance System")
st.write("Capture your photo to mark attendance.")

ENCODINGS_PATH = "encodings.pkl"
ATTENDANCE_CSV = "attendance.csv"


@st.cache_resource
def load_encodings():
    with open(ENCODINGS_PATH, "rb") as file:
        data = pickle.load(file)
    return data["encodings"], data["names"]


def mark_attendance(name):
    today = datetime.now().strftime("%Y-%m-%d")
    current_time = datetime.now().strftime("%H:%M:%S")

    if os.path.exists(ATTENDANCE_CSV):
        df = pd.read_csv(ATTENDANCE_CSV)
    else:
        df = pd.DataFrame(columns=["Name", "Date", "Time"])

    already_marked = (
        (df["Name"] == name) & (df["Date"] == today)
    ).any()

    if not already_marked:
        new_record = pd.DataFrame([{
            "Name": name,
            "Date": today,
            "Time": current_time
        }])

        df = pd.concat([df, new_record], ignore_index=True)
        df.to_csv(ATTENDANCE_CSV, index=False)
        return True

    return False


if not os.path.exists(ENCODINGS_PATH):
    st.error("Model file encodings.pkl not found.")
    st.stop()

known_encodings, known_names = load_encodings()

photo = st.camera_input("Take your photo")

if photo is not None:
    image = Image.open(photo).convert("RGB")
    image_array = np.array(image)

    locations = face_recognition.face_locations(image_array)
    encodings = face_recognition.face_encodings(
        image_array, locations
    )

    if len(encodings) == 0:
        st.warning("No face detected. Please try again.")

    else:
        for face_encoding in encodings:
            matches = face_recognition.compare_faces(
                known_encodings,
                face_encoding,
                tolerance=0.5
            )

            distances = face_recognition.face_distance(
                known_encodings, face_encoding
            )

            best_match = np.argmin(distances)

            if matches[best_match]:
                name = known_names[best_match]

                if mark_attendance(name):
                    st.success(f"Attendance marked for {name}!")
                else:
                    st.info(f"{name}: Attendance already marked today.")

            else:
                st.error("Face not recognized. Please register first.")

st.subheader("Today's Attendance")

if os.path.exists(ATTENDANCE_CSV):
    attendance = pd.read_csv(ATTENDANCE_CSV)
    today = datetime.now().strftime("%Y-%m-%d")
    today_records = attendance[attendance["Date"] == today]
    st.dataframe(today_records, use_container_width=True)
else:
    st.info("No attendance records yet.")
