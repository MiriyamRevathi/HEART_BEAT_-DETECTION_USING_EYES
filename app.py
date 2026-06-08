import cv2
import numpy as np

from utils.camera import get_camera
from utils.face_detector import detect_faces
from utils.eye_detector import detect_eyes

from utils.signal_processor import (
    extract_green_signal,
    update_signal_buffer
)

from utils.bpm_estimator import (
    estimate_bpm,
    smooth_bpm
)

from utils.confidence_calculator import (
    calculate_accuracy
)


def draw_signal_graph(frame, signal):

    if len(signal) < 2:
        return

    graph_height = 150
    graph_width = 300

    graph_x = 20
    graph_y = frame.shape[0] - 20

    normalized = np.array(signal)

    normalized = normalized - np.min(normalized)

    if np.max(normalized) > 0:
        normalized = normalized / np.max(normalized)

    points = []

    for i in range(len(normalized)):

        x = graph_x + int(
            i * graph_width / len(normalized)
        )

        y = graph_y - int(
            normalized[i] * graph_height
        )

        points.append((x, y))

    cv2.rectangle(
        frame,
        (graph_x - 5, graph_y - graph_height - 5),
        (graph_x + graph_width + 5, graph_y + 5),
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        "Pulse Signal",
        (graph_x, graph_y - graph_height - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )

    for i in range(1, len(points)):
        cv2.line(
            frame,
            points[i - 1],
            points[i],
            (0, 255, 255),
            2
        )


camera = get_camera()

bpm = 0
frequency = 0
accuracy = 0
status = "Calculating..."

while True:

    success, frame = camera.read()

    if not success:
        break

    faces = detect_faces(frame)

    for (x, y, w, h) in faces:

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        face_roi = frame[y:y+h, x:x+w]

        eyes = detect_eyes(face_roi)

        for (ex, ey, ew, eh) in eyes:

            cv2.rectangle(
                face_roi,
                (ex, ey),
                (ex + ew, ey + eh),
                (255, 0, 0),
                2
            )

            eye_roi = face_roi[
                ey:ey+eh,
                ex:ex+ew
            ]

            green_value = extract_green_signal(
                eye_roi
            )

            if green_value is not None:

                signal = update_signal_buffer(
                    green_value
                )

                draw_signal_graph(
                    frame,
                    signal
                )

                raw_bpm, frequency = estimate_bpm(
                    signal
                )

                bpm = smooth_bpm(
                    raw_bpm
                )

                accuracy = calculate_accuracy(
                    bpm
                )

                if bpm == 0:
                    status = "Calculating"

                elif bpm < 60:
                    status = "LOW"

                elif bpm <= 100:
                    status = "NORMAL"

                else:
                    status = "HIGH"

        cv2.putText(
            frame,
            f"Status: {status}",
            (x, y - 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 255),
            2
        )

        cv2.putText(
            frame,
            f"Accuracy: {accuracy}%",
            (x, y - 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Freq: {frequency} Hz",
            (x, y - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"BPM: {bpm}",
            (x, y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow(
        "Heart Rate Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()