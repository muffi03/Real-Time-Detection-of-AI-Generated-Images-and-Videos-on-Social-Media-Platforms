import cv2
from predict import predict_image
from datetime import datetime

def detect_video(video_path):

    cap = cv2.VideoCapture(video_path)

    frame_count = 0

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        if frame_count % 30 == 0:

            cv2.imwrite("frame.jpg", frame)

            result = predict_image(frame)

            print("Frame detection:", result)

            with open("../logs/detection_log.txt","a") as log:
                log.write(f"{datetime.now()} - Video Frame: {result}\n")

        frame_count += 1

    cap.release()