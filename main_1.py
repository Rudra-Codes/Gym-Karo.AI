import cv2
# import streamlit as st
import numpy as np
import pandas as pd
# import datetime
# import time
# import pygame
import torch
import pickle
import mediapipe as mp
from mediapipe.framework.formats import landmark_pb2

mp_model_path = 'model/mediapipe/pose_landmarker_heavy.task'
model_yolo_path = "model/yolo/best_big_bounding.pt"
model_classification_path = "model/random forest/squat.pkl"

MIN_w = 10
MIN_h = 10

# model = torch.hub.load("ultralytics/yolov5", "custom", path=model_yolo_path)
model = torch.hub.load('./yolov5', 'custom', path=model_yolo_path, source='local')
# model.to("mps")
model.eval()

with open(model_classification_path, "rb") as f:
  model_e = pickle.load(f)

# mp_pose = mp.solutions.pose
# pose = mp_pose.Pose(
#     min_detection_confidence=0.5, min_tracking_confidence=0.7, model_complexity=2
# )
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
  base_options=BaseOptions(model_asset_path=mp_model_path),
  running_mode=VisionRunningMode.IMAGE,
  min_pose_detection_confidence=0.5,
  min_tracking_confidence=0.7, 
  # model_complexity=2
  )

landmarker = PoseLandmarker.create_from_options(options)

def detect_objects(frame):
  results = model(frame)
  pred = results.pred[0]
  # print(type(results), ' ', type(pred))
  # print(pred)
  return pred

def calculateAngle(a, b, c):
  a = np.array(a)  # 첫 번째 지점
  b = np.array(b)  # 중간 지점
  c = np.array(c)  # 끝 지점

  radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(
      a[1] - b[1], a[0] - b[0]
  )
  angle = np.abs(radians * 180.0 / np.pi)

  if angle > 180.0:
      angle = 360 - angle

  return angle


camera = cv2.VideoCapture(0)

if not camera.isOpened():
  raise RuntimeError("Could not open webcam.")
# video = cv2.VideoCapture("video3.mp4")
frames_count = 0
mp_drawing = mp.solutions.drawing_utils
while True:
  ret, frame = camera.read()
  if not ret:
    print("Ending...")
# angles_incorrect = angles(
    break
  frames_count += 1
  # if frames_count % 5 != 0:
  #   continue
  frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
  # frame_rgb = cv2.flip(frame_rgb, 1)
  results_yolo = detect_objects(frame_rgb)
  if results_yolo is not None:
    for det in results_yolo:
        c1, c2 = det[:2].int(), det[2:4].int()
        cls, conf, *_ = det
        label = f"person {conf:.2f}"
        c1 = (c1[0].item(), c1[1].item())
        c2 = (c2[0].item(), c2[1].item())
        frame_rgb = frame_rgb[c1[1] : c2[1], c1[0] : c2[0]]

        if conf >= 0.7 and frame_rgb.shape[0] >= MIN_h and frame_rgb.shape[1] >= MIN_w:
            mp_image = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=mp_image)
            results_pose = landmarker.detect(mp_image)

            if results_pose.pose_landmarks is not None:
              # landmarks = results_pose.pose_landmarks.landmark
              # nose = [
              #     landmarks[mp_pose.PoseLandmark.NOSE].x,
              #     landmarks[mp_pose.PoseLandmark.NOSE].y,
              # ]  # 코
              # left_shoulder = [
              #     landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].x,
              #     landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y,
              # ]  # 좌측 어깨
              # left_elbow = [
              #     landmarks[mp_pose.PoseLandmark.LEFT_ELBOW].x,
              #     landmarks[mp_pose.PoseLandmark.LEFT_ELBOW].y,
              # ]  # 좌측 팔꿈치
              # left_wrist = [
              #     landmarks[mp_pose.PoseLandmark.LEFT_WRIST].x,
              #     landmarks[mp_pose.PoseLandmark.LEFT_WRIST].y,
              # ]  # 좌측 손목
              # left_hip = [
              #     landmarks[mp_pose.PoseLandmark.LEFT_HIP].x,
              #     landmarks[mp_pose.PoseLandmark.LEFT_HIP].y,
              # ]  # 좌측 힙
              # left_knee = [
              #     landmarks[mp_pose.PoseLandmark.LEFT_KNEE].x,
              #     landmarks[mp_pose.PoseLandmark.LEFT_KNEE].y,
              # ]  # 좌측 무릎
              # left_ankle = [
              #     landmarks[mp_pose.PoseLandmark.LEFT_ANKLE].x,
              #     landmarks[mp_pose.PoseLandmark.LEFT_ANKLE].y,
              # ]  # 좌측 발목
              # left_heel = [
              #     landmarks[mp_pose.PoseLandmark.LEFT_HEEL].x,
              #     landmarks[mp_pose.PoseLandmark.LEFT_HEEL].y,
              # ]  # 좌측 힐
              # right_shoulder = [
              #     landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].x,
              #     landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].y,
              # ]  # 우측 어깨
              # right_elbow = [
              #     landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW].x,
              #     landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW].y,
              # ]  # 우측 팔꿈치
              # right_wrist = [
              #     landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].x,
              #     landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].y,
              # ]  # 우측 손목
              # right_hip = [
              #     landmarks[mp_pose.PoseLandmark.RIGHT_HIP].x,
              #     landmarks[mp_pose.PoseLandmark.RIGHT_HIP].y,
              # ]  # 우측 힙
              # right_knee = [
              #     landmarks[mp_pose.PoseLandmark.RIGHT_KNEE].x,
              #     landmarks[mp_pose.PoseLandmark.RIGHT_KNEE].y,
              # ]  # 우측 무릎
              # right_ankle = [
              #     landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE].x,
              #     landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE].y,
              # ]  # 우측 발목
              # right_heel = [
              #     landmarks[mp_pose.PoseLandmark.RIGHT_HEEL].x,
              #     landmarks[mp_pose.PoseLandmark.RIGHT_HEEL].y,
              # ]  # 우측 힐

              # 각도 계산
              # neck_angle = (
              #     calculateAngle(left_shoulder, nose, left_hip)
              #     + calculateAngle(right_shoulder, nose, right_hip) / 2
              # )
              # left_elbow_angle = calculateAngle(
              #     left_shoulder, left_elbow, left_wrist
              # )
              # right_elbow_angle = calculateAngle(
              #     right_shoulder, right_elbow, right_wrist
              # )
              # left_shoulder_angle = calculateAngle(
              #     left_elbow, left_shoulder, left_hip
              # )
              # right_shoulder_angle = calculateAngle(
              #     right_elbow, right_shoulder, right_hip
              # )
              # left_hip_angle = calculateAngle(
              #     left_shoulder, left_hip, left_knee
              # )
              # right_hip_angle = calculateAngle(
              #     right_shoulder, right_hip, right_knee
              # )
              # left_knee_angle = calculateAngle(
              #     left_hip, left_knee, left_ankle
              # )
              # right_knee_angle = calculateAngle(
              #     right_hip, right_knee, right_ankle
              # )
              # left_ankle_angle = calculateAngle(
              #     left_knee, left_ankle, left_heel
              # )
              # right_ankle_angle = calculateAngle(
              #     right_knee, right_ankle, right_heel
              # )
              pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
              pose_landmarks_proto.landmark.extend([
                  landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in results_pose.pose_landmarks[0]
              ])
              row = [
                coord
                for res in pose_landmarks_proto.landmark
                for coord in [res.x, res.y, res.z, res.visibility]
                ]
              X = pd.DataFrame([row])
              exercise_class = model_e.predict(X)[0]
              exercise_class_prob = model_e.predict_proba(X)[0]
              object_frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
              mp_drawing.draw_landmarks(
                  object_frame,
                  # results_pose.pose_landmarks,
                  pose_landmarks_proto,
                  mp.solutions.pose.POSE_CONNECTIONS,
                  mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4),
                  mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2),
              )
              h, w = frame.shape[:2]
              # print(type(h))
              cv2.putText(
                  frame,
                  exercise_class,
                  (int(h/4), int(w/4)),
                  cv2.FONT_HERSHEY_SIMPLEX,
                  1,
                  (255, 0, 0),
                  2,
                  cv2.LINE_AA,
                  # Coords
              )

              # scale = 0.3
              # resized = cv2.resize(
              #     object_frame,
              #     (int(w * scale), int(h * scale)),
              #     interpolation=cv2.INTER_AREA
              # )
              cv2.imshow("Original", frame)
              cv2.imshow("Result", object_frame)
              print(exercise_class,'\n', exercise_class_prob)

        else:
          print("Low confidence", conf.item())
  key = cv2.waitKey(1) & 0xFF
  if key == 27:
    break
camera.release()
cv2.destroyAllWindows()
  # print("correct" in exercise_class)
  # if "down" in exercise_class:
  #     current_stage = "down"
  #     posture_status.append(exercise_class)
  #     print(f"posture of exercise performer: {posture_status}")

print(frames_count)

# video = cv2.VideoCapture("video2.mp4")
# while True:
#   ret, frame = video.read()
#   if not ret:
#     print("Ending...")
#     break
#   frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#   frame = cv2.flip(frame, 1)
#   results_yolo = detect_objects(frame)
#   if results_yolo is not None:
#     for det in results_yolo:
#         c1, c2 = det[:2].int(), det[2:4].int()
#         cls, conf, *_ = det
#         label = f"person {conf:.2f}"

#         if conf >= 0:  # 신뢰도가 0.7 이상인 경우에만 객체 표시
#             # c1과 c2를 튜플로 변환
#             c1 = (c1[0].item(), c1[1].item())
#             c2 = (c2[0].item(), c2[1].item())

#             # YOLOv5로 검출된 객체의 프레임 추출
#             object_frame = frame[c1[1] : c2[1], c1[0] : c2[0]]

#             # Pose estimation을 수행하기 위해 객체 프레임을 처리
#             object_frame_rgb = cv2.cvtColor(object_frame, cv2.COLOR_BGR2RGB)
#             results_pose = pose.process(object_frame_rgb)

#             if results_pose.pose_landmarks is not None:
#               # landmarks = results_pose.pose_landmarks.landmark
#               # nose = [
#               #     landmarks[mp_pose.PoseLandmark.NOSE].x,
#               #     landmarks[mp_pose.PoseLandmark.NOSE].y,
#               # ]  # 코
#               # left_shoulder = [
#               #     landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].x,
#               #     landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y,
#               # ]  # 좌측 어깨
#               # left_elbow = [
#               #     landmarks[mp_pose.PoseLandmark.LEFT_ELBOW].x,
#               #     landmarks[mp_pose.PoseLandmark.LEFT_ELBOW].y,
#               # ]  # 좌측 팔꿈치
#               # left_wrist = [
#               #     landmarks[mp_pose.PoseLandmark.LEFT_WRIST].x,
#               #     landmarks[mp_pose.PoseLandmark.LEFT_WRIST].y,
#               # ]  # 좌측 손목
#               # left_hip = [
#               #     landmarks[mp_pose.PoseLandmark.LEFT_HIP].x,
#               #     landmarks[mp_pose.PoseLandmark.LEFT_HIP].y,
#               # ]  # 좌측 힙
#               # left_knee = [
#               #     landmarks[mp_pose.PoseLandmark.LEFT_KNEE].x,
#               #     landmarks[mp_pose.PoseLandmark.LEFT_KNEE].y,
#               # ]  # 좌측 무릎
#               # left_ankle = [
#               #     landmarks[mp_pose.PoseLandmark.LEFT_ANKLE].x,
#               #     landmarks[mp_pose.PoseLandmark.LEFT_ANKLE].y,
#               # ]  # 좌측 발목
#               # left_heel = [
#               #     landmarks[mp_pose.PoseLandmark.LEFT_HEEL].x,
#               #     landmarks[mp_pose.PoseLandmark.LEFT_HEEL].y,
#               # ]  # 좌측 힐
#               # right_shoulder = [
#               #     landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].x,
#               #     landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].y,
#               # ]  # 우측 어깨
#               # right_elbow = [
#               #     landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW].x,
#               #     landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW].y,
#               # ]  # 우측 팔꿈치
#               # right_wrist = [
#               #     landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].x,
#               #     landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].y,
#               # ]  # 우측 손목
#               # right_hip = [
#               #     landmarks[mp_pose.PoseLandmark.RIGHT_HIP].x,
#               #     landmarks[mp_pose.PoseLandmark.RIGHT_HIP].y,
#               # ]  # 우측 힙
#               # right_knee = [
#               #     landmarks[mp_pose.PoseLandmark.RIGHT_KNEE].x,
#               #     landmarks[mp_pose.PoseLandmark.RIGHT_KNEE].y,
#               # ]  # 우측 무릎
#               # right_ankle = [
#               #     landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE].x,
#               #     landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE].y,
#               # ]  # 우측 발목
#               # right_heel = [
#               #     landmarks[mp_pose.PoseLandmark.RIGHT_HEEL].x,
#               #     landmarks[mp_pose.PoseLandmark.RIGHT_HEEL].y,
#               # ]  # 우측 힐

#               # 각도 계산
#               # neck_angle = (
#               #     calculateAngle(left_shoulder, nose, left_hip)
#               #     + calculateAngle(right_shoulder, nose, right_hip) / 2
#               # )
#               # left_elbow_angle = calculateAngle(
#               #     left_shoulder, left_elbow, left_wrist
#               # )
#               # right_elbow_angle = calculateAngle(
#               #     right_shoulder, right_elbow, right_wrist
#               # )
#               # left_shoulder_angle = calculateAngle(
#               #     left_elbow, left_shoulder, left_hip
#               # )
#               # right_shoulder_angle = calculateAngle(
#               #     right_elbow, right_shoulder, right_hip
#               # )
#               # left_hip_angle = calculateAngle(
#               #     left_shoulder, left_hip, left_knee
#               # )
#               # right_hip_angle = calculateAngle(
#               #     right_shoulder, right_hip, right_knee
#               # )
#               # left_knee_angle = calculateAngle(
#               #     left_hip, left_knee, left_ankle
#               # )
#               # right_knee_angle = calculateAngle(
#               #     right_hip, right_knee, right_ankle
#               # )
#               # left_ankle_angle = calculateAngle(
#               #     left_knee, left_ankle, left_heel
#               # )
#               # right_ankle_angle = calculateAngle(
#               #     right_knee, right_ankle, right_heel
#               # )

#               row = [
#                 coord
#                 for res in results_pose.pose_landmarks.landmark
#                 for coord in [res.x, res.y, res.z, res.visibility]
#                 ]
#               X = pd.DataFrame([row])
#               exercise_class = model_e.predict(X)[0]
#               exercise_class_prob = model_e.predict_proba(X)[0]
#               print(exercise_class,'\n', exercise_class_prob)
#         else:
#           print("Low confidence")
# video.release()

#   # print("correct" in exercise_class)
#   # if "down" in exercise_class:
#   #     current_stage = "down"
#   #     posture_status.append(exercise_class)
#   #     print(f"posture of exercise performer: {posture_status}")

# print("neck_angle: ", neck_angle)
# print("left_elbow_angle: ", left_elbow_angle)
# print("right_elbow_angle: ", right_elbow_angle)
# print("left_shoulder_angle: ", left_shoulder_angle)
# print("right_shoulder_angle: ", right_shoulder_angle)
# print("left_hip_angle: ", left_hip_angle)
# print("right_hip_angle: ", right_hip_angle)
# print("left_knee_angle: ", left_knee_angle)
# print("right_knee_angle: ", right_knee_angle)
# print("left_ankle_angle: ", left_ankle_angle)
# print("right_ankle_angle: ", right_ankle_angle)

# from google.colab import drive
# drive.mount('/content/drive')

