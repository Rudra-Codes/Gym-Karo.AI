import numpy as np
import mediapipe as mp
# from mediapipe.tasks import python
# from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2
from google import genai
import cv2
# from dotenv import load_dotenv
import os
from PIL import Image

os.environ['GEMINI_API_KEY'] = "Your Gemini Key here"
# load_dotenv()
model_path = 'model/mediapipe/pose_landmarker_heavy.task'
MODEL_PATH_RF = 'model/random forest/deadlift_rf.pkl'
MODEL_PATH_GB = 'model/random forest/deadlift_gb.pkl'
image_path_incorrect = 'data/testing/1_incorrect.jpeg'
image_path_correct = 'data/testing/1_correct.jpeg'
model = 'gemini-2.5-flash'
client = genai.Client()
angle_thresholds = {
    "neck": 10,              # head tilt / forward neck
    "left_elbow": 15,        # elbow flexion symmetry & control
    "right_elbow": 15,

    "left_shoulder": 12,     # shoulder elevation / swing
    "right_shoulder": 12,

    "left_hip": 10,          # torso lean / hip hinge
    "right_hip": 10,

    "left_knee": 8,          # knee lock or bend
    "right_knee": 8,

    "left_ankle": 8,         # foot stability
    "right_ankle": 8
}


# image_correct = Image.open(image_path_correct)
# image_incorrect = Image.open(image_path_incorrect)
image_correct = cv2.cvtColor(cv2.imread(image_path_correct), cv2.COLOR_BGR2RGB)
image_incorrect = cv2.cvtColor(cv2.imread(image_path_incorrect), cv2.COLOR_BGR2RGB)

mp_image_incorrect = mp.Image.create_from_file(image_path_incorrect)
mp_image_correct = mp.Image.create_from_file(image_path_correct)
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

def angles(pose_landmarker_result):
    nose = [
    pose_landmarker_result[0][0].x,
    pose_landmarker_result[0][0].y,
    ]   
    left_shoulder = [
        pose_landmarker_result[0][11].x,
        pose_landmarker_result[0][11].y,
    ]  # 좌측 어깨
    left_elbow = [
        pose_landmarker_result[0][13].x,
        pose_landmarker_result[0][13].y,
    ]  # 좌측 팔꿈치
    left_wrist = [
        pose_landmarker_result[0][15].x,
        pose_landmarker_result[0][15].y,
    ]  # 좌측 손목
    left_hip = [
        pose_landmarker_result[0][23].x,
        pose_landmarker_result[0][23].y,
    ]  # 좌측 힙
    left_knee = [
        pose_landmarker_result[0][25].x,
        pose_landmarker_result[0][25].y,
    ]  # 좌측 무릎
    left_ankle = [
        pose_landmarker_result[0][27].x,
        pose_landmarker_result[0][27].y,
    ]  # 좌측 발목
    left_heel = [
        pose_landmarker_result[0][29].x,
        pose_landmarker_result[0][29].y,
    ]  # 좌측 힐
    right_shoulder = [
        pose_landmarker_result[0][12].x,
        pose_landmarker_result[0][12].y,
    ]  # 우측 어깨
    right_elbow = [
        pose_landmarker_result[0][14].x,
        pose_landmarker_result[0][14].y,
    ]  # 우측 팔꿈치
    right_wrist = [
        pose_landmarker_result[0][16].x,
        pose_landmarker_result[0][16].y,
    ]  # 우측 손목
    right_hip = [
        pose_landmarker_result[0][24].x,
        pose_landmarker_result[0][24].y,
    ]  # 우측 힙
    right_knee = [
        pose_landmarker_result[0][26].x,
        pose_landmarker_result[0][26].y,
    ]  # 우측 무릎
    right_ankle = [
        pose_landmarker_result[0][28].x,
        pose_landmarker_result[0][28].y,
    ]  # 우측 발목
    right_heel = [
        pose_landmarker_result[0][30].x,
        pose_landmarker_result[0][30].y,
    ]

    neck_angle = (
        calculateAngle(left_shoulder, nose, left_hip)
        + calculateAngle(right_shoulder, nose, right_hip) / 2
    )
    left_elbow_angle = calculateAngle(
        left_shoulder, left_elbow, left_wrist
    )
    right_elbow_angle = calculateAngle(
        right_shoulder, right_elbow, right_wrist
    )
    left_shoulder_angle = calculateAngle(
        left_elbow, left_shoulder, left_hip
    )
    right_shoulder_angle = calculateAngle(
        right_elbow, right_shoulder, right_hip
    )
    left_hip_angle = calculateAngle(
        left_shoulder, left_hip, left_knee
    )
    right_hip_angle = calculateAngle(
        right_shoulder, right_hip, right_knee
    )
    left_knee_angle = calculateAngle(
        left_hip, left_knee, left_ankle
    )
    right_knee_angle = calculateAngle(
        right_hip, right_knee, right_ankle
    )
    left_ankle_angle = calculateAngle(
        left_knee, left_ankle, left_heel
    )
    right_ankle_angle = calculateAngle(
        right_knee, right_ankle, right_heel
    )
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
    return {"neck":neck_angle,
            "left_elbow":left_elbow_angle,
            "right_elbow":right_elbow_angle,
            "left_shoulder":left_shoulder_angle,
            "right_shoulder":right_shoulder_angle,
            "left_hip":left_hip_angle,
            "right_hip":right_hip_angle,
            "left_knee":left_knee_angle,
            "right_knee":right_knee_angle,
            "left_ankle":left_ankle_angle,
            "right_ankle":right_ankle_angle
            }
    # angles_list = ["neck", "left_elbow", "right_elbow", "left_shoulder", "right_shoulder", "left_hip, right_shoulder"]

def show_landmark(pose_landmarker_result, frame_rgb, window_name = 'Display'):
    pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
    pose_landmarks_proto.landmark.extend([
        landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in pose_landmarker_result[0]
    ])
    annoted = np.copy(frame_rgb)
    mp.solutions.drawing_utils.draw_landmarks(
    annoted,
    pose_landmarks_proto,
    mp.solutions.pose.POSE_CONNECTIONS,
    mp.solutions.drawing_utils.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4),
    mp.solutions.drawing_utils.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2),
    )
    cv2.imshow(window_name, annoted)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE)

with PoseLandmarker.create_from_options(options) as landmarker:
    pose_landmarker_incorrect = landmarker.detect(mp_image_incorrect)
    pose_landmarker_correct = landmarker.detect(mp_image_correct)

# print(dir(pose_landmarker_result))
# print(type(pose_landmarker_result.pose_landmarks[0]))
# print(dir(pose_landmarker_result.pose_landmarks))
# print(pose_landmarker_incorrect.pose_landmarks[0][0].x)

angles_correct = angles(pose_landmarker_correct.pose_landmarks)
angles_incorrect = angles(pose_landmarker_incorrect.pose_landmarks)


incorrect_angles:list[str] = []
for key, value in angles_incorrect.items():
    if (abs(angles_correct[key]-value)>angle_thresholds[key]):
        incorrect_angles.append(key)

print(incorrect_angles)
# show_landmark(pose_landmarker_correct.pose_landmarks, image_correct, 'Correct')
# show_landmark(pose_landmarker_incorrect.pose_landmarks, image_incorrect, 'Incorrect')
# cv2.waitKey(0)
# cv2.destroyAllWindows

response = client.models.generate_content(
    model=model,
    contents=[
    "This is the first image. A reference image showing the correct posture of a man performing the exercise properly.",
    Image.fromarray(cv2.resize(image_correct, (640, 640))),

    "This is the second image. An image of the user performing the same exercise with incorrect posture, containing visible joint and alignment mistakes.",
    Image.fromarray(cv2.resize(image_incorrect, (640, 640))),

    '''
    System Prompt:
    You are an expert fitness coach, physical therapist, and biomechanics analyst.
    You analyze human exercise posture using visual input and provide clear, constructive, and safety-focused feedback.

    User:
    Compare Image 2 against Image 1 and provide detailed, actionable posture correction feedback.
    The following posture errors have already been identified in the user image:
    '''
    +
    " ".join(incorrect_angles)
    +
    'Just output mistakes in second image.'
])

# response = client.models.generate_content(
#     model=model,
#     contents=["How are you?"]
# )

print(response.text)
