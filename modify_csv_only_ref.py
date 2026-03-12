import mediapipe as mp
import cv2
import numpy as np
import pandas as pd

REF_VIDEO_PATH = 'data/videos/push-up/push-up_45.mp4'
model_path = 'model/mediapipe/pose_landmarker_heavy.task'
TARGET_FRAMES = 100


BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path,
                            delegate=mp.tasks.BaseOptions.Delegate.GPU),
    running_mode=VisionRunningMode.IMAGE)

landmarker = PoseLandmarker.create_from_options(options)

def process_ref(path, target_frames):
    cap = cv2.VideoCapture(path)
    target_frames = min(target_frames, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    if not cap.isOpened():
        print("Not able to open video")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        print('No frames in video')
    
    indices = np.linspace(0, total_frames - 1, target_frames, dtype=int)
    ref_data = []
    for frame_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            print('Chud gya index out of range')
            break

        cv2.imshow('display', frame)
        key = cv2.waitKey(0) & 0xFF

        if key == ord('u'):
            state = "up"
        elif key == ord('d'):
            state = "down"
        elif key == ord('e'):
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=mp_image)
        results_pose_ref = landmarker.detect(mp_image)
        process_frame = {'class':state}
        for i, lm in enumerate(results_pose_ref.pose_landmarks[0], start=1):
            process_frame[f"x{i}"] = lm.x
            process_frame[f"y{i}"] = lm.y
            process_frame[f"z{i}"] = lm.z
            process_frame[f"v{i}"] = lm.visibility
        ref_data.append(process_frame)
    cap.release()
    cv2.destroyAllWindows()
    return ref_data

df = pd.DataFrame(process_ref(REF_VIDEO_PATH, TARGET_FRAMES))
print(df.head())
df.to_csv('output_with_class.csv', index=False)