import pandas as pd
import cv2
import numpy as np
import pickle
# REF_VIDEO_PATH = 'data/videos/push-up/ref.mp4'
REF_VIDEO_PATH = 'data/videos/push-up/push-up_45.mp4'
TARGET_FRAMES = 100


def mark_states(path, target_frames):
    video = cv2.VideoCapture(path)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    target_frames = min(target_frames, total_frames)
    if total_frames <= 0:
        print('No frames in video')
        return None
    
    states_indices = {}
    indices = np.linspace(0, total_frames - 1, target_frames, dtype=int)
    for frame_idx in indices:
        video.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = video.read()
        if not ret:
            print('Chud gya index out of range')
            break
        
        # frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cv2.imshow('display', frame)
        key = cv2.waitKey(0) & 0xFF

        if key == ord('u'):
            state = "up"
        elif key == ord('d'):
            state = "down"
        elif key == ord('e'):
            break
        
        states_indices[frame_idx] = state
    video.release()
    cv2.destroyAllWindows()
    with open('ref_states.pkl', 'wb') as f:
        pickle.dump(states_indices, f)
    return states_indices

states_indices = mark_states(REF_VIDEO_PATH, TARGET_FRAMES)
df = pd.read_csv('output.csv')
df['class'] = df['matched_ref_index'].map(states_indices)
print(df.head())
df.to_csv('output_with_class.csv', index=False)



    


