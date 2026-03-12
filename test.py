from pathlib import Path

DATA_VIDEO_PATH = 'data/videos/push-up'

video_files = Path(DATA_VIDEO_PATH).glob('*.mp4')

for i in video_files:
    print(i)