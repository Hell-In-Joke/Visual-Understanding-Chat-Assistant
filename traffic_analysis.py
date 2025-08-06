import cv2
from ultralytics import YOLO
import numpy as np

# Initialize YOLO model
model = YOLO('yolov8n.pt')

# Extract frames
def extract_frames(video_path, sample_rate=1):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Couldn’t open the video!")
        return []
    frames = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % sample_rate == 0:
            frames.append(frame)
        frame_count += 1
    cap.release()
    return frames

# Detect events
def detect_events(frames, fps):
    events = []
    frame_count = 0
    for frame in frames:
        results = model(frame)
        detections = results[0].boxes.data.cpu().numpy()
        pedestrians = detections[detections[:, 5] == 0]  # Class 0 is person
        motorcycle_center = (frame.shape[1] // 2, frame.shape[0] // 2)
        for ped in pedestrians:
            x1, y1, x2, y2 = ped[:4].astype(int)
            ped_center = ((x1 + x2) // 2, (y1 + y2) // 2)
            distance = np.sqrt((ped_center[0] - motorcycle_center[0])**2 + 
                               (ped_center[1] - motorcycle_center[1])**2)
            if distance < frame.shape[1] // 8:
                timestamp = frame_count / fps
                is_duplicate = any(abs(event['timestamp'] - timestamp) < 0.2 for event in events)
                if not is_duplicate:
                    events.append({
                        'timestamp': timestamp,
                        'type': 'pedestrian_crossing',
                        'description': f"A pedestrian crossed unsafely at {timestamp:.1f}s"
                    })
        frame_count += 1
    return events

# Generate summary
def generate_summary(events):
    if not events:
        return "No significant events detected."
    summary = "Summary of events:\n"
    for event in events:
        timestamp = event['timestamp']
        minutes = int(timestamp // 60)
        seconds = int(timestamp % 60)
        summary += f"- At {minutes:02d}:{seconds:02d}, {event['description']}.\n"
    return summary
