from fastapi import FastAPI
from traffic_analysis import detect_events, extract_frames, generate_summary
import cv2

app = FastAPI()

@app.get("/analyze-video")
async def analyze_video():
    video_path = r"E:\TrafficAssistantProject\videos\sample_video.mp4"
    print(f"Attempting to open: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video FPS: {fps}")
    cap.release()

    frames = extract_frames(video_path)
    print(f"Number of frames extracted: {len(frames)}")

    events = detect_events(frames, fps)
    print(f"Events detected: {events}")

    summary = generate_summary(events)
    print(f"Summary generated: {summary}")

    return {"summary": summary}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
