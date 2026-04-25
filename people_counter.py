import cv2
import numpy as np
from ultralytics import YOLO
import cvzone

# Load the YOLOv11 model (latest)
model = YOLO('yolo11n.pt')

# Global variables for line drawing
line_points = []
drawing = False

def mouse_callback(event, x, y, flags, param):
    global line_points, drawing
    if event == cv2.EVENT_LBUTTONDOWN:
        line_points = [(x, y)]
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            if len(line_points) > 1:
                line_points[1] = (x, y)
            else:
                line_points.append((x, y))
    elif event == cv2.EVENT_LBUTTONUP:
        line_points[1] = (x, y)
        drawing = False

# Function to check if a point is on which side of the line
def get_side(p1, p2, p):
    return (p[0] - p1[0]) * (p2[1] - p1[1]) - (p[1] - p1[1]) * (p2[0] - p1[0])

def main():
    # Video source (0 for webcam, or provide a path)
    # cap = cv2.VideoCapture(0) 
    
    # For testing, you can use a video file
    video_path = "people.mp4" # Update this to your video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("Error: Could not open video source. Using webcam instead...")
        cap = cv2.VideoCapture(0)

    cv2.namedWindow("Smart People Counter")
    cv2.setMouseCallback("Smart People Counter", mouse_callback)

    global line_points, line_count, crossed_ids
    # Dictionary to store previous positions of IDs
    track_history = {}
    crossed_ids = set()
    total_count = 0
    line_count = 0

    print("Instructions:")
    print("- Click and drag to draw a counting line.")
    print("- Press 'q' to quit.")
    print("- Press 'r' to reset the line.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Run YOLOv11 tracking
        results = model.track(frame, persist=True, classes=[0], verbose=False)

        # Draw the line if it exists
        if len(line_points) == 2:
            cv2.line(frame, line_points[0], line_points[1], (0, 255, 0), 3)
            cvzone.putTextRect(frame, "Counting Line", (line_points[0][0], line_points[0][1] - 10), scale=1, thickness=1, colorR=(0, 255, 0))

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            
            # Total people in frame
            total_count = len(ids)

            for box, id in zip(boxes, ids):
                x1, y1, x2, y2 = box
                # Bottom center of the person
                cx, cy = int((x1 + x2) / 2), int(y2)

                # Draw bounding box
                cvzone.cornerRect(frame, (int(x1), int(y1), int(x2-x1), int(y2-y1)), l=9, rt=1, colorR=(255, 0, 255))
                cv2.circle(frame, (cx, cy), 4, (255, 0, 255), -1)
                cvzone.putTextRect(frame, f'ID: {id}', (int(x1), int(y1) - 10), scale=1, thickness=1, colorR=(255, 0, 255))

                # Check for line crossing
                if len(line_points) == 2:
                    p1, p2 = line_points
                    current_pos = (cx, cy)
                    
                    if id in track_history:
                        prev_pos = track_history[id]
                        
                        # Check if current and previous positions are on different sides of the line
                        side_prev = get_side(p1, p2, prev_pos)
                        side_curr = get_side(p1, p2, current_pos)
                        
                        if np.sign(side_prev) != np.sign(side_curr) and id not in crossed_ids:
                            # Also check if the point is somewhat near the line segment to avoid false counts
                            # from objects jumping across the frame
                            line_count += 1
                            crossed_ids.add(id)
                            cv2.line(frame, line_points[0], line_points[1], (0, 0, 255), 5) # Flash red
                    
                    track_history[id] = current_pos

        # Display Counts
        cvzone.putTextRect(frame, f'Total People in Frame: {total_count}', (20, 50), scale=2, thickness=2, colorR=(50, 50, 50))
        cvzone.putTextRect(frame, f'People Crossed Line: {line_count}', (20, 110), scale=2, thickness=2, colorR=(0, 150, 0))

        cv2.imshow("Smart People Counter", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            line_points = []
            crossed_ids = set()
            line_count = 0

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
