import cv2
import numpy as np
from flask import Flask, render_template, Response, request, jsonify
from flask_socketio import SocketIO
from ultralytics import YOLO
import threading
import time
import os
from werkzeug.utils import secure_filename
from gevent import monkey
monkey.patch_all()

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='gevent')

# Load YOLO model
model = YOLO('yolo11n.pt')

# Shared state
line_points = []
entry_count = 0
exit_count = 0
total_count = 0
video_source = "people.mp4"
latest_frame = None
lock = threading.Lock()
restart_needed = False

# Tracking history
track_history = {}
crossed_ids = set()

def get_side(p1, p2, p):
    return (p[0] - p1[0]) * (p2[1] - p1[1]) - (p[1] - p1[1]) * (p2[0] - p1[0])

def video_worker():
    global entry_count, exit_count, total_count, line_points, crossed_ids, track_history, latest_frame, video_source, restart_needed
    
    cap = cv2.VideoCapture(video_source)
    
    while True:
        if restart_needed:
            cap.release()
            cap = cv2.VideoCapture(video_source)
            with lock:
                entry_count = 0
                exit_count = 0
                crossed_ids = set()
                track_history = {}
                restart_needed = False

        success, frame = cap.read()
        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Loop video
            continue

        # Run YOLO tracking
        results = model.track(frame, persist=True, classes=[0], verbose=False)

        with lock:
            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                ids = results[0].boxes.id.cpu().numpy().astype(int)
                
                total_count = len(ids)

                for box, id in zip(boxes, ids):
                    x1, y1, x2, y2 = box
                    cx, cy = int((x1 + x2) / 2), int(y2)

                    # Draw on frame
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
                    cv2.putText(frame, f"ID: {id}", (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                    cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

                    # Entry/Exit crossing logic
                    if len(line_points) == 2:
                        p1, p2 = line_points
                        current_pos = (cx, cy)
                        
                        if id in track_history:
                            prev_pos = track_history[id]
                            side_prev = get_side(p1, p2, prev_pos)
                            side_curr = get_side(p1, p2, current_pos)
                            
                            if np.sign(side_prev) != np.sign(side_curr) and id not in crossed_ids:
                                # Determine direction
                                if side_prev > 0: # Crossing from side A to B
                                    entry_count += 1
                                    cv2.circle(frame, (cx, cy), 15, (0, 255, 0), -1)
                                else: # Crossing from side B to A
                                    exit_count += 1
                                    cv2.circle(frame, (cx, cy), 15, (0, 0, 255), -1)
                                
                                crossed_ids.add(id)
                        
                        track_history[id] = current_pos

            # Draw the line
            if len(line_points) == 2:
                cv2.line(frame, line_points[0], line_points[1], (0, 255, 0), 3)

            # Emit stats
            socketio.emit('stats', {'total': total_count, 'entry': entry_count, 'exit': exit_count})

            # Encode frame
            ret, buffer = cv2.imencode('.jpg', frame)
            latest_frame = buffer.tobytes()
        
        time.sleep(0.01)

# Start background worker
thread = threading.Thread(target=video_worker, daemon=True)
thread.start()

@app.route('/')
def index():
    return render_template('index.html')

def gen_frames():
    global latest_frame
    while True:
        if latest_frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + latest_frame + b'\r\n')
        time.sleep(0.04)

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/upload', methods=['POST'])
def upload_file():
    global video_source, restart_needed
    if 'file' not in request.files:
        return jsonify({"status": "error", "message": "No file part"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"status": "error", "message": "No selected file"}), 400
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        with lock:
            video_source = filepath
            restart_needed = True
        return jsonify({"status": "success", "filename": filename})

@app.route('/set_line', methods=['POST'])
def set_line():
    global line_points
    try:
        data = request.json
        p1, p2 = data['p1'], data['p2']
        with lock:
            line_points = [(int(p1['x']), int(p1['y'])), (int(p2['x']), int(p2['y']))]
        return jsonify({"status": "success"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/reset', methods=['POST'])
def reset():
    global entry_count, exit_count, crossed_ids, track_history
    with lock:
        entry_count = 0
        exit_count = 0
        crossed_ids = set()
        track_history = {}
    return jsonify({"status": "success"})

if __name__ == '__main__':
    socketio.run(app, debug=True, port=5000, allow_unsafe_werkzeug=True)
