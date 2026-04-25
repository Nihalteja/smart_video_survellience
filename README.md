# Smart Video Surveillance - People Counter

This project uses YOLOv11 (the latest YOLO model) to detect and track people in a video. It features a custom line drawing tool that allows you to count how many people cross a specific line.

## Features
- **Real-time People Detection**: Uses YOLOv11 for high-speed, accurate detection.
- **Object Tracking**: Maintains identity of people across frames using built-in tracking.
- **Custom Counting Line**: Draw your own line on the video using the mouse.
- **Bi-directional Counting Logic**: Counts people when they cross the line from either side.

## Setup

1. **Virtual Environment**: A virtual environment `venv` has already been created.
2. **Dependencies**: All dependencies have been installed in the `venv`.
3. **Model**: The script will automatically download the `yolo11n.pt` model on the first run.

## How to Run

1. Activate the virtual environment:
   ```powershell
   .\venv\Scripts\activate
   ```
2. Run the script:
   ```bash
   python people_counter.py
   ```

## Controls
- **Left Click & Drag**: Draw a counting line on the screen.
- **'r'**: Reset the line and the counter.
- **'q'**: Quit the application.

## Project Structure
- `people_counter.py`: Main script for detection and counting.
- `people.mp4`: A sample video for testing.
- `requirements.txt`: List of Python dependencies.
- `venv/`: Python virtual environment.
