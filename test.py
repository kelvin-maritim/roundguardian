import cv2
import numpy as np
from collections import defaultdict
from sort.sort import Sort
from ultralytics import YOLO
from flask import Flask, Response, render_template, jsonify
from datetime import datetime
import json  # Import json module to load traversals.json

# Initialize Flask app
app = Flask(__name__)

# Load YOLOv8 model (assuming 'best.pt' is your custom trained model)
model = YOLO('best.pt')

# Global flag to manage video stream state
video_stream_active = False

# Function to initialize video capture
def initialize_video_capture():
    global cap, video_stream_active
    if not video_stream_active:
        video_path = 'video_test.mp4'
        cap = cv2.VideoCapture(video_path)
        video_stream_active = True

# Function to parse the zone coordinates from the file
def parse_zones(file_path):
    zones = {}
    with open(file_path, 'r') as file:
        lines = file.readlines()
        current_zone = None
        for line in lines:
            line = line.strip()
            if line.startswith('Zone'):
                current_zone = line.split(':')[0].strip()
                zones[current_zone] = []
            elif line.startswith('('):
                x, y = line.strip('()').split(',')
                zones[current_zone].append((float(x), float(y)))
    return zones

# Function to scale the zone coordinates to frame dimensions
def scale_zones(zones, frame_width, frame_height):
    scaled_zones = {}
    for zone_name, points in zones.items():
        scaled_points = [(int(x * frame_width), int(y * frame_height)) for x, y in points]
        scaled_zones[zone_name] = np.array(scaled_points, dtype=np.int32)
    return scaled_zones

# Parse the zones from the file
zone_file_path = 'coordinates (2).txt'
zones = parse_zones(zone_file_path)

# Initialize video capture
initialize_video_capture()

# Example frame dimensions (replace with actual video dimensions)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Scale the zones to the frame dimensions
scaled_zones = scale_zones(zones, frame_width, frame_height)

# Load valid traversals from traversals.json
with open('traversals.json', 'r') as f:
    valid_traversals = json.load(f)

# Extract start zones from valid_traversals
start_zones = list(valid_traversals.keys())

# Extract end zones from valid_traversals
end_zones = set()
for patterns in valid_traversals.values():
    for pattern in patterns:
        if pattern:  # Ensure the pattern is not empty
            end_zones.add(pattern[-1].strip().rstrip(','))

# Initialize SORT tracker
tracker = Sort(min_hits=3, max_age=5, iou_threshold=0.3)

# Dictionary to store vehicle trajectories
vehicle_trajectories = defaultdict(list)

# List to store violations
violations_list = []

# Dictionary to track the last zone for each vehicle
vehicle_last_zone = {}

# Set to track logged violations by vehicle ID (to prevent duplicates)
logged_violations = set()

def is_within_zone(centroid, zone):
    """
    Check if a centroid (x, y) is inside a polygonal zone.
    """
    return cv2.pointPolygonTest(zone, centroid, False) >= 0

def check_valid_traversal(trajectory, valid_traversals):
    """
    Check if a vehicle's trajectory matches any valid traversal pattern.
    Normalize zone names and ensure exact matching.
    """
    # Normalize the trajectory (remove trailing commas and whitespace)
    normalized_trajectory = [zone.strip().rstrip(',') for zone in trajectory]

    for start_zone, patterns in valid_traversals.items():
        # Normalize the start zone
        normalized_start_zone = start_zone.strip().rstrip(',')
        
        # Check if the trajectory starts with the normalized start zone
        if normalized_trajectory[0] == normalized_start_zone:
            for pattern in patterns:
                # Normalize the pattern
                normalized_pattern = [zone.strip().rstrip(',') for zone in pattern]
                
                # Check if the normalized trajectory matches the normalized pattern
                if normalized_trajectory == normalized_pattern:
                    return True
    return False

def check_violations(trajectory, zones, track_id):
    """
    Check if a vehicle's trajectory violates the valid traversal rules.
    Only process vehicles that start in a valid start zone and reach an end zone.
    Prevent duplicate violations for the same vehicle ID.
    """
    zone_sequence = []
    for centroid in trajectory:
        for zone_name, zone_points in zones.items():
            if is_within_zone(centroid, zone_points):
                # Only add the zone if it's different from the last zone
                if not zone_sequence or zone_sequence[-1] != zone_name:
                    zone_sequence.append(zone_name)
                break

    # Check if the trajectory starts with a valid start zone
    if len(zone_sequence) > 0 and zone_sequence[0] in start_zones:
        # Check if the trajectory reaches any end zone
        if any(zone in end_zones for zone in zone_sequence):
            # Check if the trajectory is valid
            if not check_valid_traversal(zone_sequence, valid_traversals):
                # Check if the vehicle ID has already been logged
                if track_id not in logged_violations:
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    violation = {
                        'violation_id': len(violations_list) + 1,
                        'vehicle_id': track_id,
                        'timestamp': timestamp,
                        'violation_type': 'invalid_traversal',
                        'zone_sequence': zone_sequence,
                        'full_trajectory': trajectory  # Include the full trajectory
                    }
                    violations_list.append(violation)
                    logged_violations.add(track_id)  # Add the vehicle ID to the set of logged violations
                    print(f'Invalid traversal detected: {violation}')

def log_vehicle_movement(track_id, zone_name):
    """
    Log the movement of a vehicle to logs.log.
    Only append the zone if it has changed.
    """
    if track_id not in vehicle_last_zone:
        vehicle_last_zone[track_id] = []
        vehicle_last_zone[track_id].append(zone_name)
        log_entry = f"{track_id} - [{zone_name}]\n"
    else:
        if zone_name != vehicle_last_zone[track_id][-1]:
            vehicle_last_zone[track_id].append(zone_name)
            log_entry = f"{track_id} - {vehicle_last_zone[track_id]}\n"
        else:
            return  # No change in zone, do not log

    # Append the log entry to logs.log
    with open("logs.log", "a") as log_file:
        log_file.write(log_entry)

def generate_frames():
    global video_stream_active
    while video_stream_active and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Perform object detection
        results = model(frame, device='mps')  # Use 'mps' for Apple Silicon, or 'cpu' if not available
        detections = np.empty((0, 5))  # Initialize empty array for detections

        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu()  # Get bounding box coordinates
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                conf = box.conf[0].cpu()  # Get confidence score

                # Append detection to the detections array
                detections = np.vstack((detections, np.array([x1, y1, x2, y2, conf])))

        # Update SORT tracker
        tracks = tracker.update(detections)

        # List to store currently tracked vehicle IDs
        active_track_ids = set()

        # Process each tracked vehicle
        for track in tracks:
            x1, y1, x2, y2, track_id = track
            active_track_ids.add(track_id)

            # Ensure the coordinates are valid integers
            try:
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            except (ValueError, TypeError):
                print(f"Invalid bounding box coordinates: {x1}, {y1}, {x2}, {y2}")
                continue

            # Ensure the coordinates are within the frame dimensions
            if x1 < 0 or y1 < 0 or x2 > frame.shape[1] or y2 > frame.shape[0]:
                print(f"Bounding box out of frame bounds: {x1}, {y1}, {x2}, {y2}")
                continue

            # Calculate centroid of the bounding box
            centroid = ((x1 + x2) // 2, (y1 + y2) // 2)

            # Store the centroid in the vehicle's trajectory
            vehicle_trajectories[track_id].append(centroid)

            # Check if the centroid is inside any zone
            for zone_name, zone_points in scaled_zones.items():
                if is_within_zone(centroid, zone_points):
                    # Log the vehicle's movement only if the zone has changed
                    if track_id not in vehicle_last_zone or vehicle_last_zone[track_id][-1] != zone_name:
                        print(f'Vehicle {track_id} entered {zone_name}')
                        log_vehicle_movement(track_id, zone_name)  # Log the vehicle's movement
                    break

        # Check for vehicles that are no longer being tracked
        for track_id in list(vehicle_trajectories.keys()):
            if track_id not in active_track_ids:
                # Vehicle is no longer being tracked, check for violations
                check_violations(vehicle_trajectories[track_id], scaled_zones, track_id)
                # Remove the vehicle's trajectory from the dictionary
                del vehicle_trajectories[track_id]

        # Mirror the frame horizontally
        mirrored_frame = cv2.flip(frame, 1)

        # Adjust bounding box and ID positions for the mirrored frame
        for track in tracks:
            x1, y1, x2, y2, track_id = track

            # Ensure the coordinates are valid integers
            try:
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            except (ValueError, TypeError):
                continue

            # Calculate mirrored positions
            mirrored_x1 = frame.shape[1] - x2  # Flip x-coordinates
            mirrored_x2 = frame.shape[1] - x1
            mirrored_y1 = y1
            mirrored_y2 = y2

            # Draw the bounding box on the mirrored frame
            cv2.rectangle(mirrored_frame, (mirrored_x1, mirrored_y1), (mirrored_x2, mirrored_y2), (0, 255, 0), 2)

            # Display the track ID above the bounding box on the mirrored frame
            cv2.putText(mirrored_frame, f'ID: {int(track_id)}', (mirrored_x1, mirrored_y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Encode the frame as JPEG
        ret, buffer = cv2.imencode('.jpg', mirrored_frame)
        if not ret:
            print("Failed to encode frame")
            continue

        frame = buffer.tobytes()

        # Yield the frame in byte format
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()
    video_stream_active = False

@app.route('/')
def index():
    # Render the dashboard template
    return render_template('dashboard.html')

@app.route('/video_feed')
def video_feed():
    # Route to stream the video
    initialize_video_capture()
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/violations')
def violations():
    # Render the violations template with the list of violations
    return render_template('violations.html', violations=violations_list)

@app.route('/define_zones')
def define_zones():
    # Render the define_zones template
    return render_template('define_zone.html')

if __name__ == '__main__':
    # Run the Flask app
    app.run(host='0.0.0.0', port=5001, debug=True)