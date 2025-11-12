import cv2
import numpy as np
from collections import defaultdict
from sort.sort import Sort
from ultralytics import YOLO
from flask import Flask, Response, render_template, jsonify
from datetime import datetime
import json  


app = Flask(__name__)


model = YOLO('best.pt')


video_stream_active = False


def initialize_video_capture():
    global cap, video_stream_active
    if not video_stream_active:
        video_path = 'video_test.mp4'
        cap = cv2.VideoCapture(video_path)
        video_stream_active = True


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


def scale_zones(zones, frame_width, frame_height):
    scaled_zones = {}
    for zone_name, points in zones.items():
        scaled_points = [(int(x * frame_width), int(y * frame_height)) for x, y in points]
        scaled_zones[zone_name] = np.array(scaled_points, dtype=np.int32)
    return scaled_zones


zone_file_path = 'coordinates (2).txt'
zones = parse_zones(zone_file_path)


initialize_video_capture()


frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


scaled_zones = scale_zones(zones, frame_width, frame_height)


with open('traversals.json', 'r') as f:
    valid_traversals = json.load(f)


start_zones = list(valid_traversals.keys())


end_zones = set()
for patterns in valid_traversals.values():
    for pattern in patterns:
        if pattern: 
            end_zones.add(pattern[-1].strip().rstrip(','))


tracker = Sort(min_hits=3, max_age=5, iou_threshold=0.3)

vehicle_trajectories = defaultdict(list)

violations_list = []

vehicle_last_zone = {}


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

    normalized_trajectory = [zone.strip().rstrip(',') for zone in trajectory]

    for start_zone, patterns in valid_traversals.items():

        normalized_start_zone = start_zone.strip().rstrip(',')
        

        if normalized_trajectory[0] == normalized_start_zone:
            for pattern in patterns:

                normalized_pattern = [zone.strip().rstrip(',') for zone in pattern]
                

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

                if not zone_sequence or zone_sequence[-1] != zone_name:
                    zone_sequence.append(zone_name)
                break


    if len(zone_sequence) > 0 and zone_sequence[0] in start_zones:

        if any(zone in end_zones for zone in zone_sequence):

            if not check_valid_traversal(zone_sequence, valid_traversals):

                if track_id not in logged_violations:
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    violation = {
                        'violation_id': len(violations_list) + 1,
                        'vehicle_id': track_id,
                        'timestamp': timestamp,
                        'violation_type': 'invalid_traversal',
                        'zone_sequence': zone_sequence,
                        'full_trajectory': trajectory  
                    }
                    violations_list.append(violation)
                    logged_violations.add(track_id) 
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
            return  

    
    with open("logs.log", "a") as log_file:
        log_file.write(log_entry)

def generate_frames():
    global video_stream_active
    while video_stream_active and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break


        results = model(frame, device='mps')  
        detections = np.empty((0, 5))  

        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu()  
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                conf = box.conf[0].cpu()  

                detections = np.vstack((detections, np.array([x1, y1, x2, y2, conf])))


        tracks = tracker.update(detections)


        active_track_ids = set()


        for track in tracks:
            x1, y1, x2, y2, track_id = track
            active_track_ids.add(track_id)


            try:
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            except (ValueError, TypeError):
                print(f"Invalid bounding box coordinates: {x1}, {y1}, {x2}, {y2}")
                continue


            if x1 < 0 or y1 < 0 or x2 > frame.shape[1] or y2 > frame.shape[0]:
                print(f"Bounding box out of frame bounds: {x1}, {y1}, {x2}, {y2}")
                continue


            centroid = ((x1 + x2) // 2, (y1 + y2) // 2)


            vehicle_trajectories[track_id].append(centroid)


            for zone_name, zone_points in scaled_zones.items():
                if is_within_zone(centroid, zone_points):

                    if track_id not in vehicle_last_zone or vehicle_last_zone[track_id][-1] != zone_name:
                        print(f'Vehicle {track_id} entered {zone_name}')
                        log_vehicle_movement(track_id, zone_name)  
                    break


        for track_id in list(vehicle_trajectories.keys()):
            if track_id not in active_track_ids:

                check_violations(vehicle_trajectories[track_id], scaled_zones, track_id)

                del vehicle_trajectories[track_id]


        mirrored_frame = cv2.flip(frame, 1)


        for track in tracks:
            x1, y1, x2, y2, track_id = track


            try:
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            except (ValueError, TypeError):
                continue


            mirrored_x1 = frame.shape[1] - x2 
            mirrored_x2 = frame.shape[1] - x1
            mirrored_y1 = y1
            mirrored_y2 = y2


            cv2.rectangle(mirrored_frame, (mirrored_x1, mirrored_y1), (mirrored_x2, mirrored_y2), (0, 255, 0), 2)


            cv2.putText(mirrored_frame, f'ID: {int(track_id)}', (mirrored_x1, mirrored_y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


        ret, buffer = cv2.imencode('.jpg', mirrored_frame)
        if not ret:
            print("Failed to encode frame")
            continue

        frame = buffer.tobytes()


        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()
    video_stream_active = False

@app.route('/')
def index():
    return render_template('dashboard.html')

@app.route('/video_feed')
def video_feed():
    initialize_video_capture()
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/violations')
def violations():
    return render_template('violations.html', violations=violations_list)

@app.route('/define_zones')
def define_zones():
    return render_template('define_zone.html')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)