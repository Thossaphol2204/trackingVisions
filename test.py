"""
People Counter Multi-Zone: ตรวจจับและนับจำนวนคนเข้า-ออกแต่ละโซนในวิดีโอด้วย YOLOv8 + MediaPipe + Shirt Classifier

วิธีรัน: python people_counter.py
- กด 'q' เพื่อออก
- คลิกซ้ายบนวิดีโอเพื่อดูพิกัด X, Y
"""

import cv2
import os
import json
import base64
import requests
import numpy as np
from datetime import datetime
try:
    import screeninfo
except ImportError:
    print("[ERROR] ไม่พบไลบรารี 'screeninfo' กรุณาติดตั้งด้วยคำสั่ง: pip install screeninfo")
    exit(1)
try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] ไม่พบไลบรารี 'ultralytics' กรุณาติดตั้งด้วยคำสั่ง: pip install ultralytics")
    exit(1)
try:
    import mediapipe as mp
except ImportError:
    print("[ERROR] ไม่พบไลบรารี 'mediapipe' กรุณาติดตั้งด้วยคำสั่ง: pip install mediapipe")
    exit(1)
from tensorflow.keras.models import load_model

# ---------------------------
# Configuration
# ---------------------------
LOG_JSON_PATH = "access_logs.json"
PEOPLE_COUNT_JSON_PATH = "people_count.json"
SHIRT_MODEL_PATH = "shirt_classifier.h5"
VIDEO_PATH = "20250613125550438.mp4"  # เปลี่ยนเป็น path ของวิดีโอของคุณ

# ---------------------------
# Utility Functions
# ---------------------------
def resize_with_aspect_ratio(image, screen_width, screen_height):
    """Resize image ให้คงอัตราส่วนตามขนาดหน้าจอ"""
    h, w = image.shape[:2]
    scale = min(screen_width / w, screen_height / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image, (new_w, new_h))

def get_screen_resolution():
    """ดึงขนาดหน้าจอหลัก (width, height)"""
    monitor = screeninfo.get_monitors()[0]
    return monitor.width, monitor.height

def setup_video(video_path):
    """เปิดวิดีโอและคืนค่า VideoCapture object"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("ไม่สามารถเปิดไฟล์วิดีโอได้!")
    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"ขนาดวิดีโอต้นฉบับ: {original_width}x{original_height}")
    return cap, original_width, original_height

def load_logs():
    """โหลดประวัติการเข้าออกจากไฟล์"""
    if os.path.exists(LOG_JSON_PATH):
        with open(LOG_JSON_PATH, "r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return []
    return []

def save_logs(logs):
    """บันทึกประวัติการเข้าออก"""
    with open(LOG_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=4, ensure_ascii=False)

def save_people_count_to_appsheet(people_in, people_out, people_current):
    """ส่งข้อมูลจำนวนคนไปยัง Google AppSheet"""
    script_url = "https://script.google.com/macros/s/AKfycbztZw1j7d4jRLVdyTEiMgV40gvPZWlVsDIfTfqkyjth4XM2eGC9CaUdEIl0aWiyQ-ld/exec?type=people_count"
    data = []
    for room in people_in:
        data.append({
            "room": room,
            "in": people_in[room],
            "out": people_out[room],
            "current": people_current[room]
        })
    try:
        requests.post(script_url, json={"people_count": data}, timeout=10)
    except Exception as e:
        print(f"Error sending people_count to Apps Script: {e}")

def load_people_count_from_appsheet():
    """โหลดข้อมูลจำนวนคนจาก Google AppSheet"""
    script_url = "https://script.google.com/macros/s/AKfycbztZw1j7d4jRLVdyTEiMgV40gvPZWlVsDIfTfqkyjth4XM2eGC9CaUdEIl0aWiyQ-ld/exec?type=people_count"
    try:
        resp = requests.get(script_url, timeout=10)
        data = resp.json()
        result = {}
        for row in data:
            room = row.get("room")
            if room:
                result[room] = {
                    "in": int(row.get("in", 0)),
                    "out": int(row.get("out", 0)),
                    "current": int(row.get("current", 0))
                }
        return result
    except Exception as e:
        print(f"Error loading people_count from Apps Script: {e}")
        return {}

# ---------------------------
# Shirt Classifier Functions
# ---------------------------
def load_shirt_classifier(model_path='shirt_classifier.h5'):
    """โหลดโมเดล shirt classifier"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"ไม่พบไฟล์โมเดล: {model_path}")
    return load_model(model_path)

def preprocess_for_shirt_classifier(crop_img):
    """เตรียมภาพสำหรับ shirt classifier"""
    img = cv2.resize(crop_img, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def predict_shirt(crop_img, model, confidence_threshold=0.7):
    """
    ทำนายประเภทเสื้อจากภาพที่ตัดมา
    Args:
        crop_img: ภาพที่ตัดมาจาก bounding box ของคน
        model: โมเดลที่โหลดแล้ว
        confidence_threshold: ค่า threshold สำหรับการยอมรับผลลัพธ์
    Returns:
        tuple: (class_name, confidence)
        - class_name: "Uniform" หรือ "Not Uniform" หรือ "Unknown"
        - confidence: ความน่าจะเป็น (0-1)
    """
    try:
        # Preprocess ภาพ
        img = preprocess_for_shirt_classifier(crop_img)
        
        # ทำนายผล
        pred = model.predict(img, verbose=0)
        confidence = float(np.max(pred))
        class_idx = np.argmax(pred, axis=1)[0]
        
        return ("Uniform", confidence) if class_idx == 1 else ("Not Uniform", confidence)
    
    except Exception as e:
        print(f"Error in shirt prediction: {str(e)}")
        return "Unknown", 0.0

# ---------------------------
# Main People Counter Class
# ---------------------------
class PeopleCounterMultiZone:
    """Class สำหรับตรวจจับและนับจำนวนคนเข้า-ออกแต่ละโซนในวิดีโอ"""
    def __init__(self, original_video_width, original_video_height):
        self.model = YOLO("yolov8n.pt")
        self.original_video_width = original_video_width
        self.original_video_height = original_video_height
        
        # กำหนดเส้นและโซน (แก้ไขค่าพิกัดตามต้องการ)
        self.lines = {
            "Room 1": ((737, 1444), (1045, 1670)),
            "Room 2": ((201, 997), (328, 1107))
        }
        
        self.zones = {
            "Room 1": ((700, 1300), (1200, 1700)),
            "Room 2": ((100, 950), (250, 1100))
        }
        
        # โหลดข้อมูลจาก AppSheet
        saved_counts = load_people_count_from_appsheet()
        self.people_in = {}
        self.people_out = {}
        self.people_current = {}
        
        for room in self.lines:
            self.people_in[room] = saved_counts.get(room, {}).get("in", 0)
            self.people_out[room] = saved_counts.get(room, {}).get("out", 0)
            self.people_current[room] = saved_counts.get(room, {}).get("current", 0)
        
        # ตัวแปรสำหรับ tracking
        self.prev_positions = {}
        self.already_counted = {}
        self.tracked_ids_current_frame = set()
        self.person_current_zone = {}
        
        # กำหนดทิศทาง
        self.room_directions = {
            "Room 1": {"in": "in", "out": "out"},
            "Room 2": {"in": "in", "out": "out"}
        }
        
        # MediaPipe Pose
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        
        # Shirt Classifier
        self.shirt_model = load_shirt_classifier()
        self.shirt_predictions = {}  # เก็บผลการทำนาย shirt สำหรับแต่ละ ID
    
    def _is_inside_zone(self, point, zone):
        """ตรวจสอบว่าจุดอยู่ในโซนหรือไม่"""
        (x, y) = point
        (xmin, ymin), (xmax, ymax) = zone
        return xmin <= x <= xmax and ymin <= y <= ymax
    
    def _scale_coordinates(self, point, frame_width, frame_height):
        """ปรับขนาดพิกัดตามขนาดเฟรมปัจจุบัน"""
        x = int(point[0] * frame_width / self.original_video_width)
        y = int(point[1] * frame_height / self.original_video_height)
        return (x, y)
    
    def _is_crossing_line(self, prev_center, curr_center, line):
        """ตรวจสอบว่าคนกำลังข้ามเส้นหรือไม่"""
        (x1, y1), (x2, y2) = line
        
        def position(p):
            x, y = p
            return (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        
        prev_pos = position(prev_center)
        curr_pos = position(curr_center)
        crossed = prev_pos * curr_pos < 0
        
        if not crossed:
            return False, None
        
        line_vec = (x2 - x1, y2 - y1)
        move_vec = (curr_center[0] - prev_center[0], curr_center[1] - prev_center[1])
        cross = line_vec[0]*move_vec[1] - line_vec[1]*move_vec[0]
        direction = "out" if cross > 0 else "in"
        return True, direction
    
    def extract_foot_point(self, frame, box):
        """หาจุดเท้าจาก pose estimation"""
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cropped = frame[y1:y2, x1:x2]
        
        if cropped.size == 0:
            return (int((x1+x2)/2), y2)
        
        image_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
        results = self.pose.process(image_rgb)
        
        if not results.pose_landmarks:
            return (int((x1+x2)/2), y2)
        
        left_ankle = results.pose_landmarks.landmark[self.mp_pose.PoseLandmark.LEFT_ANKLE]
        right_ankle = results.pose_landmarks.landmark[self.mp_pose.PoseLandmark.RIGHT_ANKLE]
        h, w = cropped.shape[:2]
        
        left_ankle_point = (int(left_ankle.x * w) + x1, int(left_ankle.y * h) + y1)
        right_ankle_point = (int(right_ankle.x * w) + x1, int(right_ankle.y * h) + y1)
        
        return left_ankle_point if left_ankle_point[1] > right_ankle_point[1] else right_ankle_point
    
    def draw_status_panel(self, frame):
        """วาดแผงแสดงสถานะ"""
        panel_start_x = 10
        panel_start_y = 10
        box_width = 250
        box_height = 70
        spacing = 10
        i = 0
        
        for room in self.lines:
            top_left = (panel_start_x, panel_start_y + i * (box_height + spacing))
            bottom_right = (top_left[0] + box_width, top_left[1] + box_height)
            
            overlay = frame.copy()
            cv2.rectangle(overlay, top_left, bottom_right, (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)
            cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)
            
            cv2.putText(frame, f"{room}", (top_left[0] + 10, top_left[1] + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"IN: {self.people_in[room]}", (top_left[0] + 10, top_left[1] + 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.putText(frame, f"OUT: {self.people_out[room]}", (top_left[0] + 130, top_left[1] + 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            cv2.putText(frame, f"Current: {self.people_current[room]}", (top_left[0] + 10, top_left[1] + 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            i += 1
        
        # เพิ่มส่วนแสดงสถิติการทำนายเสื้อ
        uniform_count = sum(1 for p in self.shirt_predictions.values() if p["label"] == "Uniform")
        not_uniform_count = sum(1 for p in self.shirt_predictions.values() if p["label"] == "Not Uniform")
        
        stats_text = f"Uniform: {uniform_count} | Not Uniform: {not_uniform_count}"
        cv2.putText(frame, stats_text, (10, frame.shape[0] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame
    
    def count_people(self, frame):
        """ตรวจจับและนับจำนวนคนในเฟรม"""
        results = self.model.track(frame, classes=[0], persist=True, tracker="bytetrack.yaml")
        annotated_frame = results[0].plot()
        frame_height, frame_width = frame.shape[:2]
        self.tracked_ids_current_frame.clear()
        
        if not hasattr(results[0].boxes, 'id') or results[0].boxes.id is None:
            for room, line in self.lines.items():
                scaled_line = (
                    self._scale_coordinates(line[0], frame_width, frame_height),
                    self._scale_coordinates(line[1], frame_width, frame_height)
                )
                cv2.line(annotated_frame, scaled_line[0], scaled_line[1], (0, 255, 0), 2)
                cv2.putText(annotated_frame, room, (scaled_line[0][0], scaled_line[0][1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            return self.draw_status_panel(annotated_frame)
        
        for box, id in zip(results[0].boxes, results[0].boxes.id):
            person_id = int(id)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop_img = frame[y1:y2, x1:x2]
            
            # ทำนายประเภทเสื้อ
            shirt_label, shirt_confidence = predict_shirt(crop_img, self.shirt_model)
            
            # เก็บผลลัพธ์
            self.shirt_predictions[person_id] = {
                "label": shirt_label,
                "confidence": shirt_confidence,
                "last_update": datetime.now()
            }
            
            # วาดผลลัพธ์บน frame
            label_text = f"{shirt_label} ({shirt_confidence:.2f})"
            color = (0, 255, 255) if shirt_label == "Uniform" else (255, 255, 0)
            cv2.putText(annotated_frame, label_text, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            foot_point = self.extract_foot_point(frame, box)
            self.tracked_ids_current_frame.add(person_id)
            
            # ตรวจสอบโซนปัจจุบัน
            current_zone = None
            for room, zone in self.zones.items():
                scaled_zone = (
                    self._scale_coordinates(zone[0], frame_width, frame_height),
                    self._scale_coordinates(zone[1], frame_width, frame_height)
                )
                if self._is_inside_zone(foot_point, scaled_zone):
                    current_zone = room
                    break
            
            prev_zone = self.person_current_zone.get(person_id, None)
            self.person_current_zone[person_id] = current_zone
            
            # ตรวจสอบการข้ามเส้น
            if person_id in self.prev_positions:
                prev_foot_point = self.prev_positions[person_id]
                
                for room, line in self.lines.items():
                    scaled_line = (
                        self._scale_coordinates(line[0], frame_width, frame_height),
                        self._scale_coordinates(line[1], frame_width, frame_height)
                    )
                    
                    if current_zone != room and prev_zone != room:
                        continue
                    
                    crossed, direction = self._is_crossing_line(prev_foot_point, foot_point, scaled_line)
                    
                    if crossed:
                        event_key = f"{room}_{direction}"
                        
                        if person_id not in self.already_counted:
                            self.already_counted[person_id] = set()
                        
                        if event_key not in self.already_counted[person_id]:
                            print(f"[COUNT] ID {person_id} crossing {room} -> {direction}")
                            
                            if direction == "in":
                                self.people_in[room] += 1
                                self.people_current[room] += 1
                            elif direction == "out":
                                self.people_out[room] += 1
                                self.people_current[room] = max(0, self.people_current[room] - 1)
                            
                            self.save_event(frame, room, direction.upper(), person_id)
                            save_people_count_to_appsheet(self.people_in, self.people_out, self.people_current)
                            self.already_counted[person_id].add(event_key)
            
            self.prev_positions[person_id] = foot_point
        
        # ลบ ID ที่หายไป
        for pid in list(self.prev_positions):
            if pid not in self.tracked_ids_current_frame:
                self.prev_positions.pop(pid, None)
                self.already_counted.pop(pid, None)
                self.person_current_zone.pop(pid, None)
                self.shirt_predictions.pop(pid, None)
        
        # วาดเส้นแบ่งโซน
        for room, line in self.lines.items():
            scaled_line = (
                self._scale_coordinates(line[0], frame_width, frame_height),
                self._scale_coordinates(line[1], frame_width, frame_height)
            )
            cv2.line(annotated_frame, scaled_line[0], scaled_line[1], (0, 255, 0), 2)
            cv2.putText(annotated_frame, room, (scaled_line[0][0], scaled_line[0][1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        
        return self.draw_status_panel(annotated_frame)
    
    def save_event(self, frame, room, event_type, person_id):
        """บันทึกเหตุการณ์เข้าออก"""
        os.makedirs("static/captures", exist_ok=True)
        timestamp = datetime.now()
        timestamp_str = timestamp.strftime("%Y%m%d_%H%M%S")
        image_filename = f"{room}_{event_type}_{person_id}_{timestamp_str}.jpg"
        image_path = f"static/captures/{image_filename}"
        cv2.imwrite(image_path, frame)
        
        with open(image_path, "rb") as img_file:
            b64_string = "data:image/jpeg;base64," + base64.b64encode(img_file.read()).decode()
        
        script_url = "https://script.google.com/macros/s/AKfycbztZw1j7d4jRLVdyTEiMgV40gvPZWlVsDIfTfqkyjth4XM2eGC9CaUdEIl0aWiyQ-ld/exec?type=event_log"
        data = {
            "room": room,
            "event_type": event_type,
            "image_path": "",
            "timestamp": timestamp.isoformat(),
            "image_base64": b64_string,
            "image_filename": image_filename
        }
        
        try:
            requests.post(script_url, json=data, timeout=10)
        except Exception as e:
            print(f"Error sending to Apps Script: {e}")

# ---------------------------
# Main Execution
# ---------------------------
if __name__ == "__main__":
    # ตั้งค่าวิดีโอ
    cap, original_width, original_height = setup_video(VIDEO_PATH)
    counter = PeopleCounterMultiZone(original_width, original_height)
    screen_width, screen_height = get_screen_resolution()
    
    # ตั้งค่าหน้าต่าง
    cv2.namedWindow("People Counter", cv2.WINDOW_NORMAL)
    
    def mouse_event(event, x, y, flags, param):
        """จัดการเหตุการณ์เมาส์"""
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"คลิกตำแหน่ง: X={x}, Y={y}")
    
    cv2.setMouseCallback("People Counter", mouse_event)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("วิดีโอจบแล้ว")
                break
            
            processed = counter.count_people(frame)
            display_frame = resize_with_aspect_ratio(processed, screen_width, screen_height)
            cv2.imshow("People Counter", display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()