"""
Line Drawer Helper: เครื่องมือช่วยเลือกจุดและวาดเส้นบนวิดีโอด้วย OpenCV
"""
import cv2
try:
    import screeninfo
except ImportError:
    print("[ERROR] ไม่พบไลบรารี 'screeninfo' กรุณาติดตั้งด้วยคำสั่ง: pip install screeninfo")
    exit(1)
from datetime import datetime
import os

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
        raise ValueError(f"ไม่สามารถเปิดไฟล์วิดีโอได้: {video_path}")
    return cap

def main():
    video_path = "20250613125550438.mp4"  # เปลี่ยน path ตามไฟล์วิดีโอที่ต้องการ
    cap = setup_video(video_path)
    screen_width, screen_height = get_screen_resolution()
    cv2.namedWindow("Line Drawer Helper", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Line Drawer Helper", screen_width, screen_height)
    clicked_points = []

    def mouse_event(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"คลิกตำแหน่ง X = {x}, Y = {y}")
            clicked_points.append((x, y))

    cv2.setMouseCallback("Line Drawer Helper", mouse_event)

    print("\n--- Line Drawer Helper ---")
    print("คลิกซ้ายบนวิดีโอเพื่อดูพิกัด X, Y")
    print("กด 's' เพื่อข้ามเฟรมไปข้างหน้า 1 วินาที (หากวิดีโอรองรับ)")
    print("กด 'r' เพื่อรีเซ็ตจุดที่คลิก")
    print("กด 'q' เพื่อออก")
    print("--------------------------\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("วิดีโอจบแล้ว หรือไม่สามารถอ่านเฟรมได้!")
                break
            display_frame = frame.copy()
            # วาดจุดและเส้น
            if len(clicked_points) > 0:
                for i, (x, y) in enumerate(clicked_points):
                    cv2.circle(display_frame, (x, y), 5, (0, 255, 255), -1)
                    cv2.putText(display_frame, f"P{i+1}: ({x},{y})", (x + 10, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                if len(clicked_points) >= 2:
                    p1 = clicked_points[-2]
                    p2 = clicked_points[-1]
                    cv2.line(display_frame, p1, p2, (0, 0, 255), 2)
                    cv2.putText(display_frame, "Current Line", (p1[0], p1[1] - 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
            cv2.imshow("Line Drawer Helper", display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                current_pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps > 0:
                    new_pos_ms = current_pos_ms + 1000
                    cap.set(cv2.CAP_PROP_POS_MSEC, new_pos_ms)
                    print(f"ข้ามไปที่ {new_pos_ms/1000:.1f} วินาที")
                else:
                    print("ไม่สามารถข้ามเฟรมได้ (FPS ไม่พร้อมใช้งาน)")
            elif key == ord('r'):
                clicked_points.clear()
                print("รีเซ็ตจุดที่คลิกแล้ว")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\n--- สิ้นสุดการทำงาน ---")
        if len(clicked_points) >= 2:
            print("\nจุดที่คลิกทั้งหมด:")
            for i, p in enumerate(clicked_points):
                print(f"จุดที่ {i+1}: ({p[0]}, {p[1]})")
            print("\nคุณสามารถนำค่าพิกัดเหล่านี้ไปใช้ใน self.lines ได้")
        else:
            print("ไม่ได้คลิกจุดเพียงพอที่จะสร้างเส้น")

if __name__ == "__main__":
    # วิธีรัน: python linezone.py
    main()