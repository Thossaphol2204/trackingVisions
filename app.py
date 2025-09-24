"""
Flask Web App สำหรับแสดงผลข้อมูลและภาพจาก Google Drive ผ่าน Google Apps Script API
"""
from flask import Flask, jsonify, render_template, Response
import requests
import re

app = Flask(__name__)

# URL ของ Google Apps Script API
APPS_SCRIPT_URL = (
    "https://script.google.com/macros/s/AKfycbz7nJ6Q8rY6-rE6Yh4itvJNEj47dmJsaaPPLNhGFRB9kKuuBwFhqsiYhUAx6_6sdJem/exec"
)

def extract_drive_file_id(url):
    """Extract Google Drive file ID from URL."""
    match = re.search(r'id=([a-zA-Z0-9_-]+)', url)
    if match:
        return match.group(1)
    match2 = re.search(r'/d/([a-zA-Z0-9_-]+)', url)
    if match2:
        return match2.group(1)
    return None

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')

@app.route('/image_proxy/<file_id>')
def image_proxy(file_id):
    """Proxy image from Google Drive by file_id."""
    try:
        drive_url = f"https://drive.google.com/uc?export=view&id={file_id}"
        resp = requests.get(drive_url, stream=True, timeout=10)
        return Response(resp.content, content_type='image/jpeg')
    except Exception as e:
        app.logger.error(f"Image proxy error: {e}")
        return Response("Error loading image", status=500)

@app.route('/api/get_events')
def get_events():
    """Get event logs from Apps Script API."""
    try:
        resp = requests.get(f"{APPS_SCRIPT_URL}?type=access_logs", timeout=10)
        logs = resp.json()
    except Exception as e:
        app.logger.error(f"Error fetching events from Apps Script: {e}")
        logs = []
    logs.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
    events = []
    for i, log in enumerate(logs):
        file_id = extract_drive_file_id(log.get("image_path", ""))
        events.append({
            "id": i + 1,
            "room": log.get("room"),
            "event_type": log.get("event_type"),
            "type": log.get("type", ""),
            "image_path": f"/image_proxy/{file_id}" if file_id else "",
            "timestamp": log.get("timestamp")
        })
    return jsonify(events)

@app.route('/api/get_people_count')
def get_people_count():
    """Get people count from Apps Script API."""
    try:
        resp = requests.get(f"{APPS_SCRIPT_URL}?type=people_count", timeout=10)
        data = resp.json()
    except Exception as e:
        app.logger.error(f"Error fetching people_count from Apps Script: {e}")
        data = []
    result = {}
    for row in data:
        room = row.get("room")
        if room:
            result[room] = {
                "in": int(row.get("in", 0)),
                "out": int(row.get("out", 0)),
                "current": int(row.get("current", 0)),
                "timestamp": row.get("timestamp", "")
            }
    return jsonify(result)

if __name__ == '__main__':
    # วิธีรัน: python app.py
    # เปิดที่ http://localhost:5000
    app.run(debug=True)