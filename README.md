# Tracking Vision

A Flask web application for tracking and monitoring people using computer vision technology.

## Features

- Real-time people counting and tracking
- Event logging with timestamps
- Google Drive integration for image storage
- Web interface for monitoring and visualization
- Support for multiple rooms/zones

## Project Structure

```
tracking_vision/
├── app.py                 # Main Flask application
├── linezone.py           # Line zone detection logic
├── test.py               # Testing utilities
├── templates/
│   └── index.html        # Web interface template
├── static/
│   └── captures/         # Captured images
├── dataset/
│   ├── employee/         # Employee training images
│   └── people/           # People detection dataset
└── venv/                 # Virtual environment
```

## Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd tracking_vision
```

2. Create and activate virtual environment:
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install flask requests
```

4. Run the application:
```bash
python app.py
```

5. Open your browser and go to `http://localhost:5000`

## API Endpoints

- `GET /` - Main dashboard
- `GET /api/get_events` - Get event logs
- `GET /api/get_people_count` - Get people count by room
- `GET /image_proxy/<file_id>` - Proxy images from Google Drive

## Configuration

The application uses Google Apps Script API for data storage. Update the `APPS_SCRIPT_URL` in `app.py` with your own Google Apps Script deployment URL.

## Requirements

- Python 3.7+
- Flask
- Requests
- Computer vision libraries (OpenCV, YOLO, etc.)

## License

This project is for educational and research purposes.
