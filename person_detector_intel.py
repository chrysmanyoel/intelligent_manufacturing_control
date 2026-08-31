import os
import cv2
import time
import json
import socket
import logging
import requests
import subprocess
from datetime import datetime
from threading import Thread, Lock
from flask import Flask, Response, jsonify, request
from ultralytics import YOLO

# ==============================================================================
# ENVIRONMENT & CONFIGURATION LOADER
# ==============================================================================
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    if os.path.exists(".env"):
        with open(".env", "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())

# ==============================================================================
# LOGGING SETUP
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-7s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger("AI_Vision")

# ==============================================================================
# SYSTEM CONFIGURATION (INTEL OPENVINO OPTIMIZATION & PARAMETERS)
# ==============================================================================
RAW_MODEL = os.getenv("YOLO_MODEL_RAW", "yolo11n.pt")
MODEL_PATH = os.getenv("YOLO_MODEL_DIR", "yolo11n_openvino_model")
CONF_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
FRAME_WIDTH = int(os.getenv("FRAME_WIDTH", "1024"))
SKIP_FRAMES = int(os.getenv("SKIP_FRAMES", "5"))
EVENT_DEBOUNCE_SECONDS = int(os.getenv("EVENT_DEBOUNCE_SECONDS", "3"))

# ==============================================================================
# MES (MANUFACTURING EXECUTION SYSTEM) INTEGRATION ENDPOINTS
# ==============================================================================
# Dikosongkan '' untuk keamanan repository publik (bisa diisi via .env saat deploy)
MES_HOST = os.getenv("MES_HOST", "")
MES_APP_NAME = os.getenv("MES_APP_NAME", "")
MES_API_ENDPOINT = os.getenv("MES_API_ENDPOINT", "")
MES_CONFIG_ENDPOINT = os.getenv("MES_CONFIG_ENDPOINT", "")

# ==============================================================================
# MACHINE & CAMERA SOURCE CONFIGURATION
# ==============================================================================
# Dikosongkan '' untuk keamanan data pabrik & CCTV (bisa diisi via .env saat deploy)
DEFAULT_VIDEO_SOURCE = os.getenv("VIDEO_SOURCE", "")
DEFAULT_KODE_MACHINE = os.getenv("DEFAULT_KODE_MACHINE", "")
DEFAULT_CAMERA_ID = os.getenv("DEFAULT_CAMERA_ID", "")

def parse_video_source(src):
    """Parse video source string, converting numeric strings to integers for local webcams."""
    if isinstance(src, str) and src.isdigit():
        return int(src)
    return src

def fetch_mes_ai_config(target_machine=None):
    """Retrieve runtime machine, camera, and RTSP video source configuration from MES backend."""
    if not MES_CONFIG_ENDPOINT:
        logger.info("ℹ️ MES_CONFIG_ENDPOINT is empty (''). Using local configuration.")
        return DEFAULT_KODE_MACHINE, DEFAULT_CAMERA_ID, DEFAULT_VIDEO_SOURCE, []

    url = MES_CONFIG_ENDPOINT
    if target_machine:
        url += f"?kode_machine={target_machine}"
    
    try:
        logger.info(f"🔍 Querying MES backend configuration: {url}")
        resp = requests.get(url, timeout=3.0)
        if resp.status_code == 200:
            res_json = resp.json()
            if res_json.get("success") and res_json.get("data"):
                cfg = res_json["data"].get("active_config")
                if cfg:
                    km = cfg.get("kode_machine") or DEFAULT_KODE_MACHINE
                    cid = cfg.get("camera_id") or DEFAULT_CAMERA_ID
                    vs = cfg.get("video_source") or DEFAULT_VIDEO_SOURCE
                    logger.info("✅ Successfully synchronized configuration from MES:")
                    logger.info(f"   👉 Machine   : [{km}]")
                    logger.info(f"   👉 Camera ID : [{cid}]")
                    logger.info(f"   👉 Stream URL: [{vs if vs else 'Not Configured'}]")
                    return km, cid, vs, res_json["data"].get("all_configs", [])
    except Exception as e:
        logger.warning(f"⚠️ Failed to fetch configuration from MES ({e}). Falling back to defaults.")
    
    return DEFAULT_KODE_MACHINE, DEFAULT_CAMERA_ID, DEFAULT_VIDEO_SOURCE, []

# Initialize active machine configuration
KODE_MACHINE, CAMERA_ID, VIDEO_SOURCE, ALL_CAMERA_CONFIGS = fetch_mes_ai_config()

# ==============================================================================
# FLASK WEB APPLICATION INITIALIZATION
# ==============================================================================
app = Flask(__name__)

# CORS Middleware
@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization, X-Requested-With'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    return response

# Global Detection State
detection_state = {
    "person_detected": False,
    "current_count": 0,
    "running": True,
    "status": "Initializing...",
    "event_type": "INITIALIZING",
    "event_start_time": None,
    "event_duration_seconds": 0,
    "confidence_avg": 0,
    "kode_machine": KODE_MACHINE,
    "camera_id": CAMERA_ID,
    "video_source": VIDEO_SOURCE,
    "mes_api_endpoint": MES_API_ENDPOINT
}

state_lock = Lock()
current_frame = None

# ==============================================================================
# EVENT MANAGER: DEBOUNCE STATE MACHINE & MES REST API SYNCHRONIZATION
# ==============================================================================
class AIEventManager:
    def __init__(self, kode_machine, camera_id):
        self.kode_machine = kode_machine
        self.camera_id = camera_id
        
        self.current_event_type = None 
        self.active_aievent_id = None  
        self.event_start_time = None   
        
        self.candidate_state = None    
        self.candidate_since = None    
        
        self.confidence_history = []
        self.max_person_count = 0
        self.is_first_sync = True
        self.lock = Lock()

    def set_machine_config(self, kode_machine, camera_id):
        """Dynamically switch monitored machine and camera configuration."""
        with self.lock:
            if self.kode_machine == kode_machine and self.camera_id == camera_id:
                return
            self.kode_machine = kode_machine
            self.camera_id = camera_id
            self.current_event_type = None
            self.active_aievent_id = None
            self.event_start_time = None
            self.candidate_state = None
            self.candidate_since = None
            self.confidence_history = []
            self.max_person_count = 0
            self.is_first_sync = True
            logger.info(f"🔄 EventManager switched to Machine: [{kode_machine}] | Camera: [{camera_id}]")

    def _send_api_request(self, payload):
        """Send REST API payload to MES backend asynchronously in a background thread."""
        if not MES_API_ENDPOINT:
            logger.debug("MES_API_ENDPOINT is not configured (''). Event logging skipped.")
            return

        def _post():
            try:
                resp = requests.post(MES_API_ENDPOINT, json=payload, timeout=3.0)
                if resp.status_code == 200:
                    data = resp.json()
                    if payload.get("action") == "start" and data.get("id_aievent"):
                        self.active_aievent_id = data.get("id_aievent")
                        logger.info(f"📝 Event [{payload.get('event_type')}] recorded in MES #{self.active_aievent_id} (Machine: {payload.get('kode_machine')})")
                else:
                    logger.warning(f"⚠️ MES API HTTP {resp.status_code}: {resp.text[:120]}")
            except Exception as e:
                logger.error(f"❌ Failed to transmit event to MES API ({MES_API_ENDPOINT}): {e}")

        Thread(target=_post, daemon=True).start()

    def update(self, is_person_detected, person_count=0, confidences=[]):
        with self.lock:
            now = datetime.now()
            raw_state = "OPERATOR_PRESENT" if is_person_detected else "OPERATOR_ABSENT"

            if is_person_detected:
                if confidences:
                    self.confidence_history.extend(confidences)
                self.max_person_count = max(self.max_person_count, person_count)

            # Initial State Bootstrapping
            if self.is_first_sync:
                self.current_event_type = raw_state
                self.event_start_time = now
                self.candidate_state = raw_state
                self.candidate_since = now
                self.is_first_sync = False
                
                avg_conf = (sum(self.confidence_history) / len(self.confidence_history)) if self.confidence_history else 0.0
                
                self._send_api_request({
                    "action": "start",
                    "kode_machine": self.kode_machine,
                    "camera_id": self.camera_id,
                    "event_type": self.current_event_type,
                    "start_time": now.strftime("%Y-%m-%d %H:%M:%S"),
                    "person_count": self.max_person_count,
                    "confidence_avg": round(avg_conf * 100, 2)
                })
                return

            # Debounce Logic to prevent rapid flickering
            if raw_state != self.candidate_state:
                self.candidate_state = raw_state
                self.candidate_since = now
            else:
                time_in_candidate = (now - self.candidate_since).total_seconds()
                if time_in_candidate >= EVENT_DEBOUNCE_SECONDS and self.candidate_state != self.current_event_type:
                    duration_seconds = int((now - self.event_start_time).total_seconds())
                    avg_conf = (sum(self.confidence_history) / len(self.confidence_history)) if self.confidence_history else 0.0

                    logger.info(f"🔄 State Transition: [{self.current_event_type}] ➔ [{self.candidate_state}] (Duration: {duration_seconds}s)")

                    # 1. Close the previous active event in MES
                    self._send_api_request({
                        "action": "end",
                        "id_aievent": self.active_aievent_id,
                        "kode_machine": self.kode_machine,
                        "camera_id": self.camera_id,
                        "event_type": self.current_event_type,
                        "start_time": self.event_start_time.strftime("%Y-%m-%d %H:%M:%S"),
                        "end_time": now.strftime("%Y-%m-%d %H:%M:%S"),
                        "duration_seconds": duration_seconds,
                        "person_count": self.max_person_count,
                        "confidence_avg": round(avg_conf * 100, 2)
                    })

                    # 2. Transition state and start a new event in MES
                    self.current_event_type = self.candidate_state
                    self.event_start_time = now
                    self.confidence_history = []
                    self.max_person_count = person_count if is_person_detected else 0

                    self._send_api_request({
                        "action": "start",
                        "kode_machine": self.kode_machine,
                        "camera_id": self.camera_id,
                        "event_type": self.current_event_type,
                        "start_time": now.strftime("%Y-%m-%d %H:%M:%S"),
                        "person_count": self.max_person_count,
                        "confidence_avg": 0.0
                    })

    def get_current_info(self):
        with self.lock:
            now = datetime.now()
            duration = int((now - self.event_start_time).total_seconds()) if self.event_start_time else 0
            avg_conf = (sum(self.confidence_history) / len(self.confidence_history)) if self.confidence_history else 0.0
            return {
                "event_type": self.current_event_type or "UNKNOWN",
                "event_start_time": self.event_start_time.strftime("%Y-%m-%d %H:%M:%S") if self.event_start_time else "-",
                "duration_seconds": duration,
                "confidence_avg": round(avg_conf * 100, 2),
                "max_person_count": self.max_person_count
            }

event_manager = AIEventManager(KODE_MACHINE, CAMERA_ID)

# ==============================================================================
# THREAD-SAFE RTSP / VIDEO STREAM CAPTURE (LOW-LATENCY QUEUE DISCARD)
# ==============================================================================
class VideoCaptureThread:
    def __init__(self, src=""):
        self.src = parse_video_source(src)
        self.lock = Lock()
        self.cap = None
        self.ret = False
        self.latest_frame = None
        self.running = True

        if self.src != "" and self.src is not None:
            self._init_cap()

        self.thread = Thread(target=self._update, daemon=True)
        self.thread.start()

    def _init_cap(self):
        try:
            self.cap = cv2.VideoCapture(self.src)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception as e:
            logger.error(f"Error initializing VideoCapture: {e}")

    def _update(self):
        while self.running:
            with self.lock:
                if self.cap and self.cap.isOpened():
                    self.ret, frame = self.cap.read()
                    if self.ret:
                        self.latest_frame = frame
                else:
                    self.ret = False
            
            if self.ret:
                time.sleep(0.01)  # Prevent 100% CPU core spinning
            else:
                time.sleep(1.0)
                if self.src != "" and self.src is not None:
                    with self.lock:
                        try:
                            if self.cap:
                                self.cap.release()
                            self._init_cap()
                        except Exception:
                            pass

    def read(self):
        with self.lock:
            if self.ret and self.latest_frame is not None:
                return True, self.latest_frame.copy()
            return False, None

    def change_source(self, new_src):
        """Thread-safe dynamic video source switcher without stopping daemon process."""
        parsed_src = parse_video_source(new_src)
        if parsed_src == self.src:
            return
        logger.info(f"🔄 Switching video source to: {parsed_src}")
        with self.lock:
            self.src = parsed_src
            self.ret = False
            try:
                if self.cap:
                    self.cap.release()
                time.sleep(0.2)
                if self.src != "" and self.src is not None:
                    self._init_cap()
            except Exception as e:
                logger.error(f"Failed to connect to new source {parsed_src}: {e}")

    def stop(self):
        self.running = False
        with self.lock:
            if self.cap:
                self.cap.release()

# ==============================================================================
# EDGE AI DETECTION LOOP (OPENVINO ACCELERATED YOLO)
# ==============================================================================
video_stream = None

def person_detection_loop():
    global current_frame, video_stream
    
    if not os.path.exists(MODEL_PATH):
        logger.info(f"Exporting raw model {RAW_MODEL} to OpenVINO format for CPU acceleration...")
        temp_model = YOLO(RAW_MODEL)
        temp_model.export(format="openvino")
        logger.info("OpenVINO export completed!")

    logger.info(f"⚡ Booting YOLO OpenVINO Engine: {MODEL_PATH}")
    logger.info(f"📡 Target MES REST API Endpoint: {MES_API_ENDPOINT if MES_API_ENDPOINT else 'None (Standalone / Empty)'}")
    logger.info(f"🎯 Monitored Machine: [{KODE_MACHINE if KODE_MACHINE else 'None'}] | Camera: [{CAMERA_ID if CAMERA_ID else 'None'}]")

    try:
        model = YOLO(MODEL_PATH, task="detect")
    except Exception as e:
        logger.error(f"Failed to load detection model: {e}")
        return

    video_stream = VideoCaptureThread(VIDEO_SOURCE)
    frame_counter = 0

    logger.info("AI Vision monitoring loop started...")
    while detection_state["running"]:
        ret, frame = video_stream.read()
        if not ret or frame is None:
            time.sleep(0.05)
            continue

        frame_counter += 1
        
        if frame_counter % SKIP_FRAMES == 0:
            h, w = frame.shape[:2]
            target_h = int(h * (FRAME_WIDTH / w))
            img = cv2.resize(frame, (FRAME_WIDTH, target_h))
            
            # Predict YOLO for class 0 (Person)
            results = model.predict(img, classes=[0], conf=CONF_THRESHOLD, verbose=False)
            boxes = results[0].boxes
            person_count = len(boxes)
            is_detected = person_count > 0

            confidences = [float(b.conf[0]) for b in boxes] if is_detected else []

            # Update debounced state & MES event manager
            event_manager.update(is_detected, person_count, confidences)
            ev_info = event_manager.get_current_info()

            # Update global state
            with state_lock:
                detection_state["person_detected"] = is_detected
                detection_state["current_count"] = person_count
                detection_state["status"] = "PERSON DETECTED" if is_detected else "AREA EMPTY"
                detection_state["event_type"] = ev_info["event_type"]
                detection_state["event_start_time"] = ev_info["event_start_time"]
                detection_state["event_duration_seconds"] = ev_info["duration_seconds"]
                detection_state["confidence_avg"] = ev_info["confidence_avg"]
                
                current_frame = results[0].plot()

        time.sleep(0.01)

    video_stream.stop()

# ==============================================================================
# FLASK WEB SERVER (MJPEG STREAM & CONTROL ENDPOINTS)
# ==============================================================================
def generate_frames():
    global current_frame
    while True:
        with state_lock:
            if current_frame is None:
                time.sleep(0.04)
                continue
            ret, buffer = cv2.imencode('.jpg', current_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if not ret:
                continue
            frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.04)

@app.route('/video_feed')
def video_feed():
    """Live MJPEG video stream with bounding boxes."""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    """Current real-time telemetry and state endpoint."""
    with state_lock:
        data = detection_state.copy()
    return jsonify(data)

@app.route('/set_machine', methods=['GET', 'POST'])
def set_machine():
    """Endpoint for runtime camera and machine switching from MES UI."""
    global KODE_MACHINE, CAMERA_ID, VIDEO_SOURCE
    km = request.args.get('kode_machine') or request.form.get('kode_machine')
    if not km:
        return jsonify({"success": False, "message": "Parameter 'kode_machine' is required."}), 400

    if km == KODE_MACHINE:
        return jsonify({
            "success": True,
            "message": f"Already active on machine {km}",
            "config": {
                "kode_machine": KODE_MACHINE,
                "camera_id": CAMERA_ID,
                "video_source": VIDEO_SOURCE
            }
        })

    new_km, new_cid, new_vs, _ = fetch_mes_ai_config(km)
    
    with state_lock:
        KODE_MACHINE = new_km
        CAMERA_ID = new_cid
        VIDEO_SOURCE = new_vs
        detection_state["kode_machine"] = new_km
        detection_state["camera_id"] = new_cid
        detection_state["video_source"] = new_vs

    event_manager.set_machine_config(new_km, new_cid)
    if video_stream:
        video_stream.change_source(new_vs)

    return jsonify({
        "success": True,
        "message": f"Camera stream successfully switched to machine {new_km}",
        "config": {
            "kode_machine": new_km,
            "camera_id": new_cid,
            "video_source": new_vs
        }
    })

# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================
if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "0.0.0.0")
    port = int(os.getenv("FLASK_PORT", "5001"))

    logger.info("=" * 60)
    logger.info("🚀 INTELLIGENT MANUFACTURING CONTROL - AI VISION ENGINE")
    logger.info("=" * 60)
    logger.info(f"Target MES App Name : {MES_APP_NAME if MES_APP_NAME else 'None'}")
    logger.info(f"Target MES Endpoint : {MES_API_ENDPOINT if MES_API_ENDPOINT else 'None (Empty)'}")
    logger.info(f"Active Machine ID   : {KODE_MACHINE if KODE_MACHINE else 'None'}")
    logger.info(f"Active Camera ID    : {CAMERA_ID if CAMERA_ID else 'None'}")
    logger.info(f"Active Video Source : {VIDEO_SOURCE if VIDEO_SOURCE else 'None (Standby)'}")
    logger.info("=" * 60)

    # Launch Background AI Worker Thread
    ai_thread = Thread(target=person_detection_loop, daemon=True)
    ai_thread.start()

    # Launch Flask MJPEG & REST Control Server
    logger.info(f"🌐 Web Server active at http://{host}:{port}")
    app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)