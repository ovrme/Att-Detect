import base64
import csv
import io
import os
import threading
from datetime import datetime
from functools import wraps

import cv2
import face_recognition          # ← required for api_detect + gen_frames
import numpy as np               # ← required for api_detect
import firebase_admin
from firebase_admin import credentials, db
from flask import (
    Flask, Response, flash, jsonify, redirect, render_template,
    request, session, url_for, make_response
)
from werkzeug.security import check_password_hash

from detection.face_matching import detect_and_encode, encode_frame_face, draw_faces, match_face
from utils.configuration import load_yaml

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
config = load_yaml("configs/database.yaml")

TEACHER_PASSWORD_HASH = config["teacher"]["password_hash"]

app = Flask(__name__, template_folder="template")
app.secret_key = config["app"]["secret_key"]

UPLOAD_FOLDER = "static/images"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("static/recognized", exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif"}

# ---------------------------------------------------------------------------
# Firebase
# ---------------------------------------------------------------------------
cred = credentials.Certificate(config["firebase"]["pathToServiceAccount"])
firebase_admin.initialize_app(cred, {"databaseURL": config["firebase"]["databaseURL"]})

# ---------------------------------------------------------------------------
# Thread-safe video capture with real-time face detection overlay
# ---------------------------------------------------------------------------
class VideoCamera:
    def __init__(self):
        self._cap  = None
        self._lock = threading.Lock()

    def _open(self):
        if self._cap is None or not self._cap.isOpened():
            self._cap = cv2.VideoCapture(0)

    def read(self):
        with self._lock:
            self._open()
            return self._cap.read()

    def release(self):
        with self._lock:
            if self._cap and self._cap.isOpened():
                self._cap.release()
                self._cap = None

    def gen_frames(self):
        """Stream raw frames — face boxes are drawn client-side via /api/detect."""
        self._open()
        while True:
            with self._lock:
                success, frame = self._cap.read()
            if not success:
                break
            ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")


camera   = VideoCamera()
scanning = False  # pauses /api/detect during attendance scan

# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("teacher_logged_in"):
            flash("Please log in first.")
            return redirect(url_for("teacher_login"))
        return f(*args, **kwargs)
    return decorated

_detect_lock = threading.Lock()  # only one face_recognition call at a time

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def get_all_students():
    data = db.reference("Students").get()
    if not data:
        return {}
    if isinstance(data, list):
        return {str(i): v for i, v in enumerate(data) if v is not None}
    return data

def get_student_count():
    return len(get_all_students())

def load_face_database():
    students = get_all_students()
    result = {}
    for v in students.values():
        if v and isinstance(v, dict) and "name" in v and "embeddings" in v:
            result[v["name"]] = v["embeddings"]
    return result

def check_existing_face(image_path: str):
    """
    Check if the face in image_path already exists in the database.
    Uses _detect_lock so it never runs concurrently with /api/detect.
    """
    if not _detect_lock.acquire(blocking=True, timeout=6):
        return None  # couldn't get lock — skip check, let registration proceed
    try:
        encoding = detect_and_encode(image_path)
        if encoding is None:
            return None
        database = load_face_database()
        if not database:
            return None
        matched_name = match_face(encoding, database, tolerance=0.55)
        if not matched_name:
            return None
        students = get_all_students()
        for sid, info in students.items():
            if info and info.get("name") == matched_name:
                info_with_id = dict(info)
                info_with_id["id"] = sid
                return info_with_id
    except Exception:
        pass
    finally:
        _detect_lock.release()
    return None

def save_image(file_or_frame, student_id):
    filename  = f"{student_id}.png"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if hasattr(file_or_frame, "save"):
        file_or_frame.save(save_path)
    else:
        cv2.imwrite(save_path, file_or_frame)
    return filename

def process_frame(frame):
    """Returns (match_name, message, img_filename)"""
    annotated, face_found = draw_faces(frame)

    ts       = datetime.now().strftime("%Y%m%d%H%M%S%f")
    img_name = f"recognized_{ts}.png"
    cv2.imwrite(f"static/recognized/{img_name}", annotated)

    files = sorted(
        [f for f in os.listdir("static/recognized") if f.startswith("recognized_")],
        reverse=True
    )
    for old in files[10:]:
        try: os.remove(f"static/recognized/{old}")
        except: pass

    if not face_found:
        return None, "No face detected in frame", img_name

    encoding = encode_frame_face(frame)
    if encoding is None:
        return None, "Could not encode face", img_name

    match = match_face(encoding, load_face_database())
    if match:
        return match, f"Match found: {match}", img_name
    return None, "No match found — please register first", img_name

# ---------------------------------------------------------------------------
# Routes — General
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/video_feed")
def video_feed():
    return Response(camera.gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

# ---------------------------------------------------------------------------
# Route — Real-time face detection for canvas overlay
# ---------------------------------------------------------------------------
@app.route("/api/detect", methods=["POST"])
def api_detect():
    """
    Canvas face detection. Skips if scanning or another detection is running.
    Server-side lock prevents concurrent face_recognition calls crashing the server.
    """
    if scanning:
        return jsonify({"faces": []})

    # Skip if already processing — don't queue up calls
    if not _detect_lock.acquire(blocking=False):
        return jsonify({"faces": [], "busy": True})

    try:
        data      = request.get_json(silent=True) or {}
        frame_b64 = data.get("frame", "")
        if not frame_b64:
            return jsonify({"faces": []})

        if "," in frame_b64:
            frame_b64 = frame_b64.split(",", 1)[1]

        img_bytes = base64.b64decode(frame_b64)
        nparr     = np.frombuffer(img_bytes, np.uint8)
        img_bgr   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img_bgr is None:
            return jsonify({"faces": []})

        # Resize to max 480px wide for speed
        h, w = img_bgr.shape[:2]
        if w > 480:
            scale   = 480 / w
            img_bgr = cv2.resize(img_bgr, (480, int(h * scale)))

        rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb, number_of_times_to_upsample=0, model="hog")

        # Scale coords back if we resized
        if w > 480:
            inv = w / 480
            locs = [(int(t*inv), int(r*inv), int(b*inv), int(l*inv)) for t, r, b, l in locs]

        faces = [{"x": l, "y": t, "w": r - l, "h": b - t} for t, r, b, l in locs]
        return jsonify({"faces": faces})

    except Exception as e:
        return jsonify({"faces": [], "error": str(e)})
    finally:
        _detect_lock.release()

# ---------------------------------------------------------------------------
# Routes — Registration
# ---------------------------------------------------------------------------
@app.route("/add_info")
def add_info():
    return render_template("add_info.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return "No file uploaded", 400
    file = request.files["file"]
    if file.filename == "" or not allowed_file(file.filename):
        return render_template("error.html", message="Invalid file type. Please upload a PNG, JPG or GIF."), 400

    student_id = get_student_count() + 1
    filename   = save_image(file, student_id)
    filepath   = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    try:
        existing = check_existing_face(filepath)
        if existing:
            os.remove(filepath)
            return render_template("already_registered.html", student=existing)
    except Exception:
        pass  # if check fails, just proceed to registration

    session["pending_filename"] = filename
    return redirect(url_for("add_info"))


@app.route("/capture", methods=["POST"])
def capture():
    for _ in range(5): camera.read()
    ret, frame = camera.read()
    if not ret:
        return render_template("error.html", message="Could not access camera."), 500

    student_id = get_student_count() + 1
    filename   = save_image(frame, student_id)
    filepath   = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    try:
        existing = check_existing_face(filepath)
        if existing:
            os.remove(filepath)
            return render_template("already_registered.html", student=existing)
    except Exception:
        pass  # if check fails, just proceed to registration

    session["pending_filename"] = filename
    return redirect(url_for("add_info"))

@app.route("/submit_info", methods=["POST"])
def submit_info():
    filename = session.get("pending_filename")
    if not filename:
        return render_template("error.html", message="No image captured. Please go back and try again."), 400

    name      = request.form.get("name", "").strip()
    email     = request.form.get("email", "").strip()
    user_type = request.form.get("userType")
    classes   = request.form.getlist("classes")
    password  = request.form.get("password")

    if not all([name, email, user_type, classes, password]):
        return render_template("error.html", message="All fields are required."), 400

    student_id, _ = os.path.splitext(filename)
    file_path     = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    img = cv2.imread(file_path)
    if img is None:
        return render_template("error.html", message="Could not read the captured image."), 500

    encoding = detect_and_encode(file_path)
    if encoding is None:
        return render_template("error.html",
            message="No face detected in the image. Please try again with better lighting."), 400

    db.reference("Students").child(student_id).set({
        "name":          name,
        "email":         email,
        "userType":      user_type,
        "classes":       {cls: 0 for cls in classes},
        "password":      password,
        "embeddings":    encoding.tolist(),
        "registered_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

    session.pop("pending_filename", None)
    return render_template("success.html",
        title="Registration Complete!",
        message=f"Welcome, {name}! You are now registered in the system.",
        image_file=filename,
        image_folder="images",
        back_url="/",
        back_label="Go to Home"
    )

# ---------------------------------------------------------------------------
# Routes — Attendance
# ---------------------------------------------------------------------------
@app.route("/recognize", methods=["POST"])
def recognize():
    global scanning
    scanning = True
    try:
        for _ in range(3): camera.read()

        match_name, message, img_name = None, "No face detected in frame", ""
        for _ in range(3):
            ret, frame = camera.read()
            if not ret: continue
            match_name, message, img_name = process_frame(frame)
            if match_name or "No face" not in message:
                break
    finally:
        scanning = False

    if not match_name:
        return render_template("result.html",
            success=False, title="Face Not Recognised",
            message=message, img_name=img_name,
            student_name=None, selected_class=None
        )

    students     = get_all_students()
    student_info = None
    student_id   = None
    for sid, info in students.items():
        if info and info.get("name") == match_name:
            student_info = info
            student_id   = sid
            break

    if not student_info:
        return render_template("result.html",
            success=False, title="Student Not Found",
            message="Face recognised but no record found. Please register first.",
            img_name=img_name, student_name=match_name, selected_class=None
        )

    session["last_match"]         = match_name
    session["last_image"]         = img_name
    session["last_student_id"]    = student_id
    session["last_student_name"]  = student_info.get("name", "")
    session["last_student_email"] = student_info.get("email", "")
    session["last_student_type"]  = student_info.get("userType", "")
    session["last_enrolled"]      = student_info.get("classes", {})
    session["last_student_photo"] = f"{student_id}.png"
    return redirect(url_for("select_class"))


@app.route("/select_class", methods=["GET", "POST"])
def select_class():
    if request.method == "GET":
        match_name = session.get("last_match")
        student_id = session.get("last_student_id")
        img_name   = session.get("last_image", "")
        enrolled   = session.get("last_enrolled", {})

        if not match_name or not student_id:
            return redirect(url_for("home"))

        student = {
            "name":     session.get("last_student_name", ""),
            "email":    session.get("last_student_email", ""),
            "userType": session.get("last_student_type", ""),
        }
        return render_template("select_class.html",
            student=student, student_id=student_id,
            enrolled_classes=enrolled, img_name=img_name,
            student_photo=session.get("last_student_photo", ""),
        )

    selected_class = request.form.get("classes")
    match_name     = session.get("last_match")
    img_name       = session.get("last_image", "")
    student_id     = session.get("last_student_id")

    for key in ["last_match", "last_image", "last_student_id", "last_student_name",
                "last_student_email", "last_student_type", "last_enrolled", "last_student_photo"]:
        session.pop(key, None)

    if not match_name or not student_id:
        return render_template("result.html",
            success=False, title="Session Expired",
            message="Please scan your face again.",
            img_name=img_name, student_name=None, selected_class=None
        )

    info    = db.reference(f"Students/{student_id}").get()
    classes = info.get("classes", {}) if info else {}

    if selected_class in classes:
        new_count = int(classes.get(selected_class, 0)) + 1
        now       = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        db.reference(f"Students/{student_id}/classes/{selected_class}").set(new_count)
        db.reference(f"Students/{student_id}/last_attendance").set(now)
        db.reference(f"Students/{student_id}/attendance_log").push({
            "class": selected_class, "timestamp": now
        })
        return render_template("result.html",
            success=True, title="Attendance Recorded!",
            message=f"Your attendance for {selected_class} has been recorded.",
            img_name=img_name, student_name=match_name,
            selected_class=selected_class, count=new_count
        )

    return render_template("result.html",
        success=False, title="Not Enrolled",
        message=f"You are not enrolled in {selected_class}.",
        img_name=img_name, student_name=match_name, selected_class=selected_class
    )

# ---------------------------------------------------------------------------
# Routes — Enroll in new class
# ---------------------------------------------------------------------------
@app.route("/enroll", methods=["GET", "POST"])
def enroll():
    if request.method == "POST":
        action = request.form.get("action")

        if action == "login":
            email    = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            students = get_all_students()
            for sid, info in students.items():
                if info and info.get("email", "").lower() == email:
                    if info.get("password") == password:
                        session["enroll_student_id"]   = sid
                        session["enroll_student_name"] = info.get("name")
                        current_classes = list(info.get("classes", {}).keys())
                        return render_template("enroll.html",
                            step="select", student=info,
                            student_id=sid, current_classes=current_classes,
                        )
            return render_template("enroll.html",
                step="login", error="Email or password incorrect. Please try again."
            )

        if action == "enroll":
            sid     = session.get("enroll_student_id")
            new_cls = request.form.getlist("new_classes")
            if not sid or not new_cls:
                return redirect(url_for("enroll"))
            info     = db.reference(f"Students/{sid}").get()
            existing = info.get("classes", {}) if info else {}
            for cls in new_cls:
                if cls not in existing:
                    existing[cls] = 0
            db.reference(f"Students/{sid}/classes").set(existing)
            session.pop("enroll_student_id", None)
            session.pop("enroll_student_name", None)
            return render_template("success.html",
                title="Classes Updated!",
                message=f"You are now enrolled in {', '.join(new_cls)}.",
                image_file=None, image_folder=None,
                back_url="/", back_label="Go to Home"
            )

    return render_template("enroll.html", step="login", error=None)

# ---------------------------------------------------------------------------
# Routes — Teacher dashboard
# ---------------------------------------------------------------------------
@app.route("/teacher_login", methods=["GET", "POST"])   # ← was missing decorator
def teacher_login():
    if request.method == "POST":
        if check_password_hash(TEACHER_PASSWORD_HASH, request.form.get("password", "")):
            session["teacher_logged_in"] = True
            return redirect(url_for("attendance"))
        flash("Incorrect password.")
    return render_template("teacher_login.html")

@app.route("/logout")
def logout():
    session.pop("teacher_logged_in", None)
    return redirect(url_for("home"))

@app.route("/attendance")
@login_required
def attendance():
    filter_class = request.args.get("class", "all")
    students     = get_all_students()

    all_classes = set()
    for info in students.values():
        if info and "classes" in info:
            all_classes.update(info["classes"].keys())

    student_list = []
    for sid, info in students.items():
        if not info: continue
        classes  = info.get("classes", {})
        total    = sum(classes.values())
        enrolled = len(classes)
        avg      = round(total / enrolled, 1) if enrolled else 0

        if filter_class != "all" and filter_class not in classes:
            continue

        student_list.append({
            "id":              sid,
            "name":            info.get("name", ""),
            "email":           info.get("email", ""),
            "userType":        info.get("userType", ""),
            "classes":         classes,
            "total":           total,
            "avg":             avg,
            "registered_at":   info.get("registered_at", "—"),
            "last_attendance": info.get("last_attendance", "Never"),
        })

    student_list.sort(key=lambda x: x["name"])

    return render_template("attendance.html",
        students=student_list,
        all_classes=sorted(all_classes),
        filter_class=filter_class,
        total_students=len(student_list),
    )

@app.route("/attendance/export")
@login_required
def export_csv():
    students = get_all_students()
    output   = io.StringIO()
    writer   = csv.writer(output)
    writer.writerow(["ID", "Name", "Email", "Type", "Registered At", "Last Attendance", "Class", "Count"])
    for sid, info in students.items():
        if not info: continue
        for cls, count in info.get("classes", {}).items():
            writer.writerow([sid, info.get("name",""), info.get("email",""),
                             info.get("userType",""), info.get("registered_at",""),
                             info.get("last_attendance",""), cls, count])
    response = make_response(output.getvalue())
    response.headers["Content-Disposition"] = f"attachment; filename=attendance_{datetime.now().strftime('%Y%m%d')}.csv"
    response.headers["Content-type"] = "text/csv"
    return response

@app.route("/attendance/export/credentials")
@login_required
def export_credentials():
    """Export student email + password list — teacher only."""
    students = get_all_students()
    output   = io.StringIO()
    writer   = csv.writer(output)
    writer.writerow(["ID", "Name", "Email", "Password", "User Type", "Registered At"])
    for sid, info in students.items():
        if not info: continue
        writer.writerow([
            sid,
            info.get("name", ""),
            info.get("email", ""),
            info.get("password", ""),
            info.get("userType", ""),
            info.get("registered_at", ""),
        ])
    response = make_response(output.getvalue())
    response.headers["Content-Disposition"] = f"attachment; filename=credentials_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    response.headers["Content-type"] = "text/csv"
    return response

@app.route("/attendance/reset/<student_id>/<class_name>", methods=["POST"])
@login_required
def reset_attendance(student_id, class_name):
    db.reference(f"Students/{student_id}/classes/{class_name}").set(0)
    flash(f"Attendance reset for {class_name}.")
    return redirect(url_for("attendance"))

@app.route("/student/delete/<student_id>", methods=["POST"])
@login_required
def delete_student(student_id):
    db.reference(f"Students/{student_id}").delete()
    flash("Student deleted.")
    return redirect(url_for("attendance"))

@app.route("/student/<student_id>")
@login_required
def student_detail(student_id):
    info = db.reference(f"Students/{student_id}").get()
    if not info:
        return redirect(url_for("attendance"))

    log_raw = db.reference(f"Students/{student_id}/attendance_log").get()
    log = []
    if log_raw:
        for entry in log_raw.values():
            log.append(entry)
        log.sort(key=lambda x: x.get("timestamp", ""), reverse=True)

    classes = info.get("classes", {})
    total   = sum(classes.values())

    return render_template("student_detail.html",
        student=info, student_id=student_id,
        classes=classes, total=total, log=log[:50],
    )

if __name__ == "__main__":
    app.run(debug=True)