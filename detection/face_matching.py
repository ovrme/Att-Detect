import cv2
import face_recognition
import numpy as np


def detect_and_encode(image_path: str):
    """
    Load an image from disk, detect the first face, and return its encoding.

    Parameters
    ----------
    image_path : str
        Path to the image file.

    Returns
    -------
    numpy.ndarray or None
        128-d face encoding, or None if no face was detected.
    """
    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)
    if encodings:
        return encodings[0]
    return None


def encode_frame_face(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb, number_of_times_to_upsample=1)
    encodings = face_recognition.face_encodings(rgb, known_face_locations=locations)
    if encodings:
        return encodings[0]
    return None


def draw_faces(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb, number_of_times_to_upsample=1)
    annotated = frame.copy()
    for top, right, bottom, left in locations:
        cv2.rectangle(annotated, (left, top), (right, bottom), (0, 0, 255), 3)
    return annotated, len(locations) > 0


def match_face(encoding, database: dict, tolerance: float = 0.65):
    """
    Find the best match for *encoding* in *database*.

    Parameters
    ----------
    encoding : numpy.ndarray
        Face encoding to search for.
    database : dict
        {name: encoding} mapping of known faces.
    tolerance : float
        Lower = stricter matching (default 0.55).

    Returns
    -------
    str or None
        Name of the best match, or None if no match found.
    """
    if not database:
        return None

    known_names     = list(database.keys())
    known_encodings = [np.array(enc) for enc in database.values()]

    matches   = face_recognition.compare_faces(known_encodings, encoding, tolerance=tolerance)
    distances = face_recognition.face_distance(known_encodings, encoding)

    if True in matches:
        best_index = int(np.argmin(distances))
        if matches[best_index]:
            return known_names[best_index]
    return None