import streamlit as st
import cv2
import numpy as np
from PIL import Image

# ---------- Page Config ----------
st.set_page_config(page_title="Face Detection App", page_icon="🙂", layout="centered")

# ---------- Load DNN Face Detector ----------
@st.cache_resource
def load_face_detector():
    prototxt_path = "face-detecter/deploy.prototxt"
    weights_path = "face-detecter/res10_300x300_ssd_iter_140000.caffemodel"
    return cv2.dnn.readNetFromCaffe(prototxt_path, weights_path)

face_net = load_face_detector()


def _run_dnn_on_tile(tile_bgr, conf_thresh):
    """Runs the DNN model on a single tile and returns raw boxes (local coords)."""
    th, tw = tile_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(
        tile_bgr, scalefactor=1.0, size=(300, 300),
        mean=(104.0, 177.0, 123.0)
    )
    face_net.setInput(blob)
    detections = face_net.forward()

    boxes = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_thresh:
            box = detections[0, 0, i, 3:7] * np.array([tw, th, tw, th])
            x1, y1, x2, y2 = box.astype("int")
            boxes.append([x1, y1, x2, y2, float(confidence)])
    return boxes


def detect_faces(image_bgr, confidence_threshold=0.5):
    """
    Detects faces using a COMBINED strategy: one full-image pass plus a
    tiled sliding-window pass, then merges results with NMS.

    Why combine two passes? Each one alone fails on a different case:

    - A single full-image pass works great for normal photos (1-5 people,
      faces reasonably large in frame) but fails on crowd photos or small
      images with many people, because the model always resizes the whole
      image down to 300x300 — shrinking each small face until there's not
      enough detail left to recognize.

    - Tiling alone (slicing the image into small windows) fixes that, but
      breaks the OPPOSITE case: a single large face that fills most of the
      frame gets sliced into pieces (forehead in one tile, eyes in another,
      chin in another), producing multiple fragmented boxes for one face.

    Running both and merging with NMS gets the best of both: large faces
    are caught cleanly by the full-image pass, small/many faces are caught
    by the tiled pass, and overlapping/duplicate/fragmented boxes are
    merged into one box per real face.
    """
    img_h, img_w = image_bgr.shape[:2]
    all_boxes = []

    # PASS 1: full image — catches large faces filling most of the frame
    all_boxes += _run_dnn_on_tile(image_bgr, confidence_threshold)

    # PASS 2: tiled — catches small faces that would otherwise be lost
    # when the whole image gets squeezed down to 300x300
    tile_size = 180
    overlap = 60
    step = tile_size - overlap

    for y in range(0, img_h, step):
        for x in range(0, img_w, step):
            x2, y2 = min(x + tile_size, img_w), min(y + tile_size, img_h)
            tile = image_bgr[y:y2, x:x2]
            if tile.shape[0] < 30 or tile.shape[1] < 30:
                continue
            local_boxes = _run_dnn_on_tile(tile, confidence_threshold)
            # Shift local tile coordinates back into full-image coordinates
            for (lx1, ly1, lx2, ly2, conf) in local_boxes:
                all_boxes.append([x + lx1, y + ly1, x + lx2, y + ly2, conf])

    # Merge everything with NMS. A lower IoU threshold (0.2 instead of the
    # usual 0.3-0.4) merges partially-overlapping fragments of the same
    # large face more aggressively, while still keeping genuinely separate
    # nearby faces as distinct detections (verified by testing).
    face_count = 0
    if all_boxes:
        boxes_arr = np.array([b[:4] for b in all_boxes])
        scores_arr = np.array([b[4] for b in all_boxes])

        # cv2.dnn.NMSBoxes expects (x, y, w, h) format, not (x1, y1, x2, y2)
        nms_boxes = [[x1, y1, x2 - x1, y2 - y1] for (x1, y1, x2, y2) in boxes_arr]
        indices = cv2.dnn.NMSBoxes(nms_boxes, scores_arr.tolist(), confidence_threshold, 0.2)

        if len(indices) > 0:
            for idx in np.array(indices).flatten():
                x1, y1, x2, y2 = boxes_arr[idx]
                conf = scores_arr[idx]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(img_w - 1, x2), min(img_h - 1, y2)

                cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{conf * 100:.0f}%"
                cv2.putText(image_bgr, label, (x1, max(0, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                face_count += 1

    return image_bgr, face_count


# ---------- App UI ----------
st.title("🙂 Face Detection App")
st.write("Detect faces from an **uploaded image** or your **webcam** using a deep learning model (OpenCV DNN — ResNet-SSD).")

confidence_threshold = st.slider(
    "Detection confidence threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05,
    help="Lower = detects more faces but may include false positives. Higher = stricter, may miss some faces."
)

tab1, tab2 = st.tabs(["📁 Upload Image", "📷 Webcam"])

# ---------- TAB 1: Image Upload ----------
with tab1:
    st.subheader("Upload an Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "webp", "bmp"])

    if uploaded_file is not None:
        # Convert uploaded file to OpenCV format
        image = Image.open(uploaded_file).convert("RGB")
        image_np = np.array(image)
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

        with st.spinner("Scanning image for faces..."):
            processed_bgr, face_count = detect_faces(image_bgr, confidence_threshold)
        processed_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)

        st.image(processed_rgb, caption=f"Detected {face_count} face(s)", use_container_width=True)

        if face_count == 0:
            st.warning("No faces detected. Try lowering the confidence threshold or use a clearer photo.")
        else:
            st.success(f"✅ Found {face_count} face(s)!")

# ---------- TAB 2: Webcam ----------
with tab2:
    st.subheader("Use Your Webcam")
    st.info("Click below to take a photo using your webcam.")

    camera_image = st.camera_input("Take a picture")

    if camera_image is not None:
        image = Image.open(camera_image).convert("RGB")
        image_np = np.array(image)
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

        with st.spinner("Scanning image for faces..."):
            processed_bgr, face_count = detect_faces(image_bgr, confidence_threshold)
        processed_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)

        st.image(processed_rgb, caption=f"Detected {face_count} face(s)", use_container_width=True)

        if face_count == 0:
            st.warning("No faces detected. Try lowering the confidence threshold, better lighting, or face the camera directly.")
        else:
            st.success(f"✅ Found {face_count} face(s)!")

# ---------- Footer ----------
st.markdown("---")
st.caption("Built with OpenCV DNN (ResNet-SSD) • SAM AI Technologies Internship ")