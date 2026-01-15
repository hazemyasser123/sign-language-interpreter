import cv2
import numpy as np
from skimage.filters import gaussian


def detect_skin_combined(img, gaussian_sigma=2, ellipse_params=(113, 155, 30, 22, 7.5)):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_float = img_rgb.astype(np.float64) / 255.0
    img_blur = gaussian(img_float, sigma=gaussian_sigma, channel_axis=-1)
    img_ycrcb = cv2.cvtColor((img_blur * 255).astype('uint8'), cv2.COLOR_RGB2YCrCb)
    cr = img_ycrcb[:, :, 1]
    cb = img_ycrcb[:, :, 2]
    
    mu_cb, mu_cr, sigma_cb, sigma_cr, k = ellipse_params
    ellipse_mask = (((cb - mu_cb) / sigma_cb) ** 2 + ((cr - mu_cr) / sigma_cr) ** 2) <= k
    rect_mask = ((cr >= 132) & (cr <= 174) & (cb >= 77) & (cb <= 128))
    mask = ellipse_mask | rect_mask
    
    skin = img.copy()
    skin[~mask] = 0
    return skin, mask


def detect_and_remove_face(frame):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_gray = cv2.equalizeHist(frame_gray)
    faces = face_cascade.detectMultiScale(frame_gray, scaleFactor=1.2, minNeighbors=5)
    
    if len(faces) == 0:
        return None, frame, None
    
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face_top_y = y
    cv2.rectangle(frame, (x + x // 80, y - y // 6), 
                  (x + w + w // 20, y + h + h // 2), (0, 0, 0), -1)
    return (x, y, w, h), frame, face_top_y


def process_frame_pipeline(frame, min_contour_area=3000, max_contour_area=25000, 
                          min_aspect_ratio=0.4, max_aspect_ratio=1.7,
                          min_face_contour_ratio=0.2, max_face_contour_ratio=1.7, 
                          min_distance_below_face=-50):
    processed_frame = frame.copy()
    output_frame = frame.copy()
    
    # Face detection
    faces, processed_frame, face_top_y = detect_and_remove_face(processed_frame)
    face_area = None
    if faces is not None:
        x, y, w, h = faces
        face_area = w * h
    
    # Skin detection
    skin_frame, skin_mask = detect_skin_combined(processed_frame)
    
    # Find contours
    mask_uint8 = (skin_mask.astype(np.uint8)) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours
    filtered_contours = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_contour_area < area < max_contour_area:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / float(h) if h > 0 else 0
            
            if min_aspect_ratio <= aspect_ratio <= max_aspect_ratio:
                if face_top_y is not None:
                    contour_top_y = y
                    if contour_top_y < face_top_y + min_distance_below_face:
                        continue
                
                if face_area is not None:
                    face_contour_ratio = area / face_area
                    if min_face_contour_ratio <= face_contour_ratio <= max_face_contour_ratio:
                        filtered_contours.append(cnt)
                else:
                    filtered_contours.append(cnt)
    
    # Draw contours
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    for idx, contour in enumerate(filtered_contours):
        color = colors[idx % len(colors)]
        cv2.drawContours(output_frame, [contour], -1, color, 2)
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(output_frame, (x, y), (x + w, y + h), color, 2)
    
    return output_frame, filtered_contours, faces