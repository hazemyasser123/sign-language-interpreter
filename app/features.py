import cv2
import numpy as np
from skimage.feature import hog
from sklearn.neighbors import NearestNeighbors


HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)


def extract_hog_features(img):
    # Ensure image is 50x50
    if img.shape != (50, 50):
        img = cv2.resize(img, (50, 50))
    
    hog_features = hog(
        img,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm='L2-Hys',
        visualize=False,
        feature_vector=True
    )
    return hog_features


def extract_and_predict(hand_crop, model, codebook, nn, sift):
    # Step 1: Extract HOG features
    hog_features = extract_hog_features(hand_crop)
    
    # Step 2: Extract SIFT features
    kp, des = sift.detectAndCompute(hand_crop, None)
    
    num_keypoints = len(kp) if kp else 0
    num_descriptors = len(des) if des is not None else 0
    
    # Step 3: Build BoW histogram using K-Means codebook
    bow_hist = np.zeros(len(codebook))
    if des is not None:
        nearest = nn.kneighbors(des, return_distance=False)
        for idx in nearest:
            bow_hist[idx[0]] += 1
        # Normalize histogram
        if np.sum(bow_hist) > 0:
            bow_hist = bow_hist / np.sum(bow_hist)
    
    # Step 4: Concatenate HOG + BoW features
    combined_features = np.concatenate([hog_features, bow_hist])
    
    # Step 5: Predict using SVM model
    prediction = model.predict(combined_features.reshape(1, -1))[0]
    
    # Get confidence if available
    confidence = None
    if hasattr(model, 'predict_proba'):
        print("yes it fucking has")
        proba = model.predict_proba(combined_features.reshape(1, -1))
        confidence = np.max(proba)
    
    return prediction, confidence, num_keypoints, num_descriptors