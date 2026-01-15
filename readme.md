Make sure to install these libraries before running:
    numpy
    opencv-python
    opencv-contrib-python
    scikit-learn
    scikit-image
    Pillow
    joblib

To install them use this command:
    pip install numpy opencv-python opencv-contrib-python scikit-learn scikit-image pillow joblib

To verify installation:
    python -c "import cv2, numpy, sklearn, skimage, PIL, joblib; print('All libraries installed')"
        If you see: "All libraries installed" then everything is installed correctly


Make sure these files exist before running:
    kmeans_codebook.npy
    svm_hog_sift_best_model.pkl
    hybrid_word_predictor.pkl

Capturing a Sign:
    Place one hand clearly in front of the camera
    Make sure the Hand indicator shows ✓
    Click CAPTURE
    Hold the sign steady for ~1 second
    The constructed sentence appears in the Sentence box

download the models from here: https://drive.google.com/file/d/1EJsidqC8I787_s6YNeHZilwGhl5SOtQ4/view?usp=sharing

copy and paste them to the models folder