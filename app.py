import streamlit as st
import numpy as np
from PIL import Image
import re
import cv2
from itertools import product
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model

from dictionary import Dictionary
from sparse_code import Sparse_code

# ========================== Helper Functions ==========================

def get_subject_name(filename):
    """
    Lấy tên person từ file: Name_Number.jpg
    Ví dụ: 'An_01.jpg' -> 'An'
    """
    base = filename.split('.')[0]
    name = re.sub(r"[\_ ]*\d+$", "", base)
    return name

def augment_image(img, n_aug=72, output_size=(224,224)):
    """
    Tạo nhiều biến thể từ ảnh duy nhất:
    - Flip, small rotation, scale, crop, translation
    """
    img = img.convert("RGB").resize(output_size)
    img_arr = np.array(img)
    augmented = []

    # Flip
    augmented.append(img_arr)
    augmented.append(cv2.flip(img_arr, 1))

    # Small rotations [-15, 15] degrees
    for angle in [-15, -10, -5, 5, 10, 15]:
        M = cv2.getRotationMatrix2D((output_size[0]//2, output_size[1]//2), angle, 1)
        rotated = cv2.warpAffine(img_arr, M, output_size)
        augmented.append(rotated)

    # Translation
    shifts = [-5, 0, 5]
    for dx, dy in product(shifts, shifts):
        if dx==0 and dy==0: continue
        M = np.float32([[1,0,dx],[0,1,dy]])
        shifted = cv2.warpAffine(img_arr, M, output_size)
        augmented.append(shifted)

    # Crop + Resize
    h, w, _ = img_arr.shape
    for dx, dy in product([-10, 0, 10], repeat=2):
        x1, y1 = max(0, dx), max(0, dy)
        x2, y2 = min(w, w+dx), min(h, h+dy)
        cropped = cv2.resize(img_arr[y1:y2, x1:x2], output_size)
        augmented.append(cropped)

    # Limit to n_aug
    return augmented[:n_aug]

def extract_vgg_features(imgs, vgg_model):
    """
    imgs: list of numpy arrays, size 224x224x3
    Return: numpy array of shape (n_imgs, 4096)
    """
    imgs = np.array([preprocess_input(im) for im in imgs])
    features = vgg_model.predict(imgs, verbose=0)
    return features

def build_gallery(uploaded_files, vgg_model):
    """
    Với mỗi subject, tạo augmented images -> extract feature -> lưu gallery features
    Return:
        gallery_features: list of features per subject
        subjects: list of subject names
    """
    gallery_features = []
    subjects = []

    for f in uploaded_files:
        img = Image.open(f)
        subject_name = get_subject_name(f.name)
        augmented_imgs = augment_image(img)
        feats = extract_vgg_features(augmented_imgs, vgg_model)
        gallery_features.append(feats)
        subjects.append(subject_name)

    return gallery_features, subjects

# ========================== Streamlit App ==========================

st.title("SSLD Single Sample Face Recognition Demo")

# Load VGG16 FC2 layer
st.info("Loading VGG16 model for feature extraction...")
base_model = VGG16(weights='imagenet', include_top=True)
vgg_model = Model(inputs=base_model.input, outputs=base_model.get_layer('fc2').output)
st.success("VGG16 loaded.")

# -------- Step 1: Upload gallery images (1 per subject) --------
st.header("Step 1: Upload gallery images (1 per subject)")
uploaded_train_files = st.file_uploader(
    "Upload multiple images (Name_Number.jpg)",
    type=["jpg","png","jpeg"],
    accept_multiple_files=True
)

if uploaded_train_files:
    st.info("Augmenting and extracting features for gallery images...")

    gallery_features, subjects = build_gallery(uploaded_train_files, vgg_model)
    st.write("Number of subjects:", len(subjects))
    st.write("Gallery features shape per subject:", [f.shape for f in gallery_features])

    # Build dataset object
    dataset = type("Dataset", (), {})()
    # Stack all gallery features into 2D array for dictionary learning
    dataset.gallery_lda = np.hstack(gallery_features).T
    dataset.labels_gallery = np.array([i for i, feats in enumerate(gallery_features) for _ in range(feats.shape[0])])
    dataset.num_sbj = len(subjects)
    dataset.n_patch = 1
    dataset.subjects = subjects
    dataset.P = np.eye(dataset.gallery_lda.shape[1])

    # ========== Train Dictionary ==========
    st.info("Training dictionary with MOD/k-LIMAPS...")
    dictionaries = Dictionary()
    dictionaries.dict_learn(
        Y=dataset.gallery_lda,
        N=dataset.num_sbj,
        n_patch=1,
        max_iter=5,
        init_method="data",
        sparsity=6
    )
    st.success("Dictionary trained!")

# -------- Step 2: Upload test image --------
st.header("Step 2: Upload test image")
uploaded_test_file = st.file_uploader("Upload a test image", type=["jpg","png","jpeg"])

if uploaded_test_file:
    if "dictionaries" not in locals():
        st.error("You need to train dictionary first!")
    else:
        test_img = Image.open(uploaded_test_file)
        st.image(test_img, caption="Test Image", use_column_width=True)

        # Step 1: Augment test image
        test_aug = augment_image(test_img)
        test_feats = extract_vgg_features(test_aug, vgg_model)

        # Step 2: Sparse classification per augmented image
        dataset.test_lda = test_feats.T
        dataset.labels_test = np.zeros(len(test_feats))  # dummy labels

        st.info("Classifying with sparse representation and majority voting...")
        sc = Sparse_code()
        IDs = sc.klimaps_classify_learned_dict(dataset, dictionaries, verbose=False)

        # Majority voting
        unique, counts = np.unique(IDs, return_counts=True)
        majority_id = unique[np.argmax(counts)]
        predicted_name = subjects[majority_id]

        st.success(f"Predicted subject: {predicted_name}")
