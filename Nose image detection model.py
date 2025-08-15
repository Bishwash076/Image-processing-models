# Install required packages
!pip install tensorflow opencv-python pillow matplotlib numpy

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from google.colab import files
import matplotlib.pyplot as plt
from PIL import Image
import os
import re

def load_and_preprocess_image(image_path, target_size=(128, 128)):
    try:
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Image not found at path: {image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size)
        img = img / 255.0  # Normalize to [0, 1]
        return img
    except Exception as e:
        print(f"Error loading image {image_path}: {str(e)}")
        return None

def create_synthetic_negative_images(num_images, target_size=(128, 128)):
    # Generate random noise images as negative samples
    return [np.random.rand(target_size[0], target_size[1], 3) for _ in range(num_images)]

def build_cnn_model(input_shape=(128, 128, 3)):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(1, activation='sigmoid')  # Binary classification
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def is_nose_image(filename):
    # Check if filename matches expected nose image names (11, 22, 33, 44, 55, 66)
    base_names = ['11', '22', '33', '44', '55', '66']
    for base in base_names:
        if re.match(f'^{base}(?:\\s*\\(\\d+\\))?\\.(?:jpg|jpeg|png)$', filename, re.IGNORECASE):
            return True
    return False

def main():
    # Upload positive (nose) images
    print("Please upload the nose images (11, 22, 33, 44, 55, 66 in JPG or PNG):")
    uploaded = files.upload()
    
    # Load and preprocess positive images
    positive_images = []
    for filename in uploaded.keys():
        if is_nose_image(filename):
            img = load_and_preprocess_image(filename)
            if img is not None:
                positive_images.append(img)
                print(f"Loaded nose image: {filename}")
        else:
            print(f"Ignored non-nose image: {filename}")
    
    if len(positive_images) == 0:
        print("No valid nose images uploaded. Exiting.")
        return
    
    # Upload negative (non-nose) images
    print("Please upload a few non-nose images (e.g., random images without noses):")
    uploaded_negative = files.upload()
    
    # Load and preprocess negative images
    negative_images = []
    for filename in uploaded_negative.keys():
        img = load_and_preprocess_image(filename)
        if img is not None:
            negative_images.append(img)
            print(f"Loaded non-nose image: {filename}")
    
    # If no negative images provided, generate synthetic ones
    if len(negative_images) == 0:
        print("No negative images uploaded. Generating synthetic negative samples.")
        negative_images = create_synthetic_negative_images(len(positive_images))
    
    # Create dataset
    X = np.array(positive_images + negative_images)
    y = np.array([1] * len(positive_images) + [0] * len(negative_images))
    
    # Shuffle dataset
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X = X[indices]
    y = y[indices]
    
    # Split into training and validation sets (80-20 split)
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:] if split < len(X) else X[:1]
    y_train, y_val = y[:split], y[split:] if split < len(X) else y[:1]
    
    # Build and train the model
    model = build_cnn_model()
    print("Training the model...")
    history = model.fit(
        X_train, y_train,
        epochs=10,
        batch_size=4,
        validation_data=(X_val, y_val),
        verbose=1
    )
    
    # Plot training history
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.show()
    
    # Save the model
    model.save('nose_detection_model.h5')
    
    # Test on a new image
    print("Please upload a test image to classify (nose or not):")
    uploaded_test = files.upload()
    test_image_path = list(uploaded_test.keys())[0]
    test_image = load_and_preprocess_image(test_image_path)
    
    if test_image is not None:
        # Predict
        test_image = np.expand_dims(test_image, axis=0)  # Add batch dimension
        prediction = model.predict(test_image)[0][0]
        label = "Nose" if prediction > 0.5 else "Not Nose"
        confidence = prediction if prediction > 0.5 else 1 - prediction
        
        # Display result
        print(f"Prediction: {label} (Confidence: {confidence:.2f})")
        plt.imshow(test_image[0])
        plt.title(f"Prediction: {label}")
        plt.axis('off')
        plt.show()

if __name__ == "__main__":
    main()
