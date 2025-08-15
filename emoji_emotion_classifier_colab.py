import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, Flatten
from tensorflow.keras.layers import Input
from tensorflow.keras.optimizers import Adam
from google.colab import files
import io
import os

# Define emotions and their descriptions
EMOTIONS = ['happy', 'sad', 'angry', 'surprised', 'neutral']
EMOTION_DESCRIPTIONS = {
    'happy': 'The character appears cheerful and content, likely expressing joy or amusement.',
    'sad': 'The character seems to be expressing sorrow or disappointment.',
    'angry': 'The character looks upset or frustrated, possibly indicating irritation.',
    'surprised': 'The character appears shocked or amazed, suggesting an unexpected reaction.',
    'neutral': 'The character shows a neutral expression, with no strong emotional cues.'
}

# Function to generate synthetic emoji-like images
def generate_synthetic_emoji(emotion, size=(48, 48)):
    img = Image.new('RGB', size, 'white')
    draw = ImageDraw.Draw(img)
    face_color = (255, 223, 0)  # Yellow face

    # Draw face
    draw.ellipse([4, 4, 44, 44], fill=face_color, outline='black')

    if emotion == 'happy':
        draw.ellipse([12, 12, 18, 18], fill='black')
        draw.ellipse([30, 12, 36, 18], fill='black')
        draw.arc([16, 20, 32, 36], start=0, end=180, fill='black')
    elif emotion == 'sad':
        draw.ellipse([12, 12, 18, 18], fill='black')
        draw.ellipse([30, 12, 36, 18], fill='black')
        draw.arc([16, 28, 32, 36], start=180, end=360, fill='black')
    elif emotion == 'angry':
        draw.ellipse([12, 12, 18, 18], fill='black')
        draw.ellipse([30, 12, 36, 18], fill='black')
        draw.line([10, 10, 18, 14], fill='black')
        draw.line([30, 14, 38, 10], fill='black')
        draw.arc([16, 28, 32, 36], start=180, end=360, fill='black')
    elif emotion == 'surprised':
        draw.ellipse([10, 10, 20, 20], fill='black')
        draw.ellipse([28, 10, 38, 20], fill='black')
        draw.ellipse([20, 28, 28, 36], fill='black')
    elif emotion == 'neutral':
        draw.ellipse([12, 12, 18, 18], fill='black')
        draw.ellipse([30, 12, 36, 18], fill='black')
        draw.line([16, 32, 32, 32], fill='black')

    img_array = np.array(img.convert('L')) / 255.0
    return img_array

# Generate synthetic dataset
def create_synthetic_dataset(num_samples_per_class=100):
    X, y = [], []
    for idx, emotion in enumerate(EMOTIONS):
        for _ in range(num_samples_per_class):
            img = generate_synthetic_emoji(emotion)
            X.append(img)
            y.append(idx)
    X = np.array(X).reshape(-1, 48, 48, 1)
    y = tf.keras.utils.to_categorical(y, len(EMOTIONS))
    return X, y

# Build and train CNN model
def build_and_train_model():
    X_train, y_train = create_synthetic_dataset(100)
    model = Sequential([
        Input(shape=(48, 48, 1)),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(len(EMOTIONS), activation='softmax')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.2, verbose=0)
    return model

# Load or train model
model = build_and_train_model()

# Function to classify an image
def classify_image(image_data):
    try:
        img = Image.open(io.BytesIO(image_data)).convert('L')
        img = img.resize((48, 48))
        img_array = np.array(img) / 255.0
        img_array = img_array.reshape(1, 48, 48, 1)

        prediction = model.predict(img_array)
        predicted_emotion_idx = np.argmax(prediction, axis=1)[0]
        predicted_emotion = EMOTIONS[predicted_emotion_idx]
        confidence = float(prediction[0][predicted_emotion_idx])

        print(f"\nPredicted Emotion: {predicted_emotion}")
        print(f"Confidence: {confidence:.2f}")
        print(f"Description: {EMOTION_DESCRIPTIONS[predicted_emotion]}")
        return True
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        return False

# Main function to handle image upload
def main():
    print("Click the 'Choose Files' button below to upload a .png or .jpg emoji image.")
    uploaded = files.upload()
    
    for filename, data in uploaded.items():
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            print(f"Error: '{filename}' is not a .png or .jpg file. Please upload a valid image.")
            continue
        print(f"\nProcessing uploaded image: {filename}")
        classify_image(data)

if __name__ == "__main__":
    main()