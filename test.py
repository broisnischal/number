import cv2
import numpy as np
import tensorflow as tf

IMG_SIZE = 64
MODEL_PATH = "best_nepali_digit_model.keras"
IMAGE_PATH = "test.png"

NEPALI_DIGITS = ['०', '१', '२', '३', '४', '५', '६', '७', '८', '९']

model = tf.keras.models.load_model(MODEL_PATH)

img = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = img.astype("float32") / 255.0
img = np.expand_dims(img, axis=-1)
img = np.expand_dims(img, axis=0)

pred = model.predict(img)[0]
predicted_class = int(np.argmax(pred))
confidence = float(np.max(pred))

print("Predicted class:", predicted_class)
print("Predicted Nepali digit:", NEPALI_DIGITS[predicted_class])
print("Confidence:", round(confidence * 100, 2), "%")