import tensorflow as tf
import numpy as np
import cv2


model = tf.keras.models.load_model("models/cnn_detector.h5")

IMG_SIZE = 224

def predict_image(frame):

    img = cv2.resize(frame, (224,224))

    img = img / 255.0   # normalize exactly like training

    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)[0][0]

    if prediction > 0.5:
        label = "AI GENERATED"
    else:
        label = "REAL IMAGE"

    return label, float(prediction)