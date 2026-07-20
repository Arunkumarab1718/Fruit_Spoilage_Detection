import tensorflow as tf
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
import pickle
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Prepare dataset
data_gen = ImageDataGenerator(rescale=1.0/255, validation_split=0.2)
train_data = data_gen.flow_from_directory("dataset/", target_size=(128, 128),
                                          batch_size=32, class_mode="categorical",
                                          subset="training")
val_data = data_gen.flow_from_directory("dataset/", target_size=(128, 128),
                                        batch_size=32, class_mode="categorical",
                                        subset="validation")

# Encode labels
label_encoder = LabelEncoder()
label_encoder.fit(train_data.classes)
with open("models/label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)

# Build the model
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation="relu", input_shape=(128, 128, 3)),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(len(train_data.class_indices), activation="softmax")
])

model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
model.fit(train_data, validation_data=val_data, epochs=10)

# Save the model
model.save("models/food_spoilage_model.h5")