import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 1. Data Generators
train_datagen = ImageDataGenerator(rescale=1./255, rotation_range=20, zoom_range=0.2, horizontal_flip=True)
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory('dataset/train', target_size=(48, 48), color_mode='grayscale', batch_size=64, class_mode='categorical')
val_gen = val_datagen.flow_from_directory('dataset/test', target_size=(48, 48), color_mode='grayscale', batch_size=64, class_mode='categorical')

# 2. CNN Model Architecture
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(48,48,1)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax') # Assuming 7 emotion classes
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 3. Train
model.fit(train_gen, validation_data=val_gen, epochs=25)

# 4. Save
model.save('emotion_model.h5')
print("Model trained and saved successfully!")