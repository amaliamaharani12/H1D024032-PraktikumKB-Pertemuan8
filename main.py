import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print("✅ Library berhasil diimport!")
print(f"TensorFlow version: {tf.__version__}")

dataset_path = "./rockpaperscissors"

train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='training',
)

validation_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
)

print("\n✅ Dataset siap!")
print(f"Kelas yang ditemukan: {train_generator.class_indices}")

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(512, activation='relu'),
    Dense(3, activation='softmax')
])

print("\n✅ Arsitektur Model CNN:")
model.summary()

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

print("\n✅ Model berhasil dikompilasi!")


print("\n🔄 Mulai training model...")

history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=10
)

print("\n✅ Training selesai!")

val_loss, val_acc = model.evaluate(validation_generator)
print(f'\n📊 Hasil Evaluasi:')
print(f'Validation Loss    : {val_loss:.4f}')
print(f'Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)')


predictions = model.predict(validation_generator)
print(f'\n🔮 Contoh Output Prediksi (5 data pertama):')
print(predictions[:5])  

class_names = list(train_generator.class_indices.keys())
predicted_classes = np.argmax(predictions, axis=1)

print(f'\nLabel kelas: {class_names}')
print(f'Contoh prediksi kelas (5 data pertama): {[class_names[i] for i in predicted_classes[:5]]}')

print("\n✅ Semua langkah selesai!")