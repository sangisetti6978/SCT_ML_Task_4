# pyright: reportMissingImports=false, reportMissingModuleSource=false
import tensorflow as tf  # type: ignore
import matplotlib.pyplot as plt  # type: ignore
import os
import pathlib

# Create static folder if it doesn't exist
os.makedirs('static', exist_ok=True)

data_dir = pathlib.Path('leapGestRecog')

# Find class names by inspecting the first subject's folder
class_names = sorted([item.name for item in (data_dir / '00').iterdir() if item.is_dir()])
num_classes = len(class_names)
print(f"Found {num_classes} classes: {class_names}")

# Count total images for train/val split
total_images = len(list(data_dir.glob('*/*/*.png')))
print(f"Found {total_images} total images")

# Create dataset from all file paths
list_ds = tf.data.Dataset.list_files(str(data_dir / '*/*/*.png'), shuffle=False)
list_ds = list_ds.shuffle(total_images, reshuffle_each_iteration=False)

val_size = int(total_images * 0.2)
train_ds = list_ds.skip(val_size)
val_ds = list_ds.take(val_size)

IMG_SIZE = 150

def get_label(file_path):
    parts = tf.strings.split(file_path, os.path.sep)
    # The class name is the second to last part (parent directory of the image)
    one_hot = parts[-2] == class_names
    return tf.argmax(one_hot)

def process_path(file_path):
    label = get_label(file_path)
    img = tf.io.read_file(file_path)
    img = tf.image.decode_png(img, channels=3)
    img = tf.cast(img, tf.float32) / 255.0
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return img, label

BATCH_SIZE = 32

train_ds = train_ds.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
val_ds = val_ds.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)

def augment(image, label):
    """Apply data augmentation for better generalization to webcam"""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.2)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    image = tf.image.random_saturation(image, 0.8, 1.2)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label

# Apply augmentation to training set
train_ds = train_ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)

train_ds = train_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# Build CNN model with augmentation layers
model = tf.keras.Sequential([
    # Data augmentation layers (only active during training)
    tf.keras.layers.RandomFlip("horizontal", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    tf.keras.layers.RandomRotation(0.15),
    tf.keras.layers.RandomZoom(0.15),

    # Feature extraction
    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(128, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(128, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    # Classification
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train (using fewer epochs since dataset is much larger: 20k images)
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    verbose=1
)

# Save model
model.save('static/gesture_model.h5')
print("Model saved as static/gesture_model.h5")

# Plot accuracy (separate)
plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
plt.title('Accuracy over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('static/training_accuracy.png')
print("Saved static/training_accuracy.png")

# Plot loss (separate)
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label='Train Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
plt.title('Loss over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('static/training_loss.png')
print("Saved static/training_loss.png")

# Combined plot
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
plt.title('Accuracy over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
plt.title('Loss over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('static/training_graphs.png')
print("Saved static/training_graphs.png")
print("Model and all graphs saved successfully!")