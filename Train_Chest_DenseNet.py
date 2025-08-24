import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow.keras.backend as K

# ✅ Custom Binary Focal Loss Function
def binary_focal_loss(gamma=2., alpha=0.25):
    def focal_loss(y_true, y_pred):
        epsilon = K.epsilon()
        y_pred = K.clip(y_pred, epsilon, 1. - epsilon)
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        alpha_factor = y_true * alpha + (1 - y_true) * (1 - alpha)
        modulating_factor = K.pow((1 - p_t), gamma)
        return -K.mean(alpha_factor * modulating_factor * K.log(p_t))
    return focal_loss

# 📁 Paths
train_dir = "chest_dataset/train"
val_dir = "chest_dataset/val"
test_dir = "chest_dataset/test"

# ⚙️ Config
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS_INITIAL = 10
EPOCHS_FINE_TUNE = 20

# 🔁 Data Generators
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    fill_mode='nearest'
)
val_test_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    train_dir, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE, class_mode='binary')
val_data = val_test_gen.flow_from_directory(
    val_dir, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE, class_mode='binary')
test_data = val_test_gen.flow_from_directory(
    test_dir, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE, class_mode='binary', shuffle=False)

# ⚖️ Class Weights
y_train = train_data.classes
class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = dict(enumerate(class_weights))

# 🧠 Model
base_model = DenseNet121(include_top=False, weights='imagenet', input_shape=(224, 224, 3))
base_model.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')  # binary output
])

model.compile(optimizer='adam', loss=binary_focal_loss(), metrics=['accuracy'])

# 📦 Callbacks
os.makedirs("models", exist_ok=True)
checkpoint = ModelCheckpoint("models/chest_model_densenet_binary_best.h5", save_best_only=True, monitor="val_accuracy", mode="max")
early_stop = EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)
lr_schedule = ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=2, verbose=1)

# 🔧 Initial Training
print("🔧 Starting Initial Training...")
model.fit(train_data, validation_data=val_data, epochs=EPOCHS_INITIAL,
          callbacks=[checkpoint, early_stop, lr_schedule],
          class_weight=class_weight_dict)

# 🔄 Fine-Tuning
print("🔄 Fine-Tuning...")
base_model.trainable = True
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss=binary_focal_loss(), metrics=['accuracy'])
model.fit(train_data, validation_data=val_data, epochs=EPOCHS_FINE_TUNE,
          callbacks=[checkpoint, early_stop, lr_schedule],
          class_weight=class_weight_dict)

# 📊 Evaluation
print("📊 Evaluating on Test Set...")
loss, acc = model.evaluate(test_data)
print(f"✅ Final Test Accuracy: {acc:.4f}")

# 💾 Save Model
model.save("models/chest_model_densenet_binary_final.h5")
print("✅ Final model saved: 'chest_model_densenet_binary_final.h5'")

# 📈 Confusion Matrix & Report
y_true = test_data.classes
y_pred_probs = model.predict(test_data)
y_pred = (y_pred_probs > 0.5).astype(int).flatten()

print("\n📌 Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))
print("\n📌 Classification Report:")
print(classification_report(y_true, y_pred, target_names=["normal", "infected"]))
