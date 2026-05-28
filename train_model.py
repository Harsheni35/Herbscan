import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import json, os 

# ─────────────────────────────────────────────
# ⚡ CPU SPEED OPTIMIZATIONS
# ─────────────────────────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.config.threading.set_intra_op_parallelism_threads(0)
tf.config.threading.set_inter_op_parallelism_threads(0)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATASET_PATH     = r"D:\Herbscan\herbscan\Indian Medicinal Leaves Image Datasets\Medicinal Leaf dataset"
IMG_SIZE         = 160
BATCH_SIZE       = 16
EPOCHS           = 20
FINE_TUNE_EPOCHS = 8
PATIENCE         = 5

# ─────────────────────────────────────────────
# DATA GENERATORS
# ─────────────────────────────────────────────
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.15,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    shear_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.15
)

train_gen = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True,
    seed=42
)

val_gen = val_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
    seed=42
)

NUM_CLASSES = train_gen.num_classes
print(f"\n✅ Classes: {NUM_CLASSES} | Train: {train_gen.samples} | Val: {val_gen.samples}\n")

# ─────────────────────────────────────────────
# CLASS WEIGHTS
# ─────────────────────────────────────────────
labels = train_gen.classes
cw = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
class_weight_dict = dict(enumerate(cw))

# ─────────────────────────────────────────────
# MODEL BUILD
# ─────────────────────────────────────────────
base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=[
        'accuracy',
        tf.keras.metrics.TopKCategoricalAccuracy(k=3, name='top3_acc')
    ]
)

model.summary()

# ─────────────────────────────────────────────
# CALLBACKS
# ─────────────────────────────────────────────
def get_callbacks(checkpoint_name, patience):
    return [
        EarlyStopping(
            monitor='val_accuracy',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            checkpoint_name,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

# ─────────────────────────────────────────────
# PHASE 1 — Head Training
# ─────────────────────────────────────────────
print("\n🚀 Phase 1: Head training (base frozen)...")
history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=get_callbacks('best_phase1.keras', PATIENCE),
    class_weight=class_weight_dict
)

phase1_best_acc = max(history1.history['val_accuracy'])
print(f"\n📊 Phase 1 Best Val Accuracy: {phase1_best_acc:.4f}")

# ─────────────────────────────────────────────
# PHASE 2 — Fine Tuning
# ─────────────────────────────────────────────
print("\n🔧 Phase 2: Fine-tuning last 20 layers...")
base_model.trainable = True

for layer in base_model.layers[:-20]:
    layer.trainable = False

trainable_count = sum(1 for l in base_model.layers if l.trainable)
print(f"   Trainable base layers: {trainable_count}")

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=[
        'accuracy',
        tf.keras.metrics.TopKCategoricalAccuracy(k=3, name='top3_acc')
    ]
)

history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=get_callbacks('best_phase2.keras', patience=3),
    class_weight=class_weight_dict
)

phase2_best_acc = max(history2.history['val_accuracy'])
print(f"\n📊 Phase 2 Best Val Accuracy: {phase2_best_acc:.4f}")

# ─────────────────────────────────────────────
# SAVE FINAL MODEL + LABELS
# ─────────────────────────────────────────────
model.save("herbscan_final.keras")

class_indices = train_gen.class_indices
idx_to_class  = {str(v): k for k, v in class_indices.items()}

with open("class_names.json", "w") as f:
    json.dump(class_indices, f, indent=2)

with open("idx_to_class.json", "w") as f:
    json.dump(idx_to_class, f, indent=2)

# ─────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────
best_overall = max(phase1_best_acc, phase2_best_acc)
print("\n" + "="*50)
print(f"✅ Training Complete!")
print(f"   Total Classes   : {NUM_CLASSES}")
print(f"   Phase 1 Best    : {phase1_best_acc:.2%}")
print(f"   Phase 2 Best    : {phase2_best_acc:.2%}")
print(f"   Overall Best    : {best_overall:.2%}")
print(f"   Model saved     : herbscan_final.keras")
print(f"   Labels saved    : idx_to_class.json")
print("="*50)