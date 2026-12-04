"""
Brain tumor MRI classification (4 classes) - EfficientNetB0 transfer learning.
Converted from the Colab notebook to run locally in VS Code.

Expected folder layout (run this script from the project folder):

    brain_tumor_detection/
    |-- train.py
    |-- data/
    |   |-- Training/{glioma, meningioma, notumor, pituitary}/
    |   `-- Testing/{glioma, meningioma, notumor, pituitary}/
    `-- output/            <- created automatically (model + plots saved here)

Run:  python train.py
"""

import hashlib
import os
from collections import defaultdict

import keras
import matplotlib

matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras import layers, models
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_DIR = os.path.join(DATA_DIR, "Training")
TEST_DIR = os.path.join(DATA_DIR, "Testing")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_PATH = os.path.join(OUTPUT_DIR, "brain_tumor_model.keras")
BEST_PATH = os.path.join(OUTPUT_DIR, "best.keras")

IMG, BS, SEED = (224, 224), 32, 42
EPOCHS_HEAD = 7  # stage 1: train only the new classification head
EPOCHS_FINE = 5  # stage 2: fine-tune the top of EfficientNet

# Set to True ONCE on a fresh dataset to delete corrupted/duplicate images.
# This permanently deletes files, so leave it False on later runs.
CLEAN_DATASET = False

# Set to True to download the dataset with the Kaggle CLI if data/ is missing.
# Needs: pip install kaggle, and your kaggle.json in C:\Users\<you>\.kaggle\
DOWNLOAD_DATASET = False

os.makedirs(OUTPUT_DIR, exist_ok=True)
keras.utils.set_random_seed(SEED)


# ----------------------------------------------------------------------------
# 1. Dataset download (optional) and cleaning (optional)
# ----------------------------------------------------------------------------
def download_dataset():
    import subprocess
    import sys
    import zipfile

    print("Downloading dataset from Kaggle...")
    subprocess.run(
        [sys.executable, "-m", "kaggle", "datasets", "download",
         "-d", "masoudnickparvar/brain-tumor-mri-dataset", "-p", BASE_DIR],
        check=True,
    )
    zip_path = os.path.join(BASE_DIR, "brain-tumor-mri-dataset.zip")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR)
    print("Dataset extracted to", DATA_DIR)


def list_images():
    """Yield (split, class_name, full_path) for every file in the dataset."""
    for split in ["Training", "Testing"]:
        split_dir = os.path.join(DATA_DIR, split)
        for cls in sorted(os.listdir(split_dir)):
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            for f in os.listdir(cls_dir):
                yield split, cls, os.path.join(cls_dir, f)


def print_image_counts():
    print("=== Image counts ===")
    for split in ["Training", "Testing"]:
        split_dir = os.path.join(DATA_DIR, split)
        for cls in sorted(os.listdir(split_dir)):
            n = len(os.listdir(os.path.join(split_dir, cls)))
            print(split, cls, n)


def clean_dataset():
    # Remove corrupted images and non-image files
    bad = []
    for _, _, p in list_images():
        if not p.lower().endswith((".jpg", ".jpeg", ".png")):
            bad.append(p)
            continue
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception:
            bad.append(p)
    for p in bad:
        os.remove(p)
    print("Removed corrupted/non-image files:", len(bad))

    # Remove duplicates (keep the Training copy)
    hashes = defaultdict(list)
    for _, _, p in list_images():
        with open(p, "rb") as fh:
            hashes[hashlib.md5(fh.read()).hexdigest()].append(p)

    removed = 0
    train_prefix = os.path.normcase(TRAIN_DIR)
    for paths in hashes.values():
        if len(paths) > 1:
            # Training copies first, so they are the ones kept
            paths.sort(key=lambda p: 0 if os.path.normcase(p).startswith(train_prefix) else 1)
            for p in paths[1:]:
                os.remove(p)
                removed += 1
    print("Removed duplicates:", removed)


if not os.path.isdir(TRAIN_DIR) and DOWNLOAD_DATASET:
    download_dataset()

if not os.path.isdir(TRAIN_DIR) or not os.path.isdir(TEST_DIR):
    raise SystemExit(
        f"Dataset not found at {DATA_DIR}.\n"
        "Put the Training/ and Testing/ folders inside a 'data' folder next to "
        "this script, or set DOWNLOAD_DATASET = True."
    )

if CLEAN_DATASET:
    clean_dataset()

print_image_counts()


# ----------------------------------------------------------------------------
# 2. Load data
# ----------------------------------------------------------------------------
train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="training",
    seed=SEED, image_size=IMG, batch_size=BS)
val_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="validation",
    seed=SEED, image_size=IMG, batch_size=BS)
test_ds = keras.utils.image_dataset_from_directory(
    TEST_DIR, image_size=IMG, batch_size=BS, shuffle=False)

class_names = train_ds.class_names
print("Class order:", class_names)  # ['glioma', 'meningioma', 'notumor', 'pituitary']

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)


# ----------------------------------------------------------------------------
# 3. Build model
# ----------------------------------------------------------------------------
augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
])

base = keras.applications.EfficientNetB0(
    include_top=False, weights="imagenet", input_shape=IMG + (3,))
base.trainable = False

inputs = layers.Input(shape=IMG + (3,))
x = augment(inputs)
x = base(x, training=False)  # EfficientNet takes raw 0-255 pixels, no /255
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)
model = models.Model(inputs, outputs)

model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])


# ----------------------------------------------------------------------------
# 4. Train (stage 1: head only)
# ----------------------------------------------------------------------------
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True),
    keras.callbacks.ModelCheckpoint(
        BEST_PATH, monitor="val_loss", save_best_only=True),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2),
]

history1 = model.fit(train_ds, validation_data=val_ds,
                     epochs=EPOCHS_HEAD, callbacks=callbacks)


# ----------------------------------------------------------------------------
# 5. Fine-tune (stage 2: unfreeze the top 30 layers, keep BatchNorm frozen)
# ----------------------------------------------------------------------------
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(optimizer=keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

history2 = model.fit(train_ds, validation_data=val_ds,
                     epochs=EPOCHS_FINE, callbacks=callbacks)


# ----------------------------------------------------------------------------
# 6. Save model + training curves
# ----------------------------------------------------------------------------
model.save(MODEL_PATH)
print(round(os.path.getsize(MODEL_PATH) / 1e6, 1), "MB ->", MODEL_PATH)
print("Class order:", class_names)

acc = history1.history["accuracy"] + history2.history["accuracy"]
val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]
loss = history1.history["loss"] + history2.history["loss"]
val_loss = history1.history["val_loss"] + history2.history["val_loss"]

plt.figure(figsize=(11, 4))
plt.subplot(1, 2, 1)
plt.plot(acc, label="train")
plt.plot(val_acc, label="val")
plt.axvline(len(history1.history["accuracy"]) - 1, color="gray", linestyle="--")
plt.title("Accuracy")
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(loss, label="train")
plt.plot(val_loss, label="val")
plt.axvline(len(history1.history["loss"]) - 1, color="gray", linestyle="--")
plt.title("Loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=120)
plt.close()


# ----------------------------------------------------------------------------
# 7. Evaluate on the test set
# ----------------------------------------------------------------------------
y_true = np.concatenate([y.numpy() for _, y in test_ds])
y_pred = model.predict(test_ds).argmax(axis=1)

print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

cm = confusion_matrix(y_true, y_pred)
print(cm)

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion matrix")
plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
plt.yticks(range(len(class_names)), class_names)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=120)
plt.close()

# Tumor vs no tumor (binary view)
no_idx = class_names.index("notumor")
bin_true = (y_true != no_idx).astype(int)
bin_pred = (y_pred != no_idx).astype(int)
tn, fp, fn, tp = confusion_matrix(bin_true, bin_pred).ravel()
print("Missed tumors (false negatives):", fn)
print("False alarms (false positives):", fp)
