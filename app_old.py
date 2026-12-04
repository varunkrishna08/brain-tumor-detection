"""
Brain Tumor MRI classification (EfficientNetB0) - VS Code version of the Colab notebook.

Folder layout expected next to this file:
    data/Training/{glioma,meningioma,notumor,pituitary}/...
    data/Testing/{glioma,meningioma,notumor,pituitary}/...

Outputs go to the "output" folder.
"""

import hashlib
import os
import random

from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from keras import layers, models
from keras.utils import img_to_array, load_img

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
DATA_DIR = "data"
OUT_DIR = "output"
MODEL_PATH = os.path.join(OUT_DIR, "brain_tumor_model.keras")
BEST_PATH = os.path.join(OUT_DIR, "best.keras")

IMG = (224, 224)
BS = 32
SEED = 42

# True  = clean data + train + evaluate (slow without a GPU)
# False = skip training, load the saved model and only evaluate
RUN_TRAINING = False
# True  = run the data checks and remove bad/duplicate files (changes your data folder!)
CLEAN_DATA = False

os.makedirs(OUT_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)
SPLITS = ["Training", "Testing"]


# ----------------------------------------------------------------------------
# 1. Data checks and cleaning
# ----------------------------------------------------------------------------
def count_images():
    for split in SPLITS:
        for cls in sorted(os.listdir(f"{DATA_DIR}/{split}")):
            print(split, cls, len(os.listdir(f"{DATA_DIR}/{split}/{cls}")))


def remove_corrupted():
    bad = []
    for split in SPLITS:
        for cls in os.listdir(f"{DATA_DIR}/{split}"):
            for f in os.listdir(f"{DATA_DIR}/{split}/{cls}"):
                p = f"{DATA_DIR}/{split}/{cls}/{f}"
                try:
                    with Image.open(p) as im:
                        im.verify()
                except Exception:
                    bad.append(p)
    for p in bad:
        os.remove(p)
    print("Removed corrupted:", len(bad))


def remove_non_images():
    valid_ext = (".jpg", ".jpeg", ".png")
    removed = []
    for split in SPLITS:
        for cls in os.listdir(f"{DATA_DIR}/{split}"):
            for f in os.listdir(f"{DATA_DIR}/{split}/{cls}"):
                if not f.lower().endswith(valid_ext):
                    os.remove(f"{DATA_DIR}/{split}/{cls}/{f}")
                    removed.append(f)
    print("Removed non-image files:", removed)


def show_sizes_and_modes():
    sizes, modes = Counter(), Counter()
    for cls in os.listdir(f"{DATA_DIR}/Training"):
        for f in os.listdir(f"{DATA_DIR}/Training/{cls}")[:200]:
            with Image.open(f"{DATA_DIR}/Training/{cls}/{f}") as im:
                sizes[im.size] += 1
                modes[im.mode] += 1
    print(sizes.most_common(5))
    print(modes)


def remove_duplicates():
    hashes = defaultdict(list)
    for split in SPLITS:
        for cls in os.listdir(f"{DATA_DIR}/{split}"):
            for f in os.listdir(f"{DATA_DIR}/{split}/{cls}"):
                p = f"{DATA_DIR}/{split}/{cls}/{f}"
                with open(p, "rb") as fh:
                    hashes[hashlib.md5(fh.read()).hexdigest()].append(p)

    # Same image filed under different classes (check this BEFORE deleting anything)
    conflicts = [
        paths for paths in hashes.values()
        if len({os.path.basename(os.path.dirname(p)) for p in paths}) > 1
    ]
    print("Same image in different classes:", len(conflicts))

    removed = 0
    for paths in hashes.values():
        if len(paths) > 1:
            # keep the Training copy if there is one, delete the rest
            paths.sort(key=lambda p: 0 if "/Training/" in p else 1)
            for p in paths[1:]:
                os.remove(p)
                removed += 1
    print("Removed duplicates:", removed)


def show_samples():
    classes = sorted(os.listdir(f"{DATA_DIR}/Training"))
    fig, axes = plt.subplots(len(classes), 4, figsize=(12, 12))
    for i, cls in enumerate(classes):
        files = random.sample(os.listdir(f"{DATA_DIR}/Training/{cls}"), 4)
        for j, f in enumerate(files):
            axes[i, j].imshow(Image.open(f"{DATA_DIR}/Training/{cls}/{f}"), cmap="gray")
            axes[i, j].axis("off")
            if j == 0:
                axes[i, j].set_title(cls)
    plt.savefig(f"{OUT_DIR}/samples.png")
    plt.show()


print("=== Image counts ===")
count_images()

if CLEAN_DATA:
    print("\n=== Cleaning data ===")
    remove_corrupted()
    remove_non_images()
    show_sizes_and_modes()
    remove_duplicates()
    print("\n=== Image counts after cleaning ===")
    count_images()
    show_samples()


# ----------------------------------------------------------------------------
# 2. Load the data
# ----------------------------------------------------------------------------
train_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA_DIR}/Training", validation_split=0.2, subset="training",
    seed=SEED, image_size=IMG, batch_size=BS)
val_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA_DIR}/Training", validation_split=0.2, subset="validation",
    seed=SEED, image_size=IMG, batch_size=BS)
test_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA_DIR}/Testing", image_size=IMG, batch_size=BS, shuffle=False)

class_names = train_ds.class_names
print("Class order:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)


# ----------------------------------------------------------------------------
# 3. Build, train and save the model (only if RUN_TRAINING = True)
# ----------------------------------------------------------------------------
if RUN_TRAINING:
    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
    ])

    base = tf.keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=IMG + (3,))
    base.trainable = False

    inputs = layers.Input(shape=IMG + (3,))
    x = augment(inputs)
    x = base(x, training=False)  # EfficientNet takes raw 0-255 pixels, no /255
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(class_names), activation="softmax")(x)
    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"])
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            BEST_PATH, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2),
    ]

    # Stage 1: train the new top layers (base frozen)
    history1 = model.fit(
        train_ds, validation_data=val_ds, epochs=15, callbacks=callbacks)

    # Stage 2: fine-tune the top 30 layers with a very small learning rate
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"])

    history2 = model.fit(
        train_ds, validation_data=val_ds, epochs=5, callbacks=callbacks)

    # Training curves
    acc = history1.history["accuracy"] + history2.history["accuracy"]
    val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]
    loss = history1.history["loss"] + history2.history["loss"]
    val_loss = history1.history["val_loss"] + history2.history["val_loss"]

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(acc, label="train")
    ax[0].plot(val_acc, label="val")
    ax[0].set_title("Accuracy")
    ax[0].legend()
    ax[1].plot(loss, label="train")
    ax[1].plot(val_loss, label="val")
    ax[1].set_title("Loss")
    ax[1].legend()
    plt.savefig(f"{OUT_DIR}/training_curves.png")
    plt.show()

    model.save(MODEL_PATH)
    print("Saved model to", MODEL_PATH)
    print("Class order:", class_names)
else:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Loaded model from", MODEL_PATH)


# ----------------------------------------------------------------------------
# 4. Evaluate on the test set
# ----------------------------------------------------------------------------
loss, acc = model.evaluate(test_ds)
print(f"Test accuracy: {acc:.4f}   Test loss: {loss:.4f}")

y_true = np.concatenate([y.numpy() for _, y in test_ds])
y_prob = model.predict(test_ds)
y_pred = y_prob.argmax(axis=1)

print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.xticks(range(len(class_names)), class_names, rotation=45)
plt.yticks(range(len(class_names)), class_names)
for i in range(len(class_names)):
    for j in range(len(class_names)):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion matrix")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/confusion_matrix.png")
plt.show()

# Tumor vs no tumor
no_idx = class_names.index("notumor")
bin_true = (y_true != no_idx).astype(int)  # 1 = tumor
bin_pred = (y_pred != no_idx).astype(int)
print(classification_report(
    bin_true, bin_pred, target_names=["no tumor", "tumor"], digits=3))
tn, fp, fn, tp = confusion_matrix(bin_true, bin_pred).ravel()
print(f"Missed tumors (false negatives): {fn}")
print(f"False alarms (false positives): {fp}")


# ----------------------------------------------------------------------------
# 5. Look at wrong predictions
# ----------------------------------------------------------------------------
file_paths = test_ds.file_paths
wrong = np.where(y_pred != y_true)[0]
print("Total wrong:", len(wrong))

n = min(8, len(wrong))
if n > 0:
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, idx in zip(axes.ravel(), wrong[:n]):
        ax.imshow(Image.open(file_paths[idx]), cmap="gray")
        ax.set_title(
            f"True: {class_names[y_true[idx]]}\n"
            f"Pred: {class_names[y_pred[idx]]} ({y_prob[idx].max():.0%})",
            fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/wrong_predictions.png")
    plt.show()


# ----------------------------------------------------------------------------
# 6. Predict a single image
# ----------------------------------------------------------------------------
def predict_image(path):
    img = load_img(path, target_size=IMG)
    arr = img_to_array(img)[None]  # raw 0-255 pixels, no /255
    probs = model.predict(arr, verbose=0)[0]
    for c, p in sorted(zip(class_names, probs), key=lambda t: -t[1]):
        print(f"{c:12s} {p:.1%}")
    plt.imshow(img)
    plt.axis("off")
    plt.show()


# Example: test the first image in the Testing folder
predict_image(file_paths[0])
