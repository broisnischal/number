import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATASET_DIR = "dataset"
IMG_SIZE = 64
BATCH_SIZE = 16
# Upper bound; EarlyStopping + ReduceLROnPlateau pick a good stopping point.
EPOCHS = int(os.environ.get("TRAIN_EPOCHS", "120"))
EARLY_STOP_PATIENCE = int(os.environ.get("EARLY_STOP_PATIENCE", "15"))
# Helps tiny datasets generalize (canvas / camera still need real examples in dataset/)
USE_AUGMENTATION = os.environ.get("TRAIN_AUGMENT", "1") not in ("0", "false", "False")

NEPALI_DIGITS = ['०', '१', '२', '३', '४', '५', '६', '७', '८', '९']


def load_dataset(dataset_dir):
    images = []
    labels = []

    for label in range(10):
        folder = os.path.join(dataset_dir, str(label))
        if not os.path.exists(folder):
            print(f"Warning: folder not found: {folder}")
            continue

        for filename in os.listdir(folder):
            filepath = os.path.join(folder, filename)

            img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"Skipping unreadable image: {filepath}")
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img.astype("float32") / 255.0

            images.append(img)
            labels.append(label)

    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    # CNN expects shape: (N, H, W, C)
    X = np.expand_dims(X, axis=-1)

    return X, y


def build_model():
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def can_stratify(y, split_size):
    """
    Stratified split is only valid when the split can contain
    at least one item from every present class.
    """
    n_classes = len(np.unique(y))
    return split_size >= n_classes


def main():
    print("Loading dataset...")
    X, y = load_dataset(DATASET_DIR)

    print(f"Total images: {len(X)}")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")

    if len(X) == 0:
        raise ValueError("No images found in dataset.")

    # train 80%, temp 20%
    first_test_size = 0.2
    first_temp_n = int(round(len(X) * first_test_size))
    first_stratify = y if can_stratify(y, first_temp_n) else None
    if first_stratify is None:
        print(
            "Warning: dataset is too small for stratified first split; "
            "falling back to random split."
        )
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=first_test_size, random_state=42, stratify=first_stratify
    )

    # val 10%, test 10%
    second_test_size = 0.5
    second_test_n = int(round(len(X_temp) * second_test_size))
    second_stratify = y_temp if can_stratify(y_temp, second_test_n) else None
    if second_stratify is None:
        print(
            "Warning: dataset is too small for stratified val/test split; "
            "falling back to random split."
        )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=second_test_size, random_state=42, stratify=second_stratify
    )

    print(f"Train: {len(X_train)}")
    print(f"Val:   {len(X_val)}")
    print(f"Test:  {len(X_test)}")

    # With < ~8 val images, val_loss is too noisy — early stopping will wrongly
    # pick epoch 1. Train on train+val and monitor training loss instead.
    tiny_val = len(X_val) < 8
    if tiny_val:
        print(
            "Note: validation set is tiny — merging val into train; "
            "early stopping / checkpoint use training loss (test set still held out)."
        )
        X_train = np.concatenate([X_train, X_val], axis=0)
        y_train = np.concatenate([y_train, y_val], axis=0)
        X_val = None
        y_val = None

    model = build_model()
    model.summary()

    if tiny_val:
        callbacks = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="loss",
                factor=0.5,
                patience=8,
                min_lr=1e-6,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="loss",
                patience=EARLY_STOP_PATIENCE,
                restore_best_weights=True,
                min_delta=1e-4,
                verbose=1,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                "best_nepali_digit_model.keras",
                monitor="loss",
                mode="min",
                save_best_only=True,
                verbose=1,
            ),
        ]
        val_data = None
        print(
            f"Training up to {EPOCHS} epochs "
            f"(early stop on train loss, patience={EARLY_STOP_PATIENCE})…"
        )
    else:
        callbacks = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=6,
                min_lr=1e-6,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=EARLY_STOP_PATIENCE,
                restore_best_weights=True,
                min_delta=1e-4,
                verbose=1,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                "best_nepali_digit_model.keras",
                monitor="val_loss",
                mode="min",
                save_best_only=True,
                verbose=1,
            ),
        ]
        val_data = (X_val, y_val)
        print(
            f"Training up to {EPOCHS} epochs "
            f"(early stop patience={EARLY_STOP_PATIENCE}, val_loss)…"
        )
    print("Training started...")
    if USE_AUGMENTATION and len(X_train) >= 8:
        # White background ≈ 1.0 after load; small shifts/rot mimic new pens & canvas.
        datagen = ImageDataGenerator(
            rotation_range=14,
            width_shift_range=0.14,
            height_shift_range=0.14,
            zoom_range=0.12,
            fill_mode="constant",
            cval=1.0,
        )
        datagen.fit(X_train)
        steps = max(1, len(X_train) // BATCH_SIZE)
        history = model.fit(
            datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
            steps_per_epoch=steps,
            validation_data=val_data,
            epochs=EPOCHS,
            callbacks=callbacks,
            verbose=1,
        )
    else:
        if not USE_AUGMENTATION:
            print("Note: TRAIN_AUGMENT=0 — training without augmentation.")
        else:
            print("Note: dataset too small for augmentation flow; training without.")
        history = model.fit(
            X_train,
            y_train,
            validation_data=val_data,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=1,
        )

    if history is not None:
        if history.history.get("val_loss"):
            vl = history.history["val_loss"]
            best_i = int(np.argmin(vl))
            print(
                f"\nBest epoch (lowest val_loss): {best_i + 1} / {len(vl)} "
                f"(val_loss={vl[best_i]:.4f})"
            )
        elif history.history.get("loss"):
            lo = history.history["loss"]
            best_i = int(np.argmin(lo))
            print(
                f"\nBest epoch (lowest train loss): {best_i + 1} / {len(lo)} "
                f"(loss={lo[best_i]:.4f})"
            )

    print("Evaluating on test set (restored best weights from early stopping)…")
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    model.save("final_nepali_digit_model.keras")
    print("Saved model as final_nepali_digit_model.keras")


if __name__ == "__main__":
    main()