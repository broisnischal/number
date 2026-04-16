import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models

DATASET_DIR = "dataset"
IMG_SIZE = 64
BATCH_SIZE = 16
EPOCHS = 20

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
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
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

    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            "best_nepali_digit_model.keras",
            monitor="val_accuracy",
            save_best_only=True
        )
    ]

    print("Training started...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks
    )

    print("Evaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    model.save("final_nepali_digit_model.keras")
    print("Saved model as final_nepali_digit_model.keras")


if __name__ == "__main__":
    main()