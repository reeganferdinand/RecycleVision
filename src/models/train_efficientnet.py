"""
=========================================================
Module Name : train_efficientnet.py

Purpose:
Train the EfficientNetB0 transfer-learning model for
RecycleVision waste image classification.

Training Stage:
EfficientNetB0 Transfer Learning - Frozen Backbone

Outputs:
- Best model checkpoint
- Final model
- Training history CSV
- Accuracy plot
- Loss plot
- Training summary

Project:
RecycleVision
=========================================================
"""

import os

# Reduce TensorFlow console noise
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras

from src.preprocessing.data_loader import (
    load_datasets,
)

from src.preprocessing.data_augmentation import (
    create_augmentation_pipeline,
)

from src.preprocessing.class_weights import (
    get_class_weights,
)

from src.models.efficientnet_model import (
    build_efficientnet_model,
)


# =========================================================
# Configuration
# =========================================================

MAX_EPOCHS = 20

INITIAL_LEARNING_RATE = 1e-3

SAVED_MODELS_DIR = Path("saved_models")
METRICS_DIR = Path("reports/metrics")
FIGURES_DIR = Path("reports/figures")

BEST_MODEL_PATH = SAVED_MODELS_DIR / "efficientnet_best.keras"
FINAL_MODEL_PATH = SAVED_MODELS_DIR / "efficientnet_final.keras"

HISTORY_PATH = METRICS_DIR / "efficientnet_history.csv"
SUMMARY_PATH = METRICS_DIR / "efficientnet_training_summary.txt"

ACCURACY_PLOT_PATH = FIGURES_DIR / "efficientnet_accuracy.png"
LOSS_PLOT_PATH = FIGURES_DIR / "efficientnet_loss.png"


# =========================================================
# Create Output Directories
# =========================================================

def create_output_directories():

    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# Load Datasets
# =========================================================

def load_training_data():

    print("\nLoading TensorFlow datasets...")

    train_ds, validation_ds, test_ds, class_names = (
        load_datasets()
    )

    print(f"Classes loaded: {len(class_names)}")

    return train_ds, validation_ds, test_ds, class_names


# =========================================================
# Load Class Weights
# =========================================================

def load_class_weights():

    print("\nLoading class weights...")

    class_weights = get_class_weights()

    for class_index, weight in class_weights.items():
        print(
            f"Class {class_index:2d}: "
            f"{weight:.4f}"
        )

    return class_weights


# =========================================================
# Build Model
# =========================================================

def create_model(num_classes):

    print("\nBuilding EfficientNetB0 model...")

    model = build_efficientnet_model(
        num_classes=num_classes
    )

    print("EfficientNetB0 model created successfully.")

    return model


# =========================================================
# Compile Model
# =========================================================

def compile_model(model):

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=INITIAL_LEARNING_RATE
        ),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    return model


# =========================================================
# Callbacks
# =========================================================

def create_callbacks():

    checkpoint = keras.callbacks.ModelCheckpoint(
        filepath=str(BEST_MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=False,
        mode="min",
        verbose=1,
    )

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        mode="min",
        restore_best_weights=True,
        verbose=1,
    )

    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        mode="min",
        verbose=1,
    )

    terminate_nan = keras.callbacks.TerminateOnNaN()

    return [
        checkpoint,
        early_stopping,
        reduce_lr,
        terminate_nan,
    ]


# =========================================================
# Save Training History
# =========================================================

def save_training_history(history):

    history_df = pd.DataFrame(history.history)

    history_df.index = history_df.index + 1
    history_df.index.name = "epoch"

    history_df.to_csv(HISTORY_PATH)

    print(
        f"Training history saved to: "
        f"{HISTORY_PATH}"
    )


# =========================================================
# Plot Accuracy
# =========================================================

def plot_accuracy(history):

    epochs = range(
        1,
        len(history.history["accuracy"]) + 1
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history.history["accuracy"],
        label="Training Accuracy",
    )

    plt.plot(
        epochs,
        history.history["val_accuracy"],
        label="Validation Accuracy",
    )

    plt.title(
        "EfficientNetB0 Training and Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        ACCURACY_PLOT_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Accuracy plot saved to: "
        f"{ACCURACY_PLOT_PATH}"
    )


# =========================================================
# Plot Loss
# =========================================================

def plot_loss(history):

    epochs = range(
        1,
        len(history.history["loss"]) + 1
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history.history["loss"],
        label="Training Loss",
    )

    plt.plot(
        epochs,
        history.history["val_loss"],
        label="Validation Loss",
    )

    plt.title(
        "EfficientNetB0 Training and Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        LOSS_PLOT_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Loss plot saved to: "
        f"{LOSS_PLOT_PATH}"
    )


# =========================================================
# Generate Training Summary
# =========================================================

def generate_training_summary(history):

    history_dict = history.history

    epochs_completed = len(
        history_dict["loss"]
    )

    val_losses = history_dict["val_loss"]

    best_epoch_index = min(
        range(len(val_losses)),
        key=lambda i: val_losses[i]
    )

    best_epoch = best_epoch_index + 1

    best_val_loss = val_losses[
        best_epoch_index
    ]

    best_val_accuracy = history_dict[
        "val_accuracy"
    ][best_epoch_index]

    final_training_accuracy = history_dict[
        "accuracy"
    ][-1]

    final_validation_accuracy = history_dict[
        "val_accuracy"
    ][-1]

    summary = f"""
======================================================================
RECYCLEVISION EFFICIENTNETB0 TRAINING SUMMARY
======================================================================

Training Stage            : Transfer Learning - Frozen Backbone

Epochs Requested          : {MAX_EPOCHS}
Epochs Completed          : {epochs_completed}

Best Epoch                : {best_epoch}
Best Validation Loss      : {best_val_loss:.4f}
Validation Accuracy
at Best Loss              : {best_val_accuracy:.4f}

Final Training Accuracy   : {final_training_accuracy:.4f}
Final Validation Accuracy : {final_validation_accuracy:.4f}

Best Model:
{BEST_MODEL_PATH}

Final Model:
{FINAL_MODEL_PATH}

======================================================================
"""

    print(summary)

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        file.write(summary)

    print(
        f"Training summary saved to: "
        f"{SUMMARY_PATH}"
    )


# =========================================================
# Main Training Pipeline
# =========================================================

def main():

    print("=" * 70)
    print(
        "RECYCLEVISION EFFICIENTNETB0 TRAINING"
    )
    print("=" * 70)

    create_output_directories()

    # -----------------------------------------------------
    # Load datasets
    # -----------------------------------------------------

    (
        train_ds,
        validation_ds,
        _,
        class_names,
    ) = load_training_data()

    num_classes = len(class_names)

    print("\nApplying training augmentation...")

    augmentation = create_augmentation_pipeline()

    train_ds = train_ds.map(
        lambda images, labels: (
            augmentation(images, training=True),
            labels,
        ),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    # -----------------------------------------------------
    # Class weights
    # -----------------------------------------------------

    class_weights = load_class_weights()

    # -----------------------------------------------------
    # Build model
    # -----------------------------------------------------

    model = create_model(
        num_classes=num_classes
    )

    # -----------------------------------------------------
    # Compile
    # -----------------------------------------------------

    model = compile_model(model)

    # -----------------------------------------------------
    # Model information
    # -----------------------------------------------------

    total_parameters = model.count_params()

    trainable_parameters = sum(
        tf.keras.backend.count_params(weight)
        for weight in model.trainable_weights
    )

    frozen_parameters = (
        total_parameters -
        trainable_parameters
    )

    print("\n" + "=" * 70)
    print(
        "EFFICIENTNETB0 TRAINING STARTED"
    )
    print("=" * 70)

    print(
        "\nBackbone Status : FROZEN"
    )

    print(
        f"Maximum Epochs  : {MAX_EPOCHS}"
    )

    print(
        f"Learning Rate   : "
        f"{INITIAL_LEARNING_RATE}"
    )

    print(
        f"\nTotal Parameters     : "
        f"{total_parameters:,}"
    )

    print(
        f"Trainable Parameters : "
        f"{trainable_parameters:,}"
    )

    print(
        f"Frozen Parameters    : "
        f"{frozen_parameters:,}"
    )

    # -----------------------------------------------------
    # Callbacks
    # -----------------------------------------------------

    callbacks = create_callbacks()

    # -----------------------------------------------------
    # Training
    # -----------------------------------------------------

    history = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=MAX_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # -----------------------------------------------------
    # Save final model
    # -----------------------------------------------------

    model.save(
        FINAL_MODEL_PATH
    )

    print(
        f"\nFinal model saved to: "
        f"{FINAL_MODEL_PATH}"
    )

    # -----------------------------------------------------
    # Save reports
    # -----------------------------------------------------

    save_training_history(history)

    plot_accuracy(history)

    plot_loss(history)

    generate_training_summary(history)

    print("\n" + "=" * 70)

    print(
        "EFFICIENTNETB0 TRAINING COMPLETE"
    )

    print("=" * 70)


# =========================================================
# Entry Point
# =========================================================

if __name__ == "__main__":
    main()