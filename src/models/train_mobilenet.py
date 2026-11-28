"""
=========================================
Module Name : train_mobilenet.py

Purpose:
Train the RecycleVision MobileNetV2
transfer learning model using a frozen
ImageNet pretrained backbone.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

from src.models.mobilenet_model import (
    build_mobilenet_model,
    compile_model,
)

from src.preprocessing.data_loader import (
    load_datasets,
)

from src.preprocessing.class_weights import (
    get_class_weights,
)


# =========================================
# Configuration
# =========================================

EPOCHS = 20

MODEL_DIR = Path("saved_models")
REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"
METRICS_DIR = REPORT_DIR / "metrics"

BEST_MODEL_PATH = (
    MODEL_DIR / "mobilenet_best.keras"
)

FINAL_MODEL_PATH = (
    MODEL_DIR / "mobilenet_final.keras"
)

BACKUP_DIR = (
    MODEL_DIR / "mobilenet_training_backup"
)

HISTORY_PATH = (
    METRICS_DIR / "mobilenet_history.csv"
)

SUMMARY_PATH = (
    METRICS_DIR / "mobilenet_training_summary.txt"
)

CLASS_NAMES_PATH = (
    MODEL_DIR / "class_names.json"
)


# =========================================
# Create Output Directories
# =========================================

def create_output_directories():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


# =========================================
# Data Augmentation
# =========================================

def build_data_augmentation():
    """
    Create lightweight augmentation for
    MobileNetV2 training.

    Augmentation is applied only to the
    training dataset.
    """

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip(
                "horizontal"
            ),

            tf.keras.layers.RandomRotation(
                0.08
            ),

            tf.keras.layers.RandomZoom(
                0.10
            ),

            tf.keras.layers.RandomTranslation(
                height_factor=0.05,
                width_factor=0.05,
            ),

            tf.keras.layers.RandomContrast(
                0.10
            ),
        ],
        name="mobilenet_data_augmentation",
    )


# =========================================
# Apply Training Augmentation
# =========================================

def apply_training_augmentation(
    train_dataset,
):
    """
    Apply augmentation to training images
    while leaving labels unchanged.
    """

    augmentation = (
        build_data_augmentation()
    )

    def augment_batch(
        images,
        labels,
    ):

        images = augmentation(
            images,
            training=True,
        )

        return images, labels

    train_dataset = train_dataset.map(
        augment_batch,
        num_parallel_calls=1,
    )

    train_dataset = train_dataset.prefetch(
        1
    )

    return train_dataset


# =========================================
# Callbacks
# =========================================

def create_callbacks():
    """
    Create callbacks for MobileNetV2
    transfer learning.

    BackupAndRestore allows interrupted
    training to resume automatically.

    ModelCheckpoint stores the best model
    according to validation loss.

    EarlyStopping prevents unnecessary
    training after validation performance
    stops improving.

    ReduceLROnPlateau lowers the learning
    rate when validation loss stalls.
    """

    backup_restore = (
        tf.keras.callbacks.BackupAndRestore(
            backup_dir=BACKUP_DIR,
            save_freq="epoch",
            delete_checkpoint=False,
        )
    )

    model_checkpoint = (
        tf.keras.callbacks.ModelCheckpoint(
            filepath=BEST_MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        )
    )

    early_stopping = (
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            mode="min",
            verbose=1,
        )
    )

    reduce_lr = (
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            mode="min",
            verbose=1,
        )
    )

    return [
        backup_restore,
        model_checkpoint,
        early_stopping,
        reduce_lr,
    ]


# =========================================
# Save Class Names
# =========================================

def save_class_names(
    class_names,
):

    with open(
        CLASS_NAMES_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            class_names,
            file,
            indent=4,
        )

    print(
        f"Class names saved to: "
        f"{CLASS_NAMES_PATH}"
    )


# =========================================
# Count Parameters
# =========================================

def print_parameter_counts(
    model,
):

    total_parameters = (
        model.count_params()
    )

    trainable_parameters = sum(
        tf.keras.backend.count_params(
            weight
        )
        for weight
        in model.trainable_weights
    )

    frozen_parameters = sum(
        tf.keras.backend.count_params(
            weight
        )
        for weight
        in model.non_trainable_weights
    )

    print(
        f"Total Parameters     : "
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


# =========================================
# Save Training History
# =========================================

def save_training_history(
    history,
):

    history_df = pd.DataFrame(
        history.history
    )

    history_df.index += 1

    history_df.index.name = "epoch"

    history_df.to_csv(
        HISTORY_PATH
    )

    print(
        f"Training history saved to: "
        f"{HISTORY_PATH}"
    )


# =========================================
# Plot Training History
# =========================================

def plot_training_history(
    history,
):

    history_data = history.history

    # -------------------------------------
    # Accuracy
    # -------------------------------------

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        history_data["accuracy"],
        label="Training Accuracy",
    )

    plt.plot(
        history_data["val_accuracy"],
        label="Validation Accuracy",
    )

    plt.title(
        "RecycleVision MobileNetV2 - Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    accuracy_path = (
        FIGURE_DIR
        / "mobilenet_accuracy.png"
    )

    plt.savefig(
        accuracy_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # -------------------------------------
    # Loss
    # -------------------------------------

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        history_data["loss"],
        label="Training Loss",
    )

    plt.plot(
        history_data["val_loss"],
        label="Validation Loss",
    )

    plt.title(
        "RecycleVision MobileNetV2 - Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    loss_path = (
        FIGURE_DIR
        / "mobilenet_loss.png"
    )

    plt.savefig(
        loss_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Accuracy plot saved to: "
        f"{accuracy_path}"
    )

    print(
        f"Loss plot saved to: "
        f"{loss_path}"
    )


# =========================================
# Save Training Summary
# =========================================

def save_training_summary(
    history,
):

    history_data = history.history

    epochs_completed = len(
        history_data["loss"]
    )

    best_epoch_index = (
        history_data["val_loss"]
        .index(
            min(
                history_data["val_loss"]
            )
        )
    )

    best_epoch = (
        best_epoch_index + 1
    )

    best_val_loss = (
        history_data["val_loss"][
            best_epoch_index
        ]
    )

    best_val_accuracy = (
        history_data["val_accuracy"][
            best_epoch_index
        ]
    )

    final_train_accuracy = (
        history_data["accuracy"][-1]
    )

    final_val_accuracy = (
        history_data["val_accuracy"][-1]
    )

    summary = f"""
======================================================================
RECYCLEVISION MOBILENETV2 TRAINING SUMMARY
======================================================================

Training Stage            : Transfer Learning - Frozen Backbone

Epochs Requested          : {EPOCHS}
Epochs Completed          : {epochs_completed}

Best Epoch                : {best_epoch}
Best Validation Loss      : {best_val_loss:.4f}
Validation Accuracy
at Best Loss              : {best_val_accuracy:.4f}

Final Training Accuracy   : {final_train_accuracy:.4f}
Final Validation Accuracy : {final_val_accuracy:.4f}

Best Model:
{BEST_MODEL_PATH}

Final Model:
{FINAL_MODEL_PATH}

======================================================================
"""

    SUMMARY_PATH.write_text(
        summary.strip(),
        encoding="utf-8",
    )

    print(summary)


# =========================================
# Main
# =========================================

def main():

    print("=" * 70)
    print(
        "RECYCLEVISION MOBILENETV2 "
        "TRANSFER LEARNING"
    )
    print("=" * 70)

    create_output_directories()

    # -------------------------------------
    # Load Datasets
    # -------------------------------------

    print(
        "\nLoading TensorFlow datasets..."
    )

    (
        train_dataset,
        validation_dataset,
        _,
        class_names,
    ) = load_datasets()

    print(
        f"Classes loaded: "
        f"{len(class_names)}"
    )

    # -------------------------------------
    # Apply Training Augmentation
    # -------------------------------------

    print(
        "\nApplying training augmentation..."
    )

    train_dataset = (
        apply_training_augmentation(
            train_dataset
        )
    )

    print(
        "Training augmentation enabled."
    )

    # -------------------------------------
    # Load Class Weights
    # -------------------------------------

    print(
        "\nLoading class weights..."
    )

    class_weights = (
        get_class_weights()
    )

    for class_index, weight in (
        class_weights.items()
    ):

        print(
            f"Class {class_index:>2}: "
            f"{weight:.4f}"
        )

    # -------------------------------------
    # Build MobileNetV2
    # -------------------------------------

    print(
        "\nBuilding MobileNetV2 model..."
    )

    model = (
        build_mobilenet_model()
    )

    model = compile_model(
        model
    )

    print(
        "\nMODEL PARAMETERS"
    )

    print("-" * 70)

    print_parameter_counts(
        model
    )

    # -------------------------------------
    # Save Class Names
    # -------------------------------------

    save_class_names(
        class_names
    )

    # -------------------------------------
    # Callbacks
    # -------------------------------------

    callbacks = (
        create_callbacks()
    )

    # -------------------------------------
    # Train
    # -------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "MOBILENETV2 TRAINING STARTED"
    )

    print("=" * 70)

    print(
        "\nBackbone Status : FROZEN"
    )

    print(
        f"Maximum Epochs  : {EPOCHS}"
    )

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # -------------------------------------
    # Save Final Restored Model
    # -------------------------------------

    model.save(
        FINAL_MODEL_PATH
    )

    print(
        f"\nFinal model saved to: "
        f"{FINAL_MODEL_PATH}"
    )

    # -------------------------------------
    # Reports
    # -------------------------------------

    save_training_history(
        history
    )

    plot_training_history(
        history
    )

    save_training_summary(
        history
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "MOBILENETV2 TRAINING COMPLETE"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()