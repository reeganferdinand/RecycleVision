"""
=========================================
Module Name : fine_tune_efficientnet.py

Purpose:
Fine-tune the trained EfficientNetB0
transfer-learning model for improved
RecycleVision image classification.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

import os
from pathlib import Path

# Reduce TensorFlow console noise
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

from src.preprocessing.data_loader import load_datasets
from src.preprocessing.data_augmentation import (
    create_augmentation_pipeline,
)
from src.preprocessing.class_weights import (
    get_class_weights,
)


# =========================================
# Configuration
# =========================================

MODEL_PATH = Path(
    "saved_models/efficientnet_best.keras"
)

BEST_MODEL_PATH = Path(
    "saved_models/efficientnet_finetuned_best.keras"
)

FINAL_MODEL_PATH = Path(
    "saved_models/efficientnet_finetuned_final.keras"
)

HISTORY_PATH = Path(
    "reports/metrics/efficientnet_finetuned_history.csv"
)

SUMMARY_PATH = Path(
    "reports/metrics/efficientnet_finetuned_training_summary.txt"
)

ACCURACY_PLOT_PATH = Path(
    "reports/figures/efficientnet_finetuned_accuracy.png"
)

LOSS_PLOT_PATH = Path(
    "reports/figures/efficientnet_finetuned_loss.png"
)

FINE_TUNE_EPOCHS = 15

INITIAL_LEARNING_RATE = 1e-5

FINE_TUNE_LAYERS = 30


# =========================================
# Prepare Output Directories
# =========================================

def create_output_directories():
    """
    Create required output directories.
    """

    Path("saved_models").mkdir(
        parents=True,
        exist_ok=True,
    )

    Path("reports/metrics").mkdir(
        parents=True,
        exist_ok=True,
    )

    Path("reports/figures").mkdir(
        parents=True,
        exist_ok=True,
    )


# =========================================
# Apply Training Augmentation
# =========================================

def apply_training_augmentation(
    train_dataset,
):
    """
    Apply augmentation only to the
    training dataset.
    """

    augmentation = (
        create_augmentation_pipeline()
    )

    def augment_batch(images, labels):

        images = augmentation(
            images,
            training=True,
        )

        images = tf.clip_by_value(
            images,
            0.0,
            255.0,
        )

        return images, labels

    train_dataset = train_dataset.map(
        augment_batch,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    train_dataset = train_dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return train_dataset


# =========================================
# Find EfficientNet Backbone
# =========================================

def find_efficientnet_backbone(model):
    """
    Locate the EfficientNetB0 backbone
    inside the trained Keras model.
    """

    for layer in model.layers:

        if "efficientnet" in layer.name.lower():

            if isinstance(
                layer,
                tf.keras.Model,
            ):
                return layer

    raise ValueError(
        "EfficientNetB0 backbone could not "
        "be found inside the model."
    )


# =========================================
# Configure Fine-Tuning
# =========================================

def configure_fine_tuning(
    model,
    backbone,
):
    """
    Unfreeze the final region of the
    EfficientNetB0 backbone.

    BatchNormalization layers remain frozen
    for stable transfer-learning fine-tuning.
    """

    print(
        "\nConfiguring backbone for fine-tuning..."
    )

    backbone.trainable = True

    total_layers = len(
        backbone.layers
    )

    fine_tune_start = max(
        0,
        total_layers - FINE_TUNE_LAYERS,
    )

    # Freeze everything first
    for layer in backbone.layers:
        layer.trainable = False

    # Unfreeze selected final layers
    for layer in backbone.layers[
        fine_tune_start:
    ]:

        # Keep BatchNormalization frozen
        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization,
        ):
            layer.trainable = False

        else:
            layer.trainable = True

    trainable_backbone_layers = sum(
        layer.trainable
        for layer in backbone.layers
    )

    frozen_backbone_layers = (
        total_layers
        - trainable_backbone_layers
    )

    print(
        f"Backbone Name              : "
        f"{backbone.name}"
    )

    print(
        f"Total Backbone Layers      : "
        f"{total_layers}"
    )

    print(
        f"Fine-Tune Region           : "
        f"Last {FINE_TUNE_LAYERS} layers"
    )

    print(
        f"Trainable Backbone Layers  : "
        f"{trainable_backbone_layers}"
    )

    print(
        f"Frozen Backbone Layers     : "
        f"{frozen_backbone_layers}"
    )

    return (
        trainable_backbone_layers,
        frozen_backbone_layers,
    )


# =========================================
# Compile Model
# =========================================

def compile_model(model):
    """
    Compile model using a small learning
    rate suitable for fine-tuning.
    """

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=(
                INITIAL_LEARNING_RATE
            )
        ),
        loss=(
            "sparse_categorical_crossentropy"
        ),
        metrics=["accuracy"],
    )


# =========================================
# Callbacks
# =========================================

def create_callbacks():
    """
    Create fine-tuning callbacks.
    """

    checkpoint = (
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(
                BEST_MODEL_PATH
            ),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        )
    )

    early_stopping = (
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            mode="min",
            restore_best_weights=True,
            verbose=1,
        )
    )

    reduce_lr = (
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            mode="min",
            verbose=1,
        )
    )

    return [
        checkpoint,
        early_stopping,
        reduce_lr,
    ]


# =========================================
# Save Training History
# =========================================

def save_training_history(history):
    """
    Save fine-tuning history to CSV.
    """

    history_df = pd.DataFrame(
        history.history
    )

    history_df.index = (
        history_df.index + 1
    )

    history_df.index.name = "epoch"

    history_df.to_csv(
        HISTORY_PATH
    )

    print(
        f"\nTraining history saved to: "
        f"{HISTORY_PATH}"
    )


# =========================================
# Accuracy Plot
# =========================================

def save_accuracy_plot(history):
    """
    Save training and validation accuracy.
    """

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        history.history["accuracy"],
        label="Training Accuracy",
    )

    plt.plot(
        history.history["val_accuracy"],
        label="Validation Accuracy",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.title(
        "EfficientNetB0 Fine-Tuning Accuracy"
    )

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


# =========================================
# Loss Plot
# =========================================

def save_loss_plot(history):
    """
    Save training and validation loss.
    """

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        history.history["loss"],
        label="Training Loss",
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title(
        "EfficientNetB0 Fine-Tuning Loss"
    )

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


# =========================================
# Training Summary
# =========================================

def create_training_summary(
    history,
    backbone,
    trainable_backbone_layers,
    frozen_backbone_layers,
):
    """
    Generate and save fine-tuning summary.
    """

    history_data = history.history

    epochs_completed = len(
        history_data["loss"]
    )

    best_epoch_index = (
        history_data["val_loss"].index(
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
RECYCLEVISION EFFICIENTNETB0 FINE-TUNING SUMMARY
======================================================================

Training Stage            : EfficientNetB0 Fine-Tuning

Starting Model:
{MODEL_PATH}

Fine-Tuning Configuration
----------------------------------------------------------------------
Backbone                   : {backbone.name}
Fine-Tune Region           : Last {FINE_TUNE_LAYERS} layers
Trainable Backbone Layers  : {trainable_backbone_layers}
Frozen Backbone Layers     : {frozen_backbone_layers}
Initial Learning Rate      : {INITIAL_LEARNING_RATE}

TRAINING
----------------------------------------------------------------------
Epochs Requested           : {FINE_TUNE_EPOCHS}
Epochs Completed           : {epochs_completed}

Best Epoch                 : {best_epoch}
Best Validation Loss       : {best_val_loss:.4f}
Validation Accuracy
at Best Loss               : {best_val_accuracy:.4f}

Final Training Accuracy    : {final_train_accuracy:.4f}
Final Validation Accuracy  : {final_val_accuracy:.4f}

Best Fine-Tuned Model:
{BEST_MODEL_PATH}

Final Fine-Tuned Model:
{FINAL_MODEL_PATH}

======================================================================
"""

    print(summary)

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(summary)

    print(
        f"Training summary saved to: "
        f"{SUMMARY_PATH}"
    )


# =========================================
# Main
# =========================================

def main():

    create_output_directories()

    print("=" * 70)
    print(
        "RECYCLEVISION EFFICIENTNETB0 "
        "FINE-TUNING"
    )
    print("=" * 70)

    # -------------------------------------
    # Load datasets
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
    # Training augmentation
    # -------------------------------------

    print(
        "\nApplying training augmentation..."
    )

    train_dataset = (
        apply_training_augmentation(
            train_dataset
        )
    )

    # -------------------------------------
    # Class weights
    # -------------------------------------

    print(
        "\nLoading class weights..."
    )

    class_weights = (
        get_class_weights()
    )

    for class_index in sorted(
        class_weights.keys()
    ):

        print(
            f"Class {class_index:2d}: "
            f"{class_weights[class_index]:.4f}"
        )

    # -------------------------------------
    # Load trained EfficientNet
    # -------------------------------------

    print(
        "\nLoading trained EfficientNetB0 model:"
    )

    print(
        MODEL_PATH
    )

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print(
        "Model loaded successfully."
    )

    # -------------------------------------
    # Locate backbone
    # -------------------------------------

    backbone = (
        find_efficientnet_backbone(
            model
        )
    )

    print(
        f"\nEfficientNetB0 backbone found: "
        f"{backbone.name}"
    )

    # -------------------------------------
    # Configure fine-tuning
    # -------------------------------------

    (
        trainable_backbone_layers,
        frozen_backbone_layers,
    ) = configure_fine_tuning(
        model,
        backbone,
    )

    # -------------------------------------
    # Parameter counts
    # -------------------------------------

    total_params = model.count_params()

    trainable_params = sum(
        tf.keras.backend.count_params(
            weight
        )
        for weight in model.trainable_weights
    )

    frozen_params = (
        total_params
        - trainable_params
    )

    print(
        f"\nTotal Parameters     : "
        f"{total_params:,}"
    )

    print(
        f"Trainable Parameters : "
        f"{trainable_params:,}"
    )

    print(
        f"Frozen Parameters    : "
        f"{frozen_params:,}"
    )

    # -------------------------------------
    # Compile
    # -------------------------------------

    compile_model(
        model
    )

    # -------------------------------------
    # Callbacks
    # -------------------------------------

    callbacks = (
        create_callbacks()
    )

    # -------------------------------------
    # Fine-tune
    # -------------------------------------

    print("\n" + "=" * 70)

    print(
        "EFFICIENTNETB0 FINE-TUNING STARTED"
    )

    print("=" * 70)

    print(
        f"\nStarting Model    : "
        f"{MODEL_PATH}"
    )

    print(
        f"Fine-Tune Epochs : "
        f"{FINE_TUNE_EPOCHS}"
    )

    print(
        f"Learning Rate    : "
        f"{INITIAL_LEARNING_RATE}"
    )

    print(
        f"Unfreeze Region  : "
        f"Last {FINE_TUNE_LAYERS} backbone layers"
    )

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=FINE_TUNE_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # -------------------------------------
    # Save final restored model
    # -------------------------------------

    model.save(
        FINAL_MODEL_PATH
    )

    print(
        f"\nFinal fine-tuned model saved to: "
        f"{FINAL_MODEL_PATH}"
    )

    # -------------------------------------
    # Reports
    # -------------------------------------

    save_training_history(
        history
    )

    save_accuracy_plot(
        history
    )

    save_loss_plot(
        history
    )

    create_training_summary(
        history,
        backbone,
        trainable_backbone_layers,
        frozen_backbone_layers,
    )

    print("\n" + "=" * 70)

    print(
        "EFFICIENTNETB0 FINE-TUNING COMPLETE"
    )

    print("=" * 70)


# =========================================
# Entry Point
# =========================================

if __name__ == "__main__":
    main()