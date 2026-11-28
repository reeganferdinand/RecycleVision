"""
=========================================
Module Name : fine_tune_mobilenet.py

Purpose:
Fine-tune the trained RecycleVision
MobileNetV2 transfer-learning model by
unfreezing the upper layers of the
pretrained backbone.

Project:
RecycleVision - Garbage Image
Classification Using Deep Learning
=========================================
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

from src.preprocessing.data_loader import (
    load_datasets,
)

from src.preprocessing.class_weights import (
    get_class_weights,
)


# =========================================
# Configuration
# =========================================

INITIAL_MODEL_PATH = (
    Path("saved_models")
    / "mobilenet_best.keras"
)

BEST_MODEL_PATH = (
    Path("saved_models")
    / "mobilenet_finetuned_best.keras"
)

FINAL_MODEL_PATH = (
    Path("saved_models")
    / "mobilenet_finetuned_final.keras"
)

REPORT_DIR = Path("reports")

FIGURE_DIR = (
    REPORT_DIR / "figures"
)

METRICS_DIR = (
    REPORT_DIR / "metrics"
)

HISTORY_PATH = (
    METRICS_DIR
    / "mobilenet_finetuned_history.csv"
)

SUMMARY_PATH = (
    METRICS_DIR
    / "mobilenet_finetuned_training_summary.txt"
)


# =========================================
# Fine-Tuning Configuration
# =========================================

FINE_TUNE_EPOCHS = 15

LEARNING_RATE = 1e-5

# Number of upper MobileNetV2 layers
# that will be considered for fine-tuning.
UNFREEZE_LAST_N = 30


# =========================================
# Create Output Directories
# =========================================

def create_output_directories():

    BEST_MODEL_PATH.parent.mkdir(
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
# Load Trained MobileNetV2
# =========================================

def load_trained_model():

    if not INITIAL_MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Trained MobileNetV2 model "
            f"not found:\n"
            f"{INITIAL_MODEL_PATH}"
        )

    print(
        "\nLoading trained MobileNetV2 model:"
    )

    print(
        INITIAL_MODEL_PATH
    )

    model = tf.keras.models.load_model(
        INITIAL_MODEL_PATH
    )

    print(
        "Model loaded successfully."
    )

    return model


# =========================================
# Find MobileNetV2 Backbone
# =========================================

def find_backbone(model):
    """
    Locate the MobileNetV2 backbone inside
    the complete RecycleVision model.
    """

    for layer in model.layers:

        if isinstance(
            layer,
            tf.keras.Model,
        ):

            if (
                "mobilenetv2"
                in layer.name.lower()
            ):

                return layer

    raise ValueError(
        "MobileNetV2 backbone could not "
        "be located inside the model."
    )


# =========================================
# Configure Fine-Tuning
# =========================================

def configure_fine_tuning(
    model,
    backbone,
):
    """
    Unfreeze only the upper portion of the
    MobileNetV2 backbone.

    BatchNormalization layers remain frozen
    for stable fine-tuning with a relatively
    small dataset and batch size.
    """

    print(
        "\nConfiguring backbone "
        "for fine-tuning..."
    )

    # Allow the backbone to contain
    # trainable layers.
    backbone.trainable = True

    total_backbone_layers = len(
        backbone.layers
    )

    fine_tune_start = max(
        0,
        total_backbone_layers
        - UNFREEZE_LAST_N,
    )

    for index, layer in enumerate(
        backbone.layers
    ):

        # Freeze all lower layers.
        if index < fine_tune_start:

            layer.trainable = False

        else:

            # BatchNormalization layers
            # remain frozen.
            if isinstance(
                layer,
                tf.keras.layers.BatchNormalization,
            ):

                layer.trainable = False

            else:

                layer.trainable = True

    trainable_backbone_layers = sum(
        1
        for layer in backbone.layers
        if layer.trainable
    )

    frozen_backbone_layers = (
        total_backbone_layers
        - trainable_backbone_layers
    )

    print(
        f"Backbone Name              : "
        f"{backbone.name}"
    )

    print(
        f"Total Backbone Layers      : "
        f"{total_backbone_layers}"
    )

    print(
        f"Fine-Tune Region           : "
        f"Last {UNFREEZE_LAST_N} layers"
    )

    print(
        f"Trainable Backbone Layers  : "
        f"{trainable_backbone_layers}"
    )

    print(
        f"Frozen Backbone Layers     : "
        f"{frozen_backbone_layers}"
    )

    return model


# =========================================
# Compile Fine-Tuning Model
# =========================================

def compile_finetuning_model(model):

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    )

    model.compile(
        optimizer=optimizer,
        loss=(
            tf.keras.losses
            .SparseCategoricalCrossentropy()
        ),
        metrics=[
            "accuracy",
        ],
    )

    return model


# =========================================
# Model Parameter Statistics
# =========================================

def print_parameter_statistics(model):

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

    frozen_parameters = (
        total_parameters
        - trainable_parameters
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


# =========================================
# Callbacks
# =========================================

def create_callbacks():

    early_stopping = (
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        )
    )

    model_checkpoint = (
        tf.keras.callbacks.ModelCheckpoint(
            filepath=BEST_MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        )
    )

    reduce_lr = (
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        )
    )

    return [
        early_stopping,
        model_checkpoint,
        reduce_lr,
    ]


# =========================================
# Save Training History
# =========================================

def save_training_history(history):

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

def plot_training_history(history):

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
        "RecycleVision MobileNetV2 "
        "Fine-Tuning - Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    accuracy_path = (
        FIGURE_DIR
        / "mobilenet_finetuned_accuracy.png"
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
        "RecycleVision MobileNetV2 "
        "Fine-Tuning - Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    loss_path = (
        FIGURE_DIR
        / "mobilenet_finetuned_loss.png"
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
    backbone,
):

    history_data = history.history

    epochs_completed = len(
        history_data["loss"]
    )

    best_epoch = (
        history_data["val_loss"]
        .index(
            min(
                history_data["val_loss"]
            )
        )
        + 1
    )

    best_val_loss = min(
        history_data["val_loss"]
    )

    best_val_accuracy = (
        history_data["val_accuracy"][
            best_epoch - 1
        ]
    )

    final_train_accuracy = (
        history_data["accuracy"][-1]
    )

    final_val_accuracy = (
        history_data["val_accuracy"][-1]
    )

    trainable_backbone_layers = sum(
        1
        for layer in backbone.layers
        if layer.trainable
    )

    summary = f"""
======================================================================
RECYCLEVISION MOBILENETV2 FINE-TUNING SUMMARY
======================================================================

Training Stage            : MobileNetV2 Fine-Tuning

Starting Model:
{INITIAL_MODEL_PATH}

Fine-Tuning Configuration
----------------------------------------------------------------------
Backbone                   : {backbone.name}
Fine-Tune Region           : Last {UNFREEZE_LAST_N} layers
Trainable Backbone Layers  : {trainable_backbone_layers}
Initial Learning Rate      : {LEARNING_RATE}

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
        "FINE-TUNING"
    )

    print("=" * 70)

    create_output_directories()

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
    # Class weights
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
    # Load trained model
    # -------------------------------------

    model = load_trained_model()

    # -------------------------------------
    # Locate backbone
    # -------------------------------------

    backbone = find_backbone(
        model
    )

    print(
        f"\nMobileNetV2 backbone found: "
        f"{backbone.name}"
    )

    # -------------------------------------
    # Configure fine-tuning
    # -------------------------------------

    model = configure_fine_tuning(
        model,
        backbone,
    )

    # -------------------------------------
    # Recompile
    # -------------------------------------

    model = compile_finetuning_model(
        model
    )

    print_parameter_statistics(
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

    print(
        "\n" + "=" * 70
    )

    print(
        "MOBILENETV2 FINE-TUNING STARTED"
    )

    print("=" * 70)

    print(
        f"\nStarting Model    : "
        f"{INITIAL_MODEL_PATH}"
    )

    print(
        f"Fine-Tune Epochs : "
        f"{FINE_TUNE_EPOCHS}"
    )

    print(
        f"Learning Rate    : "
        f"{LEARNING_RATE}"
    )

    print(
        f"Unfreeze Region  : "
        f"Last {UNFREEZE_LAST_N} "
        f"backbone layers"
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
        f"\nFinal fine-tuned model "
        f"saved to: "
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
        history,
        backbone,
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "MOBILENETV2 FINE-TUNING COMPLETE"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()