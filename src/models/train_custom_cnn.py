"""
=========================================
Module Name : train_custom_cnn.py

Purpose:
Train or resume the RecycleVision baseline
Custom CNN using prepared TensorFlow
datasets and class weights.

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

from src.models.custom_cnn import (
    build_custom_cnn,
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

TOTAL_EPOCHS = 30

# We completed Epoch 8 previously and the
# best checkpoint was saved at Epoch 8.
INITIAL_EPOCH = 8

RESUME_TRAINING = True

# Best validation loss from previous run.
PREVIOUS_BEST_VAL_LOSS = 1.32018


MODEL_DIR = Path("saved_models")
REPORT_DIR = Path("reports")
FIGURE_DIR = REPORT_DIR / "figures"
METRICS_DIR = REPORT_DIR / "metrics"

BEST_MODEL_PATH = (
    MODEL_DIR / "custom_cnn_best.keras"
)

FINAL_MODEL_PATH = (
    MODEL_DIR / "custom_cnn_final.keras"
)

HISTORY_PATH = (
    METRICS_DIR
    / "custom_cnn_resumed_history.csv"
)

SUMMARY_PATH = (
    METRICS_DIR
    / "custom_cnn_training_summary.txt"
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
# Callbacks
# =========================================

def create_callbacks():
    """
    Create callbacks for resumed training.
    """

    early_stopping = (
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        )
    )

    model_checkpoint = (
        tf.keras.callbacks.ModelCheckpoint(
            filepath=BEST_MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            initial_value_threshold=(
                PREVIOUS_BEST_VAL_LOSS
            ),
            verbose=1,
        )
    )

    reduce_lr = (
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        )
    )

    return [
        early_stopping,
        model_checkpoint,
        reduce_lr,
    ]


# =========================================
# Save Class Names
# =========================================

def save_class_names(class_names):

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
# Load or Build Model
# =========================================

def get_model():
    """
    Resume from the best existing checkpoint
    when available. Otherwise create a new
    Custom CNN.
    """

    if (
        RESUME_TRAINING
        and BEST_MODEL_PATH.exists()
    ):

        print("\n" + "=" * 70)
        print("RESUMING EXISTING CUSTOM CNN")
        print("=" * 70)

        print(
            f"\nLoading checkpoint: "
            f"{BEST_MODEL_PATH}"
        )

        model = tf.keras.models.load_model(
            BEST_MODEL_PATH
        )

        print(
            f"Checkpoint loaded successfully."
        )

        print(
            f"Resuming after Epoch : "
            f"{INITIAL_EPOCH}"
        )

        return model

    print("\n" + "=" * 70)
    print("STARTING NEW CUSTOM CNN")
    print("=" * 70)

    model = build_custom_cnn()

    model = compile_model(
        model
    )

    return model


# =========================================
# Plot Training History
# =========================================

def plot_training_history(history):

    history_data = history.history

    epoch_numbers = range(
        INITIAL_EPOCH + 1,
        INITIAL_EPOCH
        + len(history_data["loss"])
        + 1,
    )

    # -------------------------------------
    # Accuracy
    # -------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        epoch_numbers,
        history_data["accuracy"],
        marker="o",
        label="Training Accuracy",
    )

    plt.plot(
        epoch_numbers,
        history_data["val_accuracy"],
        marker="o",
        label="Validation Accuracy",
    )

    plt.title(
        "RecycleVision Custom CNN - "
        "Resumed Training Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    accuracy_path = (
        FIGURE_DIR
        / "custom_cnn_resumed_accuracy.png"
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

    plt.figure(figsize=(10, 6))

    plt.plot(
        epoch_numbers,
        history_data["loss"],
        marker="o",
        label="Training Loss",
    )

    plt.plot(
        epoch_numbers,
        history_data["val_loss"],
        marker="o",
        label="Validation Loss",
    )

    plt.axhline(
        y=PREVIOUS_BEST_VAL_LOSS,
        linestyle="--",
        label="Previous Best Val Loss",
    )

    plt.title(
        "RecycleVision Custom CNN - "
        "Resumed Training Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    loss_path = (
        FIGURE_DIR
        / "custom_cnn_resumed_loss.png"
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
# Save Training History
# =========================================

def save_training_history(history):

    history_df = pd.DataFrame(
        history.history
    )

    history_df.insert(
        0,
        "epoch",
        range(
            INITIAL_EPOCH + 1,
            INITIAL_EPOCH
            + len(history_df)
            + 1,
        ),
    )

    history_df.to_csv(
        HISTORY_PATH,
        index=False,
    )

    print(
        f"Training history saved to: "
        f"{HISTORY_PATH}"
    )


# =========================================
# Save Training Summary
# =========================================

def save_training_summary(history):

    history_data = history.history

    epochs_this_session = len(
        history_data["loss"]
    )

    total_epoch_reached = (
        INITIAL_EPOCH
        + epochs_this_session
    )

    best_session_index = (
        history_data["val_loss"]
        .index(
            min(
                history_data["val_loss"]
            )
        )
    )

    best_session_epoch = (
        INITIAL_EPOCH
        + best_session_index
        + 1
    )

    best_session_val_loss = min(
        history_data["val_loss"]
    )

    best_session_val_accuracy = (
        history_data["val_accuracy"][
            best_session_index
        ]
    )

    final_train_accuracy = (
        history_data["accuracy"][-1]
    )

    final_val_accuracy = (
        history_data["val_accuracy"][-1]
    )

    overall_best_val_loss = min(
        PREVIOUS_BEST_VAL_LOSS,
        best_session_val_loss,
    )

    summary = f"""
======================================================================
RECYCLEVISION CUSTOM CNN TRAINING SUMMARY
======================================================================

Training Mode             : Resumed Training
Resumed After             : Epoch {INITIAL_EPOCH}
Target Epoch              : {TOTAL_EPOCHS}

Epochs This Session       : {epochs_this_session}
Total Epoch Reached       : {total_epoch_reached}

Previous Best Val Loss    : {PREVIOUS_BEST_VAL_LOSS:.4f}

Best Epoch This Session   : {best_session_epoch}
Best Val Loss This Session: {best_session_val_loss:.4f}
Val Accuracy at Best Loss : {best_session_val_accuracy:.4f}

Overall Best Val Loss     : {overall_best_val_loss:.4f}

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
    print("RECYCLEVISION CUSTOM CNN TRAINING")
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
    # Load / build model
    # -------------------------------------

    model = get_model()

    print(
        f"\nTotal Parameters: "
        f"{model.count_params():,}"
    )

    # -------------------------------------
    # Save class mapping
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

    print("\n" + "=" * 70)
    print("TRAINING STARTED")
    print("=" * 70)

    print(
        f"\nContinuing from Epoch "
        f"{INITIAL_EPOCH + 1}"
    )

    print(
        f"Maximum target Epoch: "
        f"{TOTAL_EPOCHS}\n"
    )

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        initial_epoch=INITIAL_EPOCH,
        epochs=TOTAL_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # -------------------------------------
    # Save final model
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

    print("\n" + "=" * 70)
    print("CUSTOM CNN TRAINING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()