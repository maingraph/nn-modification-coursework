"""
Weight pruning module using tensorflow_model_optimization.

Implements magnitude-based structured pruning with configurable sparsity levels.
"""
import argparse
import tensorflow as tf
import tensorflow_model_optimization as tfmot
from edge_mvp.data import load_mnist


def prune_model(model, sparsity=0.5, epochs=1, limit_train=10000, limit_val=2000):
    """
    Apply magnitude-based pruning to a Keras model.
    
    Args:
        model: Keras model to prune
        sparsity: Target sparsity level (0.0 to 1.0)
        epochs: Number of fine-tuning epochs after pruning
        limit_train: Number of training samples for fine-tuning
        limit_val: Number of validation samples
    
    Returns:
        Pruned and fine-tuned Keras model
    """
    # Load data for fine-tuning
    (x_train, y_train), (x_val, y_val) = load_mnist(
        limit_train=limit_train, 
        limit_val=limit_val
    )
    
    # Define pruning schedule
    pruning_params = {
        'pruning_schedule': tfmot.sparsity.keras.ConstantSparsity(
            target_sparsity=sparsity,
            begin_step=0,
            frequency=100
        )
    }
    
    # Apply pruning to all layers
    model_for_pruning = tfmot.sparsity.keras.prune_low_magnitude(
        model, 
        **pruning_params
    )
    
    # Recompile with same settings as original
    model_for_pruning.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Fine-tune with pruning
    callbacks = [
        tfmot.sparsity.keras.UpdatePruningStep(),
    ]
    
    print(f"Fine-tuning pruned model (sparsity={sparsity}) for {epochs} epoch(s)...")
    model_for_pruning.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=128,
        callbacks=callbacks,
        verbose=2
    )
    
    # Strip pruning wrappers to get final model
    model_pruned = tfmot.sparsity.keras.strip_pruning(model_for_pruning)
    
    return model_pruned


def main():
    p = argparse.ArgumentParser(description="Apply weight pruning to a Keras model")
    p.add_argument("--in", dest="in_path", required=True, 
                   help="Input Keras model path (.keras)")
    p.add_argument("--out", dest="out_path", required=True, 
                   help="Output pruned model path (.keras)")
    p.add_argument("--sparsity", type=float, default=0.5, 
                   help="Target sparsity (0.0-1.0, default: 0.5)")
    p.add_argument("--epochs", type=int, default=1, 
                   help="Fine-tuning epochs (default: 1)")
    p.add_argument("--limit-train", type=int, default=10000,
                   help="Training samples for fine-tuning")
    p.add_argument("--limit-val", type=int, default=2000,
                   help="Validation samples")
    args = p.parse_args()
    
    # Validate sparsity
    if not 0.0 <= args.sparsity <= 1.0:
        raise ValueError("Sparsity must be between 0.0 and 1.0")
    
    # Load original model
    print(f"Loading model from: {args.in_path}")
    model = tf.keras.models.load_model(args.in_path)
    
    # Apply pruning
    model_pruned = prune_model(
        model, 
        sparsity=args.sparsity,
        epochs=args.epochs,
        limit_train=args.limit_train,
        limit_val=args.limit_val
    )
    
    # Save pruned model
    model_pruned.save(args.out_path)
    print(f"Saved pruned model to: {args.out_path}")
    print(f"Target sparsity: {args.sparsity * 100:.1f}%")


if __name__ == "__main__":
    main()
