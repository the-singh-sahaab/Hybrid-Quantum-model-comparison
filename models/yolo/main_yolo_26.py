"""
YOLO Training Script for Apple Leaf Disease Detection
This script trains a YOLOv8 model on your apple leaf dataset
"""

from ultralytics import YOLO
import torch
import os
from pathlib import Path

# Configuration
class Config:
    # Path to your data.yaml file
    DATA_YAML = "/cabinfs/home/user1/Rahul_project/project_apple_roboflow/appleleaf/data.yaml"  # Update this path to your actual data.yaml location
    
    # Model selection - choose one:
    # 'yolov8n.pt' - Nano (fastest, least accurate)
    # 'yolov8s.pt' - Small (good balance)
    # 'yolov8m.pt' - Medium (better accuracy)
    # 'yolov8l.pt' - Large (high accuracy)
    # 'yolov8x.pt' - Extra Large (best accuracy, slowest)
    MODEL = 'yolo26l-cls.pt' # or yolo26l.pt
    
    # Training parameters
    EPOCHS = 100
    BATCH_SIZE = 16  # Adjust based on your GPU memory
    IMAGE_SIZE = 640
    
    # Training settings
    PATIENCE = 50  # Early stopping patience
    DEVICE = 0 if torch.cuda.is_available() else 'cpu'  # Use GPU if available
    WORKERS = 8  # Number of dataloader workers
    
    # Output directory
    PROJECT_NAME = 'apple_leaf_detection'
    EXPERIMENT_NAME = 'train'
    
    # Optimizer settings
    OPTIMIZER = 'SGD'  # Options: 'SGD', 'Adam', 'AdamW'
    LEARNING_RATE = 0.01
    
    # Augmentation (set to False for less aggressive augmentation)
    AUGMENT = True


def check_environment():
    """Check if required packages are installed and GPU is available"""
    print("=" * 50)
    print("Environment Check")
    print("=" * 50)
    
    # Check PyTorch and CUDA
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print("=" * 50)
    print()


def train_model(config):
    """Train the YOLO model"""
    
    # Check if data.yaml exists
    if not os.path.exists(config.DATA_YAML):
        raise FileNotFoundError(f"data.yaml not found at {config.DATA_YAML}")
    
    print("=" * 50)
    print("Starting YOLO Training")
    print("=" * 50)
    print(f"Model: {config.MODEL}")
    print(f"Dataset: {config.DATA_YAML}")
    print(f"Epochs: {config.EPOCHS}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Image size: {config.IMAGE_SIZE}")
    print(f"Device: {config.DEVICE}")
    print("=" * 50)
    print()
    
    # Load a pretrained model
    model = YOLO(config.MODEL)
    
    # Train the model
    results = model.train(
        data=config.DATA_YAML,
        epochs=config.EPOCHS,
        imgsz=config.IMAGE_SIZE,
        batch=config.BATCH_SIZE,
        device=config.DEVICE,
        workers=config.WORKERS,
        patience=config.PATIENCE,
        project=config.PROJECT_NAME,
        name=config.EXPERIMENT_NAME,
        optimizer=config.OPTIMIZER,
        lr0=config.LEARNING_RATE,
        augment=config.AUGMENT,
        
        # Additional useful parameters
        save=True,  # Save checkpoints
        save_period=10,  # Save checkpoint every N epochs
        pretrained=True,  # Use pretrained weights
        verbose=True,  # Verbose output
        plots=True,  # Save plots
        
        # Performance optimization
        cache=False,  # Set to True if you have enough RAM (caches images)
        rect=False,  # Rectangular training
        cos_lr=True,  # Cosine learning rate scheduler
        close_mosaic=10,  # Disable mosaic augmentation for final epochs
    )
    
    print()
    print("=" * 50)
    print("Training Complete!")
    print("=" * 50)
    print(f"Results saved to: {config.PROJECT_NAME}/{config.EXPERIMENT_NAME}")
    print("=" * 50)
    
    return model, results


def validate_model(model, config):
    """Validate the trained model"""
    print()
    print("=" * 50)
    print("Validating Model")
    print("=" * 50)
    
    metrics = model.val(
        data=config.DATA_YAML,
        imgsz=config.IMAGE_SIZE,
        batch=config.BATCH_SIZE,
        device=config.DEVICE,
    )
    
    print()
    print("Validation Metrics:")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print("=" * 50)
    
    return metrics


def export_model(model, config):
    """Export the model to different formats"""
    print()
    print("=" * 50)
    print("Exporting Model")
    print("=" * 50)
    
    # Export to ONNX format (useful for deployment)
    try:
        model.export(format='onnx', imgsz=config.IMAGE_SIZE)
        print("Model exported to ONNX format")
    except Exception as e:
        print(f"ONNX export failed: {e}")
    
    print("=" * 50)


def main():
    """Main training pipeline"""
    # Initialize configuration
    config = Config()
    
    # Check environment
    check_environment()
    
    # Train the model
    model, results = train_model(config)
    
    # Validate the model
    metrics = validate_model(model, config)
    
    # Export the model (optional)
    export_model(model, config)
    
    print()
    print("=" * 50)
    print("All Done! ??")
    print("=" * 50)
    print(f"\nBest model saved at: {config.PROJECT_NAME}/{config.EXPERIMENT_NAME}/weights/best.pt")
    print(f"Last model saved at: {config.PROJECT_NAME}/{config.EXPERIMENT_NAME}/weights/last.pt")
    print("\nTo use your trained model for inference:")
    print(f"  model = YOLO('{config.PROJECT_NAME}/{config.EXPERIMENT_NAME}/weights/best.pt')")
    print("  results = model('path/to/image.jpg')")


if __name__ == "__main__":
    main()