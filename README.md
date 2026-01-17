# Cats vs Dogs Image Classifier (Transfer Learning)

End-to-end computer vision project using PyTorch and pretrained ResNet18.

## Features

- Real-world image dataset
- Data augmentation
- Transfer learning (ResNet18)
- GPU training support
- Validation accuracy tracking
- Model checkpoint saving
- Inference on new images

## Model

- Backbone: ResNet18 (ImageNet pretrained)
- Fine-tuned last convolution block and classifier

## Performance

- Validation Accuracy: ~98.6%

## Dataset

Dataset used: Kaggle Dogs vs Cats dataset  
Images are NOT included in this repository.

Expected folder structure:

train/
├── cats/
└── dogs/

test/
├── cats/
└── dogs/

### Predict on new image
Edit image path inside predict.py and run:

## Notes
This project demonstrates full computer vision pipeline:
dataset handling,augmentation,transfer learning , training, validation and inference.