# Knowledge Distillation using Contrastive Learning

This project implements knowledge distillation from a large monolingual model into a smaller multilingual model using contrastive learning, specifically leveraging the CLIP model loss.

## Project Overview

The project demonstrates how to distill knowledge from a teacher model (EVA02-E-14-plus) to a student model (smaller-LaBSE) using contrastive learning on English-Persian paired data. The implementation uses CLIP-style contrastive loss to align embeddings between the two models.

## Key Features

- **Contrastive Learning**: Uses CLIP-style contrastive loss for knowledge distillation
- **Multilingual Support**: Works with English-Persian text pairs
- **Knowledge Distillation**: Transfers knowledge from large teacher to smaller student model
- **Text Normalization**: Comprehensive preprocessing for both English and Persian text
- **Configurable Training**: Flexible configuration system for different experiments

## Project Structure

```
├── src/
│   ├── models/
│   │   ├── __init__.py
│   │   ├── candidate_model.py
│   │   ├── linear_projection.py
│   │   └── swish_activation.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py
│   │   └── loss_functions.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── preprocessing.py
│   │   └── dataset.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── helpers.py
│   │   └── metrics.py
│   └── config/
│       ├── __init__.py
│       └── config.py
├── notebooks/
│   └── knowledge_distillation_demo.ipynb
├── requirements.txt
├── setup.py
└── README.md
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/itsYaldaKarimi/MachineLearning_HW6.git
cd MachineLearning_HW6
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Install the package:
```bash
pip install -e .
```

## Usage

### Basic Usage

```python
from src.config.config import Config
from src.training.trainer import Trainer
from src.data.dataset import create_dataloaders

# Load configuration
config = Config()

# Create dataloaders
train_loader, val_loader = create_dataloaders(config)

# Initialize trainer
trainer = Trainer(config)

# Train the model
trainer.train(train_loader, val_loader)
```

### Configuration

The project uses a flexible configuration system. Key parameters include:

- `batch_size`: Training batch size (default: 128)
- `learning_rate`: Learning rate for optimization (default: 1e-4)
- `epochs`: Number of training epochs (default: 5)
- `temperature`: Temperature scaling for contrastive loss (default: 20)
- `dropout`: Dropout rate (default: 0.05)

## Key Components

### Models

1. **CandidateModel**: The student model that learns from the teacher
2. **LinearProjection**: Projection layer with Swish activation and residual connections
3. **Swish**: Swish activation function implementation

### Training

- **Contrastive Loss**: Implements CLIP-style contrastive learning
- **Knowledge Distillation**: Transfers knowledge from teacher to student
- **Temperature Scaling**: Controls the sharpness of similarity scores

### Data Processing

- **Text Normalization**: Comprehensive preprocessing for English and Persian
- **Tokenization**: Handles variable-length sequences efficiently
- **Batch Processing**: Efficient data loading and preprocessing

## Results

The model achieves:
- Training accuracy: ~97%
- Validation accuracy: ~93%
- Effective knowledge transfer from teacher to student model

## Technical Details

### CLIP Loss Implementation

The project implements a symmetric cross-entropy loss for contrastive learning:

```python
def calc_loss(batch, reference_model, candidate_model, temperature):
    # Generate embeddings
    ref_embeds = reference_model(reference_input)
    cand_embeds = candidate_model(candidate_input)
    
    # Normalize embeddings
    ref_embeds = F.normalize(ref_embeds, p=2, dim=-1)
    cand_embeds = F.normalize(cand_embeds, p=2, dim=-1)
    
    # Compute similarity logits
    logits = torch.matmul(cand_embeds, ref_embeds.t()) * temperature
    
    # Compute symmetric cross-entropy loss
    labels = torch.arange(logits.shape[0], device=device)
    loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2
    
    return loss
```

### Knowledge Distillation Process

1. **Teacher Model**: Large pre-trained model (EVA02-E-14-plus) provides reference embeddings
2. **Student Model**: Smaller model (LaBSE) learns to match teacher embeddings
3. **Contrastive Learning**: Uses CLIP-style loss to align embeddings
4. **Temperature Scaling**: Controls the learning dynamics

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- OpenAI for the CLIP model architecture
- Hugging Face for the transformer models
- The original research on knowledge distillation and contrastive learning
