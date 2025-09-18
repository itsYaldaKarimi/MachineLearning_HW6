# Knowledge Distillation using Contrastive Learning

This project implements knowledge distillation from a large monolingual model to a smaller multilingual model using contrastive learning, specifically leveraging the CLIP model loss.

## Project Overview

The project aims to distill knowledge from a large teacher model (EVA02-E-14-plus) into a smaller student model (smaller-LaBSE) using a paired English-Persian dataset. The implementation uses contrastive learning with CLIP loss to align embeddings in a shared space.

## Key Features

- **Knowledge Distillation**: Transfer knowledge from teacher to student model
- **Contrastive Learning**: Use CLIP loss for embedding alignment
- **Multilingual Support**: English-Persian text pairs
- **Custom Architecture**: Linear projection layers with Swish activation
- **High Performance**: Achieves 93%+ accuracy on validation set

## Architecture

### Teacher Model (Reference)
- **Model**: EVA02-E-14-plus
- **Purpose**: Generate reference embeddings for English text
- **Frozen**: All parameters are frozen during training

### Student Model (Candidate)
- **Model**: smaller-LaBSE
- **Purpose**: Learn to generate embeddings similar to teacher
- **Trainable**: Projection layers and final layers are trainable

### Key Components

1. **LinearProjection**: Custom projection layer with:
   - Swish activation function
   - Batch normalization
   - Dropout for regularization
   - Residual connections
   - Layer normalization

2. **Contrastive Loss**: Symmetric cross-entropy loss between teacher and student embeddings

3. **Temperature Scaling**: Learnable temperature parameter for loss scaling

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Training

```python
python train.py --config config.yaml
```

### Evaluation

```python
python evaluate.py --model_path best_model.pth
```

### Configuration

Edit `config.yaml` to modify training parameters:

```yaml
device: "cuda:0"
teacher_model: "EVA02-E-14-plus"
student_model: "setu4993/smaller-LaBSE"
batch_size: 128
learning_rate: 1e-4
epochs: 5
temperature: 20
dropout: 0.05
```

## Dataset

The project uses paired English-Persian text data:
- **Training**: 60,000 pairs
- **Validation**: 20,000 pairs
- **Format**: CSV with 'en' and 'fa' columns

## Results

- **Training Accuracy**: 97.5%
- **Validation Accuracy**: 93.3%
- **Training Loss**: 0.0045
- **Validation Loss**: 0.0053

## Technical Details

### Contrastive Learning
The model uses contrastive learning to align embeddings:
- Positive pairs: Matching English-Persian translations
- Negative pairs: Non-matching combinations within batch
- Loss: Symmetric cross-entropy with temperature scaling

### Knowledge Distillation Process
1. Teacher model generates reference embeddings
2. Student model learns to match teacher embeddings
3. Contrastive loss ensures alignment
4. Temperature parameter controls similarity sharpness

### Model Architecture
- **Input**: Tokenized text sequences
- **Encoder**: Pre-trained transformer models
- **Projection**: Custom linear layers with activations
- **Output**: Normalized embeddings for similarity computation

## Files Structure

```
├── README.md
├── requirements.txt
├── config.yaml
├── train.py
├── evaluate.py
├── models/
│   ├── __init__.py
│   ├── clip_model.py
│   ├── projection.py
│   └── utils.py
├── data/
│   ├── __init__.py
│   ├── dataset.py
│   └── preprocessing.py
├── training/
│   ├── __init__.py
│   ├── trainer.py
│   └── loss.py
└── notebooks/
    └── analysis.ipynb
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

MIT License - see LICENSE file for details

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{knowledge_distillation_clip,
  title={Knowledge Distillation using Contrastive Learning},
  author={Yalda Karimi},
  year={2024},
  url={https://github.com/itsYaldaKarimi/MachineLearning_HW6}
}
```
