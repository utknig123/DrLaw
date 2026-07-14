# Model B Fine-tuning Pipeline

This folder contains scripts for fine-tuning the Model B critique model (distilgpt2) using LoRA on synthetic legal critique data.

## Quick Start

**IMPORTANT: Run setup first!**

```bash
cd modelBfinetuning
python setup_environment.py
```

This installs all correct dependency versions. Then run:

```bash
python run_pipeline.py
```

## Setup

1. **First time setup (run once):**
```bash
cd modelBfinetuning
python setup_environment.py
```

This installs all compatible versions:
- numpy==1.24.3 (required for torch 2.2.0)
- torch==2.2.0
- transformers==4.45.0
- peft==0.10.0
- accelerate==0.29.0
- datasets==2.14.0

2. **Set environment variables** (create `.env` file):
```env
GROQ_API_KEY=your_groq_api_key
# OR use OpenRouter (your existing code uses OpenRouter)
```

## Usage

### Complete Pipeline

Run all steps at once:
```bash
python run_pipeline.py
```

This will:
1. Skip data generation (uses existing data)
2. Format data for training
3. Train model with LoRA
4. Test the fine-tuned model

### Individual Steps

**Step 1: Generate Synthetic Data** (already done - your code works)
```bash
python generate_synthetic_data.py
```

**Step 2: Format Data**
```bash
python format_data_for_training.py
```

**Step 3: Train Model**
```bash
python train_lora.py --epochs 3 --batch_size 4 --learning_rate 5e-4
```

**Step 4: Test Model**
```bash
python test_finetuned_model.py
```

## Integration with Main App

The main app (`backend/app.py`) automatically uses the fine-tuned model if it exists at:
```
modelBfinetuning/models/distilgpt2-critique-lora/final/
```

If not found, it falls back to base `distilgpt2` model.

## File Structure

```
modelBfinetuning/
├── README.md
├── requirements.txt              # Exact compatible versions
├── setup_environment.py         # Run this FIRST to setup dependencies
├── run_pipeline.py               # Complete pipeline
├── generate_synthetic_data.py   # Generate 1k examples (your working code)
├── format_data_for_training.py   # Format data for training
├── train_lora.py                 # LoRA fine-tuning script
├── test_finetuned_model.py      # Test fine-tuned model
├── data/                         # Generated data
│   ├── synthetic_critique_data.json
│   └── formatted_training_data.json
└── models/                       # Trained models
    └── distilgpt2-critique-lora/
        └── final/
```

## Training Details

- **Base Model**: distilgpt2 (~82M parameters)
- **Method**: LoRA (Low-Rank Adaptation)
- **LoRA Config**:
  - Rank (r): 16
  - Alpha: 32
  - Target modules: c_attn
  - Dropout: 0.05
- **Training**: 3 epochs, batch size 4, learning rate 5e-4
- **Expected Training Time**: ~30-60 minutes on CPU

## Troubleshooting

If you see dependency errors:
1. Run `python setup_environment.py` again
2. Make sure you're in the correct virtual environment
3. Check that numpy==1.24.3 is installed (not 2.x)

## Notes

- The fine-tuned model is merged after training for faster inference
- Training can be done on CPU (slower) or GPU (faster)
- All generated data is saved locally for reuse
