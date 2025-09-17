# TinyGPT: Language Models from Scratch

## 🎯 Vision: Reuse TinyTorch for Language Models

**Can we build a complete GPT-style language model using TinyTorch components?** This experiment explores how much of our CNN-focused framework translates to natural language processing.

## 🧠 North Star Goal

**Build a character-level GPT that can generate coherent text after training on simple datasets** (Shakespeare, poetry, or simple stories). Achieve reasonable text generation quality that demonstrates understanding of:

- **Character-level patterns**: Learn to spell words correctly
- **Word-level structure**: Generate valid words and simple grammar  
- **Sentence-level coherence**: Maintain context across multiple tokens
- **Style consistency**: Mimic the training data's writing style

**Target**: Generate 100+ character sequences that are readable and maintain context.

## 🔄 TinyTorch Component Reusability Analysis

### ✅ **Direct Reuse (95% compatible)**
- **Tensor operations**: Matrix multiplication, element-wise ops, broadcasting
- **Dense layers**: Linear transformations for embeddings and projections
- **Activations**: ReLU, Sigmoid, Tanh, Softmax for attention and output
- **Training infrastructure**: Trainer, loss functions, optimizers (Adam)
- **DataLoader**: Batch processing, shuffling for text sequences
- **Performance tools**: FLOPS counting, profiling for transformer analysis

### 🔧 **Adaptable (75% compatible)**
- **Normalization**: LayerNorm instead of BatchNorm for transformers
- **Loss functions**: CrossEntropy works, but need sequence-aware masking
- **Metrics**: Accuracy needs modification for sequence prediction
- **Autograd**: Core gradient computation works, need sequence handling

### ❌ **Need New Implementation**
- **Attention mechanisms**: Self-attention, multi-head attention
- **Positional encoding**: Sinusoidal or learned position embeddings
- **Text tokenization**: Character or subword tokenization
- **Sequence generation**: Autoregressive sampling and decoding
- **Causal masking**: Prevent attention to future tokens

## 📊 Architecture Comparison

### TinyTorch (Vision-focused)
```python
CNN Pipeline: Images → Conv2D → ReLU → Dense → Softmax → Classes
```

### TinyGPT (Language-focused) 
```python
GPT Pipeline: Text → Tokenize → Embed → Transformer → Generate → Text
```

### Shared Foundation
```python
# Both use the same core operations:
- Dense layers (embedding, projection)
- Matrix operations (attention computation)
- Training loops (forward, backward, optimize)
- Batch processing (sequences like images)
```

## 🏗️ Implementation Strategy

### Phase 1: Foundation (Reuse Maximum TinyTorch)
- Character-level tokenization
- Embedding layers using Dense
- Simple feedforward transformer blocks
- Basic text generation

### Phase 2: Transformer Specifics
- Multi-head self-attention
- Positional encoding
- Layer normalization
- Causal masking

### Phase 3: Advanced Features
- Subword tokenization (BPE/WordPiece)
- Advanced sampling strategies
- Fine-tuning capabilities
- Performance optimization

## 🎓 Educational Value

### For Students
- **See ML universality**: Same math powers vision AND language
- **Understand attention**: How transformers process sequences
- **Learn text generation**: Autoregressive modeling and sampling
- **Experience transfer learning**: Apply CNN knowledge to NLP

### For Framework Design
- **Test generality**: Does TinyTorch generalize beyond vision?
- **Identify gaps**: What's missing for sequence modeling?
- **Design insights**: How to build truly general ML frameworks?
- **Architecture lessons**: When to split vs when to unify?

## 🚀 Getting Started

### Quick Test: Character-Level Shakespeare
```python
from tinyGPT.core.tokenizer import CharTokenizer
from tinyGPT.core.models import TinyGPT
from tinyGPT.core.training import LanguageModelTrainer

# Reuse TinyTorch components
tokenizer = CharTokenizer("Shakespeare.txt")
model = TinyGPT(vocab_size=len(tokenizer), d_model=256, n_layers=4)
trainer = LanguageModelTrainer(model, tokenizer)

# Train on Shakespeare
trainer.fit("shakespeare.txt", epochs=20)

# Generate text
generated = model.generate("To be or not to be", max_length=100)
print(generated)
```

## 🤔 Key Questions to Answer

1. **Framework Compatibility**: How much of TinyTorch can we actually reuse?
2. **Performance**: Are transformers too different from CNNs for the same framework?
3. **Educational Clarity**: Does combining vision + language help or hurt learning?
4. **Maintenance**: Is one unified framework better than separate ones?

This experiment will provide concrete answers to guide the future of TinyTorch!