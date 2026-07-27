Markdown# 🇮🇳 English-to-Hindi Neural Machine Translation (Custom PyTorch Transformer)

A complete, from-scratch implementation of the original Transformer architecture ("Attention Is All You Need", Vaswani et al., 2017) built entirely in PyTorch. 

This project trains an English-to-Hindi translation model using the **IIT Bombay English-Hindi Corpus**. It features advanced deep learning optimizations—including **bfloat16 Mixed Precision**, **Gradient Accumulation**, and a **Custom Warmup Learning Rate Scheduler**—allowing a full-scale Transformer to train efficiently and stably on a single consumer GPU (8GB VRAM).

---

## ✨ Key Features

* **Zero-to-Hero Implementation:** No pre-built `nn.Transformer` layers. The Encoder, Decoder, Multi-Head Attention, Scaled Dot-Product Attention, and Positional Encodings are all written from scratch.
* **Custom Tokenization:** Trains dedicated **SentencePiece (BPE)** models for both English and Hindi with a 20,000 vocabulary size to effectively handle Devanagari sub-word construction.
* **Hardware Optimized Training (8GB VRAM):** 
  * **Mixed Precision (`torch.bfloat16`):** Prevents `NaN` gradient overflow and drastically reduces memory footprint and training time.
  * **Gradient Accumulation:** Achieves the stability of a massive batch size (200) while keeping the physical batch size small (50) to prevent CUDA Out-of-Memory (OOM) errors.
* **Advanced Regularization & Optimization:**
  * Custom `LambdaLR` scheduler with a 4,000-step warmup to prevent early-epoch gradient explosions.
  * `Label Smoothing (0.1)` applied to `CrossEntropyLoss` to prevent model overconfidence and memorization.
* **Robust Inference Mechanism:** Features a custom auto-regressive translation loop with an adjustable **Repetition Penalty** to stop early-stage models from falling into infinite hallucination loops.

---

## 📦 Prerequisites & Installation

This project requires Python 3.8+ and a CUDA-enabled GPU.

```bash
# Clone the repository
git clone [https://github.com/yourusername/en-hi-transformer.git](https://github.com/yourusername/en-hi-transformer.git)
cd en-hi-transformer

# Install dependencies
pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)
pip install datasets sentencepiece tqdm matplotlib numpy
🗄️ Dataset OverviewThis project utilizes the IITB English-Hindi Corpus via Hugging Face's datasets library (cfilt/iitb-english-hindi).Automatically downloads and parses the training split during the first run.Sequences are clamped to a maximum length of 100 tokens for memory efficiency.Raw text is extracted and saved to english.txt and hindi.txt to train the SentencePiece tokenizers.🏗️ Model Architecture & HyperparametersThe model mirrors the classic 2017 architecture with dimensions scaled for consumer hardware:HyperparameterValueDescriptiond_model512The dimension of embeddings and attention layersnum_heads8Number of parallel attention headsd_ff2048Dimension of the Feed-Forward Neural Networksnum_layers6Number of identical Encoder and Decoder blocksdropout0.1Standard dropout applied to attention and FFNsvocab_size20,000Vocab limit for both EN and HI SentencePiece modelsmax_len100Maximum sequence length for Positional EncodingTechnical Note: The masking logic inside the attention blocks utilizes -1e4 instead of float('-inf') to ensure compatibility and mathematical stability when running in bfloat16 mixed precision.🚀 Training SetupThe training loop is explicitly designed to bypass the common "Noisy Plateau" and NaN crashes associated with training Transformers from scratch.1. Optimal Settings for 8GB VRAMPhysical Batch Size: 50Gradient Accumulation Steps: 4Effective Batch Size: 200 (stabilizes gradients and accelerates convergence)Optimizer: Adam (lr=0.0001 to 0.0003, betas=(0.9, 0.98), eps=1e-9)2. CheckpointingThe training loop automatically saves a transformer_checkpoint.pth file every 1,000 batches. This saves the model_state_dict, optimizer_state_dict, and the scheduler_state_dict.If training crashes or you manually stop the kernel, simply re-running the training cell will resume perfectly from the last saved batch.🧠 Inference & TranslationTo translate new sentences, the project includes an auto-regressive translate() function.UsagePython# Assuming the model is loaded in memory
sentence = "Where are you going?"
hindi_translation = translate(sentence, max_len=50, repetition_penalty=1.2)

print(hindi_translation)
# Output: तुम कहाँ जा रहे हो?
Tuning the Repetition PenaltyBecause Greedy Decoding only looks one step ahead, early-stage models often get stuck repeating common phrases. The repetition_penalty mathematically punishes the model for predicting words it has already generated.1.0: No penalty (prone to looping in early epochs).1.1 - 1.3: The sweet spot for clean, grammatically sound translations.1.5+: Aggressive penalty (forces the model to never reuse words, which can break natural grammar).⚠️ Notes on Training BehaviorIf you are training this model yourself, expect the following milestones:Epoch 1-2 (The Babbling Phase): The model will output gibberish, broken Unicode bytes (e.g., à¤), or infinitely loop a single word. It is learning sub-word construction.Epoch 3-4 (The Noisy Plateau): Loss will hover around 4.0. The model will start successfully translating isolated vocabulary (e.g., "India" -> "भारत") but will struggle with grammar and sentence termination (<EOS>).Epoch 5+ (Convergence): Thanks to label smoothing, the loss will permanently plateau between 2.5 and 3.5. Do not force the loss lower, or the model will overfit and memorize the dataset. At this stage, grammar solidifies and the model will properly terminate sentences.🔮 Future RoadmapImplement Beam Search: Replace Greedy Decoding with Beam Search (Width=3 or 5) to explore multiple generation paths simultaneously and improve translation fluency.BLEU / chrF Evaluation: Implement a formal evaluation script using sacrebleu to test against a holdout validation set, replacing Cross-Entropy Loss as the primary success metric.Architectural Modernization: Upgrade the 2017 architecture to 2024 standards by implementing Pre-RMSNorm, SwiGLU activations, and Rotary Positional Embeddings (RoPE).Built with PyTorch.