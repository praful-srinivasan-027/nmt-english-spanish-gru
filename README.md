# Neural Machine Translation with GRU Architectures

This repository contains a technical implementation of a Sequence-to-Sequence (Seq2Seq) model for English-to-Spanish translation. The system is built using PyTorch and leverages Gated Recurrent Units (GRU) to manage temporal dependencies in linguistic data.

## System Architecture

The model architecture is based on the Encoder-Decoder paradigm, specifically optimized for variable-length sequence mapping.



### 1. Encoder (Feature Extraction)
The encoder processes the source sequence into a dense latent representation:
* **Embedding Layer**: Projects token IDs into a 512-dimensional continuous vector space.
* **Recurrent Layer**: A GRU unit processes the embeddings. The implementation utilizes `torch.nn.utils.rnn.pack_padded_sequence` to skip padding tokens during the forward pass, ensuring the hidden state only reflects actual token data.
* **Context Vector**: The final hidden state of the encoder serves as the bridge, initializing the decoder with the condensed semantic meaning of the source sentence.

### 2. Decoder (Generative Modeling)
The decoder functions as a conditional language model:
* **Hidden State Initialization**: Directly consumes the encoder's final state ($h_{n}$).
* **Step-wise Inference**: At each timestep $t$, the decoder accepts the embedding of the previous token and the previous hidden state $h_{t-1}$ to compute the current hidden state $h_t$.
* **Projection Head**: A linear layer maps the 512-dimensional GRU output to the full vocabulary space for logit generation.

## Technical Specifications

### Data Engineering Pipeline
* **Dataset**: Sourced from the `Tatoeba` translation corpus (via Hugging Face `datasets`).
* **Tokenization**: Custom `WordLevel` tokenizer trained via the `tokenizers` library.
* **Special Tokens**:
    * `<s>`: Beginning of sequence.
    * `</s>`: End of sequence.
    * `<pad>`: Padding token for batch alignment.
    * `<unk>`: Out-of-vocabulary token handling.
* **Collation**: A custom batching strategy handles `namedtuple` objects, ensuring tensors are dynamically padded and transferred to the appropriate compute device (CUDA, MPS, or CPU).

### Model Hyperparameters
| Parameter | Value |
| :--- | :--- |
| Embedding Dimension | 512 |
| Hidden Units | 512 |
| Optimizer | Adam |
| Loss Function | CrossEntropy (Ignore Index = Padding) |
| Max Sequence Length | 50 |

## Training and Evaluation

### Training Logic
The model is trained over 50 epochs. The loss function is configured to ignore the `<pad>` index to ensure that gradients are not calculated for non-content tokens, preventing the model from being penalized for padding necessary for batching.

### Inference Pipeline
Translation is performed using a greedy decoding strategy:
1. The input string is tokenized and passed through the encoder.
2. The decoder starts with the `<s>` token and the encoder context.
3. The model iteratively predicts the next token until the `</s>` token is generated or the maximum length is reached.

## Engineering Highlights
* **Packed Sequences**: By packing sequences, the model avoids unnecessary computations on padding, leading to faster training and cleaner hidden state transitions.
* **Device Agnostic**: The code is designed to automatically detect and utilize GPU (CUDA), Apple Silicon (MPS), or CPU backends.
* **Custom Collation**: Implements a robust `collate_fn` to handle structured `NmtPair` data, facilitating cleaner training loops.
