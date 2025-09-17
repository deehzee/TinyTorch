"""
Text tokenization for TinyGPT language models.

Implements character-level and simple word-level tokenization
that works with TinyTorch DataLoader and training infrastructure.
"""

import os
import pickle
from typing import List, Dict, Optional, Tuple
import numpy as np

class CharTokenizer:
    """Character-level tokenizer for simple language modeling."""
    
    def __init__(self, vocab_size: Optional[int] = None):
        """Initialize character tokenizer.
        
        Args:
            vocab_size: Maximum vocabulary size. If None, uses all unique characters.
        """
        self.char_to_idx: Dict[str, int] = {}
        self.idx_to_char: Dict[int, str] = {}
        self.vocab_size = vocab_size
        self.unk_token = "<UNK>"
        self.pad_token = "<PAD>"
        self.eos_token = "<EOS>"
        self.bos_token = "<BOS>"
        
        # Special tokens always get first indices
        self.special_tokens = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]
        
    def fit(self, text: str) -> 'CharTokenizer':
        """Build vocabulary from text.
        
        Args:
            text: Training text to build vocabulary from
            
        Returns:
            self for chaining
        """
        # Start with special tokens
        self.char_to_idx = {token: i for i, token in enumerate(self.special_tokens)}
        self.idx_to_char = {i: token for i, token in enumerate(self.special_tokens)}
        
        # Count character frequencies
        char_counts = {}
        for char in text:
            char_counts[char] = char_counts.get(char, 0) + 1
            
        # Sort by frequency (most common first)
        sorted_chars = sorted(char_counts.items(), key=lambda x: x[1], reverse=True)
        
        # Add characters to vocabulary
        next_idx = len(self.special_tokens)
        for char, count in sorted_chars:
            if char not in self.char_to_idx:
                if self.vocab_size is None or next_idx < self.vocab_size:
                    self.char_to_idx[char] = next_idx
                    self.idx_to_char[next_idx] = char
                    next_idx += 1
                else:
                    break  # Vocabulary is full
                    
        print(f"📚 Built character vocabulary: {len(self.char_to_idx)} characters")
        print(f"   Most common: {[char for char, _ in sorted_chars[:10]]}")
        return self
        
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Convert text to token indices.
        
        Args:
            text: Input text to tokenize
            add_special_tokens: Whether to add BOS/EOS tokens
            
        Returns:
            List of token indices
        """
        tokens = []
        
        if add_special_tokens:
            tokens.append(self.char_to_idx[self.bos_token])
            
        for char in text:
            if char in self.char_to_idx:
                tokens.append(self.char_to_idx[char])
            else:
                tokens.append(self.char_to_idx[self.unk_token])
                
        if add_special_tokens:
            tokens.append(self.char_to_idx[self.eos_token])
            
        return tokens
    
    def decode(self, tokens: List[int], skip_special_tokens: bool = True) -> str:
        """Convert token indices back to text.
        
        Args:
            tokens: List of token indices
            skip_special_tokens: Whether to skip special tokens in output
            
        Returns:
            Decoded text string
        """
        chars = []
        for token in tokens:
            if token in self.idx_to_char:
                char = self.idx_to_char[token]
                if skip_special_tokens and char in self.special_tokens:
                    continue
                chars.append(char)
            else:
                if not skip_special_tokens:
                    chars.append(self.unk_token)
                    
        return ''.join(chars)
    
    def encode_batch(self, texts: List[str], max_length: Optional[int] = None, 
                    padding: bool = True) -> np.ndarray:
        """Encode a batch of texts with padding.
        
        Args:
            texts: List of input texts
            max_length: Maximum sequence length. If None, uses longest sequence.
            padding: Whether to pad sequences to same length
            
        Returns:
            2D numpy array of shape (batch_size, max_length)
        """
        encoded_texts = [self.encode(text) for text in texts]
        
        if max_length is None:
            max_length = max(len(seq) for seq in encoded_texts) if encoded_texts else 0
            
        if padding:
            padded_sequences = []
            pad_idx = self.char_to_idx[self.pad_token]
            
            for seq in encoded_texts:
                if len(seq) >= max_length:
                    # Truncate if too long
                    padded_seq = seq[:max_length]
                else:
                    # Pad if too short
                    padded_seq = seq + [pad_idx] * (max_length - len(seq))
                padded_sequences.append(padded_seq)
                
            return np.array(padded_sequences)
        else:
            # Return list of variable-length sequences
            return encoded_texts
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.char_to_idx)
    
    def save(self, filepath: str) -> None:
        """Save tokenizer to file."""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'char_to_idx': self.char_to_idx,
                'idx_to_char': self.idx_to_char,
                'vocab_size': self.vocab_size,
                'special_tokens': self.special_tokens
            }, f)
    
    @classmethod
    def load(cls, filepath: str) -> 'CharTokenizer':
        """Load tokenizer from file."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            
        tokenizer = cls(vocab_size=data['vocab_size'])
        tokenizer.char_to_idx = data['char_to_idx']
        tokenizer.idx_to_char = data['idx_to_char']
        tokenizer.special_tokens = data['special_tokens']
        return tokenizer


class SimpleWordTokenizer:
    """Simple word-level tokenizer for basic language modeling."""
    
    def __init__(self, vocab_size: int = 10000, min_freq: int = 2):
        """Initialize word tokenizer.
        
        Args:
            vocab_size: Maximum vocabulary size
            min_freq: Minimum frequency for words to be included
        """
        self.vocab_size = vocab_size
        self.min_freq = min_freq
        self.word_to_idx: Dict[str, int] = {}
        self.idx_to_word: Dict[int, str] = {}
        
        # Special tokens
        self.unk_token = "<UNK>"
        self.pad_token = "<PAD>"
        self.eos_token = "<EOS>"
        self.bos_token = "<BOS>"
        self.special_tokens = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]
        
    def _tokenize_text(self, text: str) -> List[str]:
        """Simple word tokenization (split on whitespace and punctuation)."""
        import re
        # Simple tokenization: split on whitespace and common punctuation
        tokens = re.findall(r'\w+|[.,!?;]', text.lower())
        return tokens
        
    def fit(self, text: str) -> 'SimpleWordTokenizer':
        """Build vocabulary from text."""
        # Start with special tokens
        self.word_to_idx = {token: i for i, token in enumerate(self.special_tokens)}
        self.idx_to_word = {i: token for i, token in enumerate(self.special_tokens)}
        
        # Tokenize and count words
        words = self._tokenize_text(text)
        word_counts = {}
        for word in words:
            word_counts[word] = word_counts.get(word, 0) + 1
            
        # Filter by frequency and sort
        filtered_words = [(word, count) for word, count in word_counts.items() 
                         if count >= self.min_freq]
        sorted_words = sorted(filtered_words, key=lambda x: x[1], reverse=True)
        
        # Add words to vocabulary
        next_idx = len(self.special_tokens)
        for word, count in sorted_words:
            if next_idx >= self.vocab_size:
                break
            self.word_to_idx[word] = next_idx
            self.idx_to_word[next_idx] = word
            next_idx += 1
            
        print(f"📚 Built word vocabulary: {len(self.word_to_idx)} words")
        print(f"   Most common: {[word for word, _ in sorted_words[:10]]}")
        return self
        
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Convert text to token indices."""
        words = self._tokenize_text(text)
        tokens = []
        
        if add_special_tokens:
            tokens.append(self.word_to_idx[self.bos_token])
            
        for word in words:
            if word in self.word_to_idx:
                tokens.append(self.word_to_idx[word])
            else:
                tokens.append(self.word_to_idx[self.unk_token])
                
        if add_special_tokens:
            tokens.append(self.word_to_idx[self.eos_token])
            
        return tokens
    
    def decode(self, tokens: List[int], skip_special_tokens: bool = True) -> str:
        """Convert token indices back to text."""
        words = []
        for token in tokens:
            if token in self.idx_to_word:
                word = self.idx_to_word[token]
                if skip_special_tokens and word in self.special_tokens:
                    continue
                words.append(word)
            else:
                if not skip_special_tokens:
                    words.append(self.unk_token)
                    
        return ' '.join(words)
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.word_to_idx)


def load_text_dataset(filepath: str) -> str:
    """Load text dataset from file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Text file not found: {filepath}")
        
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()
        
    print(f"📖 Loaded text dataset: {len(text)} characters, {len(text.split())} words")
    return text


def create_shakespeare_sample() -> str:
    """Create a small Shakespeare sample for testing."""
    return """To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die—to sleep,
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep, perchance to dream—ay, there's the rub:
For in that sleep of death what dreams may come,
When we have shuffled off this mortal coil,
Must give us pause—there's the respect
That makes calamity of so long life."""


if __name__ == "__main__":
    # Test tokenizers
    print("🧪 Testing TinyGPT Tokenizers")
    print("=" * 50)
    
    # Create sample text
    text = create_shakespeare_sample()
    print(f"Sample text length: {len(text)} characters")
    
    # Test character tokenizer
    print("\n🔤 Character Tokenizer:")
    char_tokenizer = CharTokenizer()
    char_tokenizer.fit(text)
    
    sample = "To be or not"
    encoded = char_tokenizer.encode(sample)
    decoded = char_tokenizer.decode(encoded)
    print(f"Original: '{sample}'")
    print(f"Encoded: {encoded}")
    print(f"Decoded: '{decoded}'")
    
    # Test batch encoding
    batch_texts = ["Hello world", "To be", "Shakespeare"]
    batch_encoded = char_tokenizer.encode_batch(batch_texts, max_length=20)
    print(f"Batch shape: {batch_encoded.shape}")
    
    # Test word tokenizer
    print("\n📝 Word Tokenizer:")
    word_tokenizer = SimpleWordTokenizer(vocab_size=100)
    word_tokenizer.fit(text)
    
    encoded_words = word_tokenizer.encode(sample)
    decoded_words = word_tokenizer.decode(encoded_words)
    print(f"Original: '{sample}'")
    print(f"Encoded: {encoded_words}")
    print(f"Decoded: '{decoded_words}'")
    
    print("\n✅ Tokenizer tests completed!")