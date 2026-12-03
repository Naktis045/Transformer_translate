import os
import torch
import streamlit as st

from config import max_length,embed_size, num_encoder_layers, dropout, num_decoder_layers, num_heads, forward_expansion, data_dir_train, data_dir_test, checkpoint, batch_size, num_workers,device
from model import Transformer
from dataset import TextDataModule

# Page configuration
st.set_page_config(page_title="English to German Translator", page_icon="🌐", layout="centered")

@st.cache_resource
def load_translation_pipeline():
    """Load the DataModule (for tokenizers/vocab) and trained Transformer checkpoint once."""
    device = device

    # Initialize DataModule to access tokenizers and vocabulary parameters
    data_module = TextDataModule(
        train_dir=data_dir_train,
        test_dir=data_dir_test,
        batch_size=batch_size,
        max_length=max_length,
        num_workers=num_workers,
    )
    data_module.setup()

    model_kwargs = {
        "embed_size": embed_size,
        "num_heads": num_heads,
        "encoder_num_layers": num_encoder_layers,
        "decoder_num_layers": num_decoder_layers,
        "src_pad_idx": data_module.src_pad_idx,
        "forward_expansion": forward_expansion,
        "dropout": dropout,
        "src_vocab_size": data_module.src_vocab_size,
        "tgt_vocab_size": data_module.tgt_vocab_size,
        "max_length": max_length,
        "device": device,
    }

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint}")

    model = Transformer.load_from_checkpoint(checkpoint, **model_kwargs)
    model.to(device)
    model.eval()

    return model, data_module, device


def translate_text(text: str, model: Transformer, data_module: TextDataModule, device: torch.device) -> str:
    """Autoregressively generate German translation from English input text."""
    tokenizer = data_module.tokenizer

    # Encode English source sentence -> shape: [src_seq_len, 1] (seq_len first, batch=1)
    src_ids = tokenizer.encode(text, truncation=True, max_length=max_length)
    src_tensor = torch.tensor(src_ids, dtype=torch.long, device=device).unsqueeze(1)

    # Identify start-of-sequence and end-of-sequence token IDs
    bos_id = getattr(tokenizer, "bos_token_id", None) or getattr(tokenizer, "cls_token_id", None) or getattr(tokenizer, "pad_token_id", 0)
    eos_id = getattr(tokenizer, "eos_token_id", None) or getattr(tokenizer, "sep_token_id", None)

    # Start target sequence with BOS token -> shape: [1, 1]
    tgt_ids = [bos_id]

    with torch.no_grad():
        for _ in range(max_length):
            tgt_tensor = torch.tensor(tgt_ids, dtype=torch.long, device=device).unsqueeze(1)
            
            # Forward pass returns shape: [tgt_seq_len, 1, tgt_vocab_size]
            logits = model(src_tensor, tgt_tensor)
            
            # Greedy selection: pick highest probability token at the last timestep
            next_token_id = logits[-1, 0, :].argmax(dim=-1).item()
            tgt_ids.append(next_token_id)

            if eos_id is not None and next_token_id == eos_id:
                break

    # Decode generated token IDs back into a German string
    translated_text = tokenizer.decode(tgt_ids, skip_special_tokens=True)
    return translated_text


# --- Streamlit UI Layout ---
st.title("🌐 English → German Translator")
st.write("Enter English text below to translate it into German using your trained Transformer model.")

try:
    with st.spinner("Loading model and tokenizer..."):
        model, data_module, device = load_translation_pipeline()
except Exception as e:
    st.error(f"Failed to load model or DataModule: {e}")
    st.stop()

english_input = st.text_area(
    "English Input",
    placeholder="Type or paste an English sentence here...",
    height=150,
)

if st.button("Translate to German", type="primary"):
    if not english_input.strip():
        st.warning("Please enter some English text first.")
    else:
        with st.spinner("Translating..."):
            german_output = translate_text(english_input, model, data_module, device)
        
        st.subheader("German Output")
        st.success(german_output)