import torch
import mlflow
import torch.nn as nn

import transformers
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F

import pytorch_lightning as pl
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import model_name, max_length, batch_size, learning_rate, num_workers, min_epoch, max_epoch, data_dir_train, data_dir_test, checkpoint, save_model, load_model, embed_size, num_encoder_layers, num_decoder_layers, num_heads, forward_expansion, dropout
from dataset import *


mlflow.set_tracking_uri(
    "http://localhost:5000"
)
mlflow.set_experiment('ML_model')

# Enable MLflow automatic logging for PyTorch/Lightning models
mlflow.pytorch.autolog()

# Tensorboard
writer = SummaryWriter(log_dir='./logs')
step = 0

# Cross-Attention
class SelfAttention(pl.LightningModule):
    def __init__(self, embed_size, num_heads):
        super(SelfAttention,self).__init__()
        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads

        assert (self.head_dim * num_heads == embed_size)

        self.values = nn.Linear(self.head_dim, self.head_dim)
        self.keys = nn.Linear(self.head_dim, self.head_dim)
        self.queries = nn.Linear(self.head_dim, self.head_dim)


class Transformer(pl.LightningModule):
    def __init__(self, embed_size, num_heads, encoder_num_layers, decoder_num_layers, src_pad_idx, forward_expansion, dropout, src_vocab_size, tgt_vocab_size, max_length, device):
        super(Transformer,self).__init__()
        self.embed_size = embed_size
        self.num_heads = num_heads
        self.encoder_num_layers = encoder_num_layers
        self.decoder_num_layers = decoder_num_layers

        self.src_pad_idx = src_pad_idx
        self.forward_expansion = forward_expansion
        self.dropout = dropout

        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.max_length = max_length

        self.device = device

        self.src_word_embeddings = nn.Embedding(src_vocab_size, embed_size)
        self.src_positional_embeddings = nn.Embedding(max_length, embed_size)# position in seq. lenth so that's why max_length

        self.tgt_word_embeddings = nn.Embedding(tgt_vocab_size, embed_size)
        self.tgt_positional_embeddings = nn.Embedding(max_length, embed_size)


    # Built-in Transformer module from PyTorch :)
        self.transformer = nn.Transformer(
            embed_size,
            num_heads,
            encoder_num_layers,
            decoder_num_layers,
            forward_expansion,
            dropout
        )

        self.fc_out = nn.Linear(embed_size, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)
        self.src_pad_idx = src_pad_idx

    # Now we have to implement Masking(source-mask) -> for the decoder
    def make_src_mask(self, src):
        # src = [batch size, src len]
        src_mask = (src != self.src_pad_idx).unsqueeze(1).unsqueeze(2)
        # src_mask = [batch size, 1, 1, src len]
        return src_mask

    def forward(self, src, tgt):
        src_seq_length, N = src.shape
        tgt_seq_length, N = tgt.shape

        src_positions = (
            torch.arange(0, src_seq_length)#create a tensor of size [tgt_seq_length] like 0,1...
            .unsqueeze(1)# Add a dimension to make it [tgt_seq_length, 1]
            .expand(src_seq_length, N)# Just so we have it for every example in the _batch_, so we expand it to [tgt_seq_length, N]
            .to(self.device)
        )
        tgt_positions = (
            torch.arange(0, tgt_seq_length)#create a tensor of size [tgt_seq_length] like 0,1...
            .unsqueeze(1)# Add a dimension to make it [tgt_seq_length, 1]
            .expand(tgt_seq_length, N)# Just so we have it for every example in the _batch_, so we expand it to [tgt_seq_length, N]
            .to(self.device)
        )

        embed_src = self.dropout(
            (self.src_word_embeddings(src) + self.src_positional_embeddings(src_positions))
            # position is addad so the Net is avere of the position of the word in the sentence
        )
        embed_tgt = self.dropout(
            (self.tgt_word_embeddings(tgt) + self.tgt_positional_embeddings(tgt_positions))
            # position is addad so the Net is avere of the position of the word in the sentence
        )

        src_padding_mask = self.make_src_mask(src)
        tgt_padding_mask = self.transformer.generate_square_subsequent_mask(tgt_seq_length).to(self.device)
        """
        transformer.generate_square_subsequent_mask = 
        creates a __causal mask__ (fills unseen vals with -inf) used in transformer decoders to prevent tokens from attending to future positions
        """

        out = self.transformer(embed_src, embed_tgt, src_key_padding_mask=src_padding_mask.squeeze(1).squeeze(1), tgt_key_padding_mask=tgt_padding_mask.squeeze(1).squeeze(1))
        out = self.fc_out(out)

        return out


    def training_step(self, batch, batch_idx):
        """
        PyTorch Lightning training step: computes loss, logs to TensorBoard, 
        and allows MLflow autologging to capture model metrics.
        """
        global step
        src, tgt = batch
        
        # Forward pass (using tgt[:-1] as input and tgt[1:] as target for teacher forcing)
        output = self(src, tgt[:-1])
        
        # Compute Cross-Entropy Loss
        loss = F.cross_entropy(
            output.reshape(-1, self.tgt_vocab_size), 
            tgt[1:].reshape(-1), 
            ignore_index=self.src_pad_idx
        )
        
        # Log training loss to TensorBoard
        writer.add_scalar("Loss/train", loss.item(), step)
        step += 1
        
        return loss

    def configure_optimizers(self):
        # Configure optimizer for PyTorch Lightning training loop
        return torch.optim.Adam(self.parameters(), lr=learning_rate)
