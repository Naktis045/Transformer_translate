import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

import pytorch_lightning as pl
from transformers import AutoTokenizer

from config import model_name, max_length, batch_size, num_workers

# src -> german
# tgt -> english

class TextDataset(Dataset):
    def __init__(self, source_texts, target_texts, tokenizer, max_length=max_length):
        self.source_texts = source_texts
        self.target_texts = target_texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.source_texts)

    def __getitem__(self, idx):
        src_text = str(self.source_texts[idx])
        tgt_text = str(self.target_texts[idx])

        # 1. Tokenize source text (German)
        src_encoding = self.tokenizer(
            src_text,
            max_length=self.max_length,
            padding="max_length",# adds padding tokens for shorter seq.(0)
            truncation=True,# cuts tokens beyound max_length, but not [CLS], [SEP]
            return_tensors="pt"# pt = Pytorch, tf = Tensorflow, np = Numpy
        )

        # 2. Tokenize target text (English) 
        tgt_encoding = self.tokenizer(
            tgt_text,
            max_length=self.max_length,
            padding="max_length",# adds padding tokens for shorter seq.(0)
            truncation=True,# cuts tokens beyound max_length, but not [CLS], [SEP]
            return_tensors="pt"# pt = Pytorch, tf = Tensorflow, np = Numpy
        )

        # 3. Format labels for Seq2Seq loss (pad tokens set to -100 to be ignored)
        labels = tgt_encoding["input_ids"].flatten()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": src_encoding["input_ids"].flatten(),
            "attention_mask": src_encoding["attention_mask"].flatten(),
            "labels": labels
        }
    """
        When you set truncation=True and define a max_length in a Hugging Face tokenizer:
        
            Tokenization: The text is first converted into a list of token IDs.
        
            Length Check: The tokenizer checks if the total number of tokens exceeds max_length.
        
            Trimming: If it exceeds the limit, tokens are removed.
        
                By default, tokenizers truncate from the right (the end of the text).
        
                You can change this behavior using truncation_side="left" if the end of the text is more important (though right-truncation is standard for most NLP tasks).
        
            Special Tokens: If your model uses special tokens like [CLS] or [SEP], the tokenizer preserves them and truncates only the actual content tokens around them.
    """
    


class TextDataModule(pl.LightningDataModule):
    def __init__(self, train_src, train_tgt, val_src, val_tgt, batch_size=batch_size, max_length=max_length, model_name=model_name): 
        super().__init__()
        self.train_src = train_src
        self.train_tgt = train_tgt
        self.val_src = val_src
        self.val_tgt = val_tgt
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
    """Hugging Face Tokenizers (Most Common): If you are using pre-trained models (like BERT, GPT, translation models), 
        the Hugging Face AutoTokenizer automatically downloads and handles the vocabulary,
        tokenization, and padding for you. You don't need to build a vocabulary manually."""
        

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
        # 1. Load the full dataset first
            full_train_dataset = TextDataset(
                self.train_src, self.train_tgt, self.tokenizer, self.max_length
            )
        
        # 2. Calculate split sizes (80% train, 20% validation)
            train_size = int(0.8 * len(full_train_dataset))
            val_size = len(full_train_dataset) - train_size
        
        # 3. Perform the random split
            self.train_dataset, self.val_dataset = random_split(
                full_train_dataset, [train_size, val_size]
            )

        if stage == 'test' or stage is None:
            self.test_dataset = TextDataset(
                self.test_src, self.test_tgt, self.tokenizer, self.max_length
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True, 
            num_workers=num_workers,
            pin_memory=True,
            persistant_workers = True
        )

    def val_dataloader(self):
            return DataLoader(
                self.val_dataset, 
                batch_size=self.batch_size, 
                shuffle=False, 
                num_workers=num_workers,
                pin_memory=True,
                persistant_workers = True
            )
    
    def test_dataloader(self):
        return DataLoader(
            self.test_dataset, 
            batch_size=self.batch_size, 
            shuffle=False, 
            num_workers=num_workers,
            pin_memory=True,
            persistant_workers = True
        )