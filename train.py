import os
from pytorch_lightning.strategies import DeepSpeedStrategy
import torch
from torch import optim

import mlflow
import mlflow.pytorch

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.profilers import PyTorchProfiler
from pytorch_lightning.loggers import TensorBoardLogger

from config import device, devices, gradient_clip_val, num_steps_log, max_length, num_workers, gamma, min_epoch, max_epoch, data_dir_train, data_dir_test, checkpoint, save_model, load_model, top_k, mode, monitor, patience, step_size, embed_size, num_heads, batch_size , num_encoder_layers, num_decoder_layers, forward_expansion, dropout

from model import Transformer
from dataset import TextDataModule


class TrainModel:
    def __init__(self, hparams=None, experiment_name="ML_model", tracking_uri="http://localhost:5000"):
        # Default hyperparameters if run standalone without Optuna
        self.hparams = hparams or {
            "learning_rate": 1e-4,
            "batch_size": batch_size,
            "embed_size": embed_size,
            "num_heads": num_heads,
            "num_encoder_layers": num_encoder_layers,
            "num_decoder_layers": num_decoder_layers,
            "forward_expansion": forward_expansion,
            "dropout": dropout,
            "is_tuning": False
        }
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        self.device = device
        
        self.data_module = None
        self.model = None
        self.trainer = None

    def setup_mlflow(self):
        # Configure MLflow tracking and enable autologging before training
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        mlflow.pytorch.autolog()

    def setup_data(self):
        # Initialize and prepare datasets/dataloaders
        self.data_module = TextDataModule(
            train_dir=data_dir_train,
            test_dir=data_dir_test,
            batch_size=self.hparams["batch_size"],
            max_length=max_length,
            num_workers=num_workers,
        )
        self.data_module.setup()

    def build_model(self):
        # Instantiate a new Transformer using hyperparameters
        model_kwargs = {
            "embed_size": self.hparams["embed_size"],
            "num_heads": self.hparams["num_heads"],
            "encoder_num_layers": self.hparams["num_encoder_layers"],
            "decoder_num_layers": self.hparams["num_decoder_layers"],
            "src_pad_idx": self.data_module.src_pad_idx,
            "forward_expansion": self.hparams["forward_expansion"],
            "dropout": self.hparams["dropout"],
            "src_vocab_size": self.data_module.src_vocab_size,
            "tgt_vocab_size": self.data_module.tgt_vocab_size,
            "max_length": max_length,
            "device": self.device,
        }

        if load_model and os.path.exists(checkpoint) and not self.hparams.get("is_tuning", False):
            print(f"Loading model checkpoint from {checkpoint}...")
            self.model = Transformer.load_from_checkpoint(checkpoint, **model_kwargs)
        else:
            self.model = Transformer(**model_kwargs)

    def setup_trainer(self):
        # Configure callbacks, TensorBoard logger, strategy, profiler, and Lightning Trainer
        callbacks = [
            EarlyStopping(monitor=monitor, patience=patience, verbose=True, mode=mode)
        ]

        if save_model and not self.hparams.get("is_tuning", False):
            callbacks.append(
                ModelCheckpoint(
                    dirpath=os.path.dirname(checkpoint) or "./checkpoints",
                    filename="transformer-{epoch:02d}-{val_loss:.2f}",
                    save_top_k=top_k,
                    verbose=True,
                    monitor=monitor,
                    mode=mode,
                )
            )

        tb_logger = TensorBoardLogger(save_dir="./logs", name="transformer_experiment")

        # Strategy for Multi-GPU training
        strategy = DeepSpeedStrategy()

        # Profiler - compute, time management & memory tracking
        profiler = PyTorchProfiler(
            on_trace_ready=torch.profiler.tensorboard_trace_handler("tb_logs/profiler1"),
            schedule=torch.profiler.schedule(skip_first=10, wait=1, warmup=1, active=20),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,  # Tracks Python function names causing bottlenecks
        )

        self.trainer = pl.Trainer(
            accelerator=device,
            devices=devices,
            min_epochs=min_epoch,
            max_epochs=max_epoch,
            callbacks=callbacks,
            logger=tb_logger,
            log_every_n_steps=num_steps_log,
            gradient_clip_val=gradient_clip_val,
            strategy=strategy,
            profiler=profiler,
        )

    def learning_rate_scheduler(self, optimizer):
        return optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    def run(self):
        # Execute the full pipeline end-to-end
        pl.seed_everything(42, workers=True)
        self.setup_mlflow()
        self.setup_data()
        self.build_model()
        self.setup_trainer()
        
        self.model.learning_rate = self.hparams["learning_rate"]
        self.model.lr_scheduler = self.learning_rate_scheduler(self.model.optimizer)

        with mlflow.start_run(nested=True):
            self.trainer.fit(self.model, datamodule=self.data_module)
            
            # Retrieve validation loss for Optuna or logging
            val_loss = self.trainer.callback_metrics.get(monitor)
            val_loss = val_loss.item() if val_loss is not None else float('inf')

            if not self.hparams.get("is_tuning", False):
                self.trainer.test(self.model, datamodule=self.data_module)

        return val_loss


if __name__ == "__main__":
    pipeline = TrainModel()
    pipeline.run()