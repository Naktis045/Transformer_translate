import optuna
from train import TrainModel


def objective(trial):
    # Define hyperparameter search space
    hparams = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
        "embed_size": trial.suggest_categorical("embed_size", [128, 256, 512]),
        "num_heads": trial.suggest_categorical("num_heads", [2, 4, 8]),
        "num_encoder_layers": trial.suggest_int("num_encoder_layers", 1, 4),
        "num_decoder_layers": trial.suggest_int("num_decoder_layers", 1, 4),
        "forward_expansion": trial.suggest_int("forward_expansion", 2, 8),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        "is_tuning": True  # Flag to bypass checkpoint loading and saving during trials
    }

    # Ensure embed_size is cleanly divisible by num_heads because of the multi-head attention mechanism, otherwise prune the trial
    if hparams["embed_size"] % hparams["num_heads"] != 0:
        raise optuna.exceptions.TrialPruned()

    # Pass hparams into TrainModel and run the trial
    pipeline = TrainModel(hparams=hparams, experiment_name="ML_model_hp_tuning")
    val_loss = pipeline.run()
    
    return val_loss


if __name__ == "__main__":
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=10)

    print("\n--- Hyperparameter Tuning Complete ---")
    print("Best Trial Statistics:")
    best_trial = study.best_trial
    print(f"Value (Val Loss): {best_trial.value}")
    print("Best Parameters:")
    for key, value in best_trial.params.items():
        print(f"{key}: {value}")