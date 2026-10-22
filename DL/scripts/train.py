"""
Trains and evaluates one model. Results: results/<name>.json, model: saved_models/<name>/.

    python DL/scripts/train.py --model gru
    python DL/scripts/train.py --model mlp --epochs 2              quick smoke test
    python DL/scripts/train.py --model gru --loss huber --hypo-weight 3 --seed 1
"""
import argparse

import _bootstrap  # noqa: F401

from DL.config import MODEL_NAMES
from DL.training.settings import LOSSES, OPTIMIZERS, TrainSettings


def parse_arguments() -> TrainSettings:
    defaults = TrainSettings(model="")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default=defaults.optimizer)
    parser.add_argument("--loss", choices=LOSSES, default=defaults.loss)
    parser.add_argument("--hypo-weight", type=float, default=defaults.hypo_weight)
    parser.add_argument("--static", action="store_true")
    parser.add_argument("--encoder-units", type=int, default=defaults.encoder_units)
    parser.add_argument("--head-units", type=int, default=defaults.head_units)
    parser.add_argument("--dropout", type=float, default=defaults.dropout)
    parser.add_argument("--train-fraction", type=float, default=defaults.train_fraction)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--name", default="")
    arguments = parser.parse_args()
    return TrainSettings(
        model=arguments.model,
        epochs=arguments.epochs,
        batch_size=arguments.batch_size,
        learning_rate=arguments.learning_rate,
        optimizer=arguments.optimizer,
        loss=arguments.loss,
        hypo_weight=arguments.hypo_weight,
        use_static=arguments.static,
        encoder_units=arguments.encoder_units,
        head_units=arguments.head_units,
        dropout=arguments.dropout,
        train_fraction=arguments.train_fraction,
        patience=arguments.patience,
        seed=arguments.seed,
        name=arguments.name,
    )


def main() -> None:
    settings = parse_arguments()
    try:
        from DL.training.trainer import train_model
    except ImportError as error:
        raise SystemExit(f"Deep learning libraries missing ({error}). Install: pip install keras torch") from error

    from DL.evaluation.metrics import format_result_line

    result = train_model(settings)
    print(f"\n{result.epochs_run} epochs, {result.train_seconds / 60:.1f} min")
    print(format_result_line(result.name + " (val)", result.val))


if __name__ == "__main__":
    main()
