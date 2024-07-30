
from argparse import ArgumentParser
import pytorch_lightning as pl
# from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning import Trainer

class DiffusionModel(pl.LightningModule):
    def __init__(self, model, constants_dict, T, initial_learning_rate=1e-4):
        pass

T = 1000
constants_dict = {} # Need to define this using the constants defined in the model
initial_learning_rate = 1e-4

def main(hparams):
    model = DiffusionModel(model,constants_dict=constants_dict,T=T,initial_learning_rate=initial_learning_rate)
    trainer = Trainer(accelerator=hparams.accelerator, devices=hparams.devices)
    trainer.fit(model)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--accelerator", default=None)
    parser.add_argument("--devices", default=None)
    args = parser.parse_args()

    main(args)

