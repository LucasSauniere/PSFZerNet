import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from data.datamodule import CustomDataModule
from modules import UNetModule, DDPMModule, PFGMModule
from models.unet import UNet
from models.ddpm import DDPM
from models.pfgm import PFGM

def main():
    # Data module
    data_module = CustomDataModule(data_dir="path/to/data", batch_size=32)

    # Model selection (UNet, DDPM, or PFGM)
    model = UNetModule(in_channels=3, out_channels=1)
    # model = DDPMModule(DDPM(UNet(3, 1)))
    # model = PFGMModule(PFGM(UNet(3, 1)))

    # Callbacks
    checkpoint_callback = ModelCheckpoint(monitor='train_loss', save_top_k=3, mode='min')
    lr_monitor = LearningRateMonitor(logging_interval='step')

    # Trainer
    trainer = pl.Trainer(max_epochs=100, callbacks=[checkpoint_callback, lr_monitor])
    
    # Training
    trainer.fit(model, datamodule=data_module)

if __name__ == "__main__":
    main()