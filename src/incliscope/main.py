from lightning.pytorch.cli import LightningCLI


def main():
    LightningCLI(save_config_kwargs={"overwrite": True})


if __name__ == "__main__":
    main()
    #dataset = ic.InclinationDataset(data_path='/home/fenja/DATA/TNG100_inclination/gas/spirals/training',
    #                             num_augmentations=10, cache=False, limit=10)

