# Incliscope
Incliscope is a probabilistic deep learning approach to estimating galaxy inclinations. For a given RGB image of a galaxy, Incliscope predicts a probability density functions with properly calibrated uncertainties. Our workflow includes exhaustive augmentation of training data possible due to the use of realistic simulated data. The method outperforms the traditional method in terms of precision, calibration, robustness, and runtime. More details about the concept are explained in [our paper](https://www.sciencedirect.com/science/article/pii/S2213133726000740)
![Graphical Abstract](ga.png)

## Installation
Incliscope runs with Python 3.10. We recommend the creation of a virtual environment.

```
git clone https://https://github.com/SirrahErydya/Incliscope
cd Incliscope
python3.10 −m venv incliscope
source incliscope/bin/activate
pip install -r requirements.txt
```

## Usage
Find the blueprint config files in the config folder and edit your data paths.
To train a model on a preprocessed and augmented dataset, use the following command.
```
python −m incliscope.main fit −c configs/training.yaml
```

To run the software with an existing model on a preprocessed test
set, use the command
```
python −m incliscope.main test −c configs/config.yaml −−ckpt_path MODELS/model.mdl
```

## Citation
If you decide to use Incliscope in your research, we kindly ask for citing our paper.
```
@article{SCHWEDER2026101132,
title = {Probabilistic estimation of galactic inclinations: Inferring calibrated uncertainties using a network trained on cosmological simulations},
journal = {Astronomy and Computing},
volume = {57},
pages = {101132},
year = {2026},
issn = {2213-1337},
doi = {https://doi.org/10.1016/j.ascom.2026.101132},
url = {https://www.sciencedirect.com/science/article/pii/S2213133726000740},
author = {F. Schweder and S. Trujillo-Gomez and K. Polsterer}
}
```
