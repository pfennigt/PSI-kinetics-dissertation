# analysis-appel2022

## Name

analysis-appel2022

## Description

Analysis of the *Synechocystis* fluorescence data graciously provided by [Dr. Jens Appel](https://www.uni-kassel.de/fb10/institute/biologie/fachgebiete/molekulare-pflanzenphysiologie-bioenergetik/mitarbeitende?tx_ukpersons_alphabetandteamlist%5Bcid%5D=1006531&tx_ukpersons_alphabetandteamlist%5BpersonFunction%5D=753&cHash=20119e93736edee4577a29185848c56f) (Universität Kassel, Germany) in the work group of [Prof. Dr. Kirstin Gutekunst](https://www.uni-kassel.de/fb10/institute/biologie/fachgebiete/molekulare-pflanzenphysiologie-bioenergetik/prof-dr-kirstin-gutekunst).

## Usage

To explore the notebooks and reproduce the figures:

1. Clone this repository to your local machine.
2. Follow the instructions within the notebooks to run the code cells and generate the figures.

To set up the conda environment:

1. Make sure you have conda installed.
2. Navigate to the root directory of the repository.
3. Run the following command to create the conda environment:
```console
conda env create -f environment.yml
```
- We recommend to use `mamba` as an alterative to conda for a faster installation:
```console
mamba env create -f environment.yml
```
4. Activate the environment:
```console
conda activate appel
```
5. Now you can run the notebooks without worrying about missing dependencies.

## Roadmap

- [ ] Development of a mathematical model describing the fluorescence kinetics
- [ ] Fitting to provided fluorescence data
- [ ] Extraction of kinetic information

## Authors and acknowledgment

Data collected and provided by Dr. Jens Appel and Prof. Dr. Kirstin Gutekunst

Data Analysis by [Tobias Pfennig](https://www.cpbl.rwth-aachen.de/cms/CPBL/Die-Juniorprofessur/Unser/~wljpm/Tobias-Pfennig/) ([@TPfennig](https://gitlab.com/TPfennig)) and [Jun. Prof. Anna Matuszynska](https://www.cpbl.rwth-aachen.de/cms/CPBL/Die-Juniorprofessur/Unser/~sbfpr/Anna-Matuszy-324-ska/) ([@matuszynska](https://gitlab.com/matuszynska))

## Project status

ONGOING
