# DaTa

Code for multivariate time series forecasting.

## Installation

Use Python 3.12 and install the required packages:

```bash
python -m pip install -r requirements.txt
```

## Prepare Datasets

Download the datasets from the [iTransformer dataset archive](https://drive.google.com/file/d/1l51QsKvQPcqILT3DwfjCgx8Dsg2rpjot/view?usp=drive_link). Extract and organize the files under `./dataset` to match the paths used by the scripts:

```text
dataset/
├── ETT-small/
│   ├── ETTh1.csv
│   ├── ETTh2.csv
│   ├── ETTm1.csv
│   └── ETTm2.csv
├── electricity/
│   └── electricity.csv
├── traffic/
│   └── traffic.csv
├── weather/
│   └── weather.csv
├── solar/
│   └── solar_AL.txt
└── PEMS/
    ├── PEMS03.npz
    ├── pems04.npz
    ├── pems07.npz
    └── pems08.npz
```

## Training

Run all commands from the repository root in a Bash shell. The three scripts are located in `./scripts/PatchEM-fair`.

For example, train DaTa on ETTh1 with an input length of 336:

```bash
bash scripts/PatchEM-fair/run_fair_all.sh ETTh1
```

This runs prediction lengths of 96, 192, 336, and 720.

To train on all eight regular datasets:

```bash
bash scripts/PatchEM-fair/run_all.sh
```

For PEMS, use the following script. It uses an input length of 336 and prediction lengths of 12, 24, 36, and 48:

```bash
# Run all four PEMS datasets
bash scripts/PatchEM-fair/pems_fair.sh

# Run one PEMS dataset
bash scripts/PatchEM-fair/pems_fair.sh PEMS03
```

After training:

- Model checkpoints are saved in `./checkpoints/<experiment>/checkpoint.pth`.
- Test metrics (MSE, MAE, and RSE) are appended to `./result.txt`.
- Training logs are saved in `./logs/fair` or `./logs/pems`.
- Test forecast plots are saved as PDF files in `./test_results/<experiment>/`.

