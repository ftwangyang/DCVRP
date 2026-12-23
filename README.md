# Distributed Vehicle Network with Decision Aggregation (DVNDA)

## Installation

```bash
pip install -r requirements.txt
```

## Training

```bash
python train.py -n 20 --epochs 100 --batch-size 100
python train.py -n 35 --epochs 100 --batch-size 50
python train.py -n 50 --epochs 100 --batch-size 50
```

## Evaluation

Table I (Synthetic benchmark):

```bash
python eval.py --benchmark synthetic -n all --instances 100
```

Table II (Vienna road-network benchmark):

```bash
python eval.py --benchmark vienna -n all --instances 100
```

## Dataset

- `data/vienna_16080.csv`
