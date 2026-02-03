# 🔐 ST-GAT Intrusion Detection System# 🔐 Spatio-Temporal Graph Attention Network for Dynamic Intrusion Detection



## Spatio-Temporal Graph Attention Network for Network Security## ST-GAT IDS - A Deep Learning Approach for Network Security



A real-time **Intrusion Detection System (IDS)** using Graph Attention Networks with a live web dashboard. Supports both Windows and Linux.This project implements a **Spatio-Temporal Graph Attention Network (ST-GAT)** for detecting network intrusions in IoT environments. The model captures both spatial relationships between network hosts and temporal evolution of attack patterns.



------



## 🚀 Quick Start## 📋 Table of Contents



### Windows1. [Overview](#overview)

2. [Architecture](#architecture)

1. Install [Python 3.8+](https://python.org) and [Npcap](https://npcap.com/)3. [Datasets](#datasets)

2. Double-click `run_windows.bat` (Run as Administrator for packet capture)4. [Installation](#installation)

3. Open http://localhost:50005. [Usage](#usage)

6. [Results](#results)

### Linux7. [Project Structure](#project-structure)



```bash---

# Clone the repository

git clone git@github.com:A-Sakthi/project-gat.git## 🎯 Overview

cd project-gat

### Key Features

# Create virtual environment (recommended)

python3 -m venv venv- **Graph-based representation** of network traffic

source venv/bin/activate- **Attention mechanism** for explainable predictions

- **Temporal modeling** using GRU for attack evolution

# Install dependencies- **Time decay mechanism** for edge weight updates

pip install -r requirements.txt- **Robust evaluation** on completely unseen data



# Run (with sudo for packet capture)### Pipeline Stages

sudo ./run_linux.sh

# OR1. **Data Preprocessing** - Feature cleaning, normalization, label encoding

sudo python3 run_dashboard.py2. **Graph Construction** - Dynamic graph building with time decay

```3. **Training (Offline)** - Spatio-temporal learning with class balancing

4. **Testing (Unseen)** - Evaluation on completely unseen dataset

Open http://localhost:5000 in your browser.

---

---

## 🏗️ Architecture

## 📋 Features

```

- **Real-time packet capture** - Monitors live network trafficGraph Snapshot Gₜ

- **Attack detection** - ICMP Flood, TCP SYN Flood, UDP Flood, HTTP Flood, DoS      ↓

- **Interactive graph visualization** - D3.js network topology┌─────────────────────────┐

- **Attack probability chart** - Real-time threat assessment│   Graph Attention Layer │  (Spatial Dependencies)

- **Cross-platform** - Works on Windows and Linux│   (Multi-head GAT)      │

└───────────┬─────────────┘

---            ↓

┌─────────────────────────┐

## 🎯 Detected Attack Types│   Graph Attention Layer │

└───────────┬─────────────┘

| Attack Type | Detection Criteria |            ↓

|-------------|-------------------|┌─────────────────────────┐

| ICMP Flood | ICMP packets > 80/sec |│    Temporal GRU         │  (Temporal Evolution)

| TCP SYN Flood | TCP packets > 200/sec |└───────────┬─────────────┘

| UDP Flood | UDP packets > 200/sec (non-DNS) |            ↓

| HTTP Flood | HTTP/HTTPS > 150/sec |┌─────────────────────────┐

| DoS Attack | Any protocol > 300/sec |│  Fully Connected Layer  │

└───────────┬─────────────┘

---            ↓

     Sigmoid Output

## 📁 Project Structure     (Benign/Attack)

```

```

project-gat/### Time Decay Mechanism

├── run_dashboard.py      # Main dashboard application

├── run_windows.bat       # Windows run script```

├── run_linux.sh          # Linux run scriptw_{ij}^{(t)} = w_{ij}^{(t-1)} × e^{-λΔt}

├── requirements.txt      # Python dependencies```

├── models/

│   ├── stgat_model.pt    # Trained ST-GAT modelWhere:

│   └── scaler.joblib     # Feature scaler- λ = 0.2 (decay rate)

├── src/- Δt = time step between windows

│   ├── model.py          # ST-GAT model definition

│   ├── preprocessing.py  # Data preprocessing---

│   ├── training.py       # Model training

│   └── testing.py        # Model evaluation## 📊 Datasets

└── interface/            # Web interface components

```### Training Datasets



---| Dataset | Purpose | Attack Types |

|---------|---------|--------------|

## 🏗️ Architecture| **CIC-BCCC-NRC-ACI-IoT-2023** | Primary training | DoS, Recon, MITM, Brute Force |

| **CIC-BCCC-NRC-IoMT-2024** | Secondary (30% sampled) | DoS, DDoS, MQTT attacks |

```

Network Traffic → Packet Capture → Feature Extraction### Testing Dataset (Unseen)

                                          ↓

                              Graph Construction| Dataset | Purpose |

                                          ↓|---------|---------|

                    ┌─────────────────────────────┐| **CIC-BCCC-NRC-Edge-IIoTSet-2022** | Evaluation only |

                    │   ST-GAT Model              │

                    │   ├── GAT Layers (Spatial)  │⚠️ **No samples from the test dataset are used during training or validation.**

                    │   └── GRU Layer (Temporal)  │

                    └─────────────────────────────┘---

                                          ↓

                              Attack Classification## 🔧 Installation

                                          ↓

                              Real-time Dashboard### 1. Create Virtual Environment

```

```bash

---cd /home/kaipulla/AI-Model

python3 -m venv stgat_env

## ⚙️ Installationsource stgat_env/bin/activate

```

### Requirements

### 2. Install Dependencies

- Python 3.8+

- PyTorch 2.0+```bash

- PyTorch Geometricpip install -r requirements.txt

- Flask```

- Scapy (for packet capture)

### 3. Verify Installation

### Windows Additional Requirements

```bash

- [Npcap](https://npcap.com/) - Install with "WinPcap API-compatible Mode"python -c "import torch; import torch_geometric; print('Installation successful!')"

```

### Install Dependencies

---

```bash

pip install -r requirements.txt## 🚀 Usage

```

### Run Complete Pipeline

---

```bash

## 🖥️ Usagesource stgat_env/bin/activate

cd src

### Start Dashboardpython main.py

```

**Linux:**

```bash### Run Individual Modules

sudo python3 run_dashboard.py

``````bash

# Test preprocessing

**Windows (Run as Administrator):**python preprocessing.py

```cmd

python run_dashboard.py# Test graph construction

```python graph_construction.py



### Dashboard Controls# Test model

python model.py

- **Start Monitoring** - Begin packet capture```

- **Stop Monitoring** - Stop capture

- **Network Graph** - Interactive visualization of network hosts---

- **Attack Probability** - Real-time threat level chart

- **Alerts** - Attack notifications with details## 📈 Results



---### Target Performance Metrics



## 📊 Training Your Own Model| Metric | Target | Description |

|--------|--------|-------------|

If you want to train the model on your own dataset:| Accuracy | ≥ 90% | Overall correctness |

| Precision | ≥ 85% | False positive control |

```bash| Recall | ≥ 90% | Attack detection rate |

cd src| F1-Score | ≥ 88% | Balanced performance |

python training.py| ROC-AUC | ≥ 90% | Threshold-independent |

```

### Output Files

Datasets should be placed in the `Dataset/` folder.

All results are saved to the `results/` directory:

---

- `test_results.json` - Complete metrics in JSON format

## 🔧 Configuration- `training_history.json` - Training progression

- `confusion_matrix.png` - Confusion matrix visualization

Edit thresholds in `run_dashboard.py`:- `roc_curve.png` - ROC curve

- `precision_recall_curve.png` - PR curve

```python- `training_curves.png` - Loss and accuracy curves

self.ACTIVITY_WINDOW = 10   # Detection window (seconds)- `test_report.txt` - Human-readable report

self.ATTACK_COOLDOWN = 30   # Alert persistence (seconds)

```---



Attack rate thresholds:## 📁 Project Structure

```python

ICMP_FLOOD_RATE = 80      # packets/sec```

TCP_FLOOD_RATE = 200      # packets/secAI-Model/

UDP_FLOOD_RATE = 200      # packets/sec├── Dataset/

HTTP_FLOOD_RATE = 150     # packets/sec│   ├── CIC-BCCC-NRC-ACI-IOT-2023/      # Primary training

DOS_RATE = 300            # packets/sec│   ├── CIC-BCCC-NRC-IoMT-2024/          # Secondary training

```│   └── CIC-BCCC-NRC-Edge-IIoTSet-2022/  # Testing (unseen)

├── src/

---│   ├── config.py              # Configuration parameters

│   ├── preprocessing.py       # Data preprocessing

## 📝 License│   ├── graph_construction.py  # Dynamic graph building

│   ├── model.py               # ST-GAT architecture

MIT License│   ├── training.py            # Training pipeline

│   ├── testing.py             # Testing & evaluation

---│   └── main.py                # Main execution script

├── models/

## 👥 Authors│   ├── stgat_model.pt         # Trained model

│   └── scaler.joblib          # Feature scaler

- A-Sakthi├── results/

│   ├── test_results.json

---│   ├── confusion_matrix.png

│   └── ...

## 🙏 Acknowledgments├── stgat_env/                 # Virtual environment

├── requirements.txt

- PyTorch Geometric team└── README.md

- Scapy project```

- D3.js visualization library

---

## 🔬 Technical Details

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| GAT Hidden Dim | 64 |
| GAT Heads | 8 |
| GAT Layers | 2 |
| GRU Hidden Dim | 128 |
| GRU Layers | 2 |
| Dropout | 0.3 |
| Learning Rate | 1e-3 |
| Epochs | 25 |
| Batch Size | 32 |

### Class Imbalance Handling

- Inverse frequency class weighting
- Focal loss option for severe imbalance
- Stratified temporal split

---

## 📝 Citation

If you use this project, please cite:

```
ST-GAT: Spatio-Temporal Graph Attention Network for Dynamic Intrusion Detection
AI Model Project, 2026
```

---

## 📄 License

This project is for academic and research purposes.

---

## 🤝 Acknowledgments

- CIC (Canadian Institute for Cybersecurity) for the datasets
- PyTorch Geometric team for the GNN framework
