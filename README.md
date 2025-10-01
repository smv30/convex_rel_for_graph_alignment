# Convex Relaxation Simulations

This project contains simulation scripts for evaluating convex relaxations of the graph matching problem. This code is companion to the paper: https://arxiv.org/abs/2503.05323 

---

## Setup

### 1. Create Conda environment
```bash
conda create -n convex_relaxation python=3.9
```

### 2. Activate the environment
```bash
conda activate convex_relaxation
```

### 3. Install requirements
```bash
pip install -r requirements.txt
```

---

## Running Simulations

The main script is **`test_convex_relaxations.py`**, which accepts four arguments:

- **`-a` : Algorithm**
  - `1` → Birkhoff Relaxation  
  - `2` → Simplex Relaxation  
  - `4` → GRAMPA  

- **`-n` : Number of vertices**
  - `{100, 200, 300, 400, 500}`  

- **`-s` : Noise parameter (σ)**
  - For **Figure 1**: `{0, 0.1, 0.2, …, 1.0}`  
  - For **Figure 2**: `{0, 0.01, 0.02, …, 0.1}`  

- **`-r` : Repeat index**
  - `{1, 2, …, 10}` (each sim repeated 10 times)

### Example
```bash
python test_convex_relaxations.py -a 1 -n 200 -s 0.3 -r 5
```

➡️ All simulation results are stored in a folder **`sim_results/`** inside the working directory.  
If it does not exist, it will be created automatically.  

---

## Post-Processing and Plotting

After simulations are complete, generate plots using **`post_process.py`**:

```bash
python post_process.py --plot comparing_algos
python post_process.py --plot birkhoff_vs_n
python post_process.py --plot error_vs_n
python post_process.py --plot sigma_vs_n
```

Where `--plot` must be one of:

- `comparing_algos`  
- `birkhoff_vs_n`  
- `error_vs_n`  
- `sigma_vs_n`  

---

## Folder Structure

```
project_root/
│── test_convex_relaxations.py   # main simulation runner
│── post_process.py              # script for processing and plotting results
│── convex_relaxation_CVXPY.py   # script that runs the CVXPY optimization
│── graph_simulation.py          # generates correlated GOE matrices
│── projections.py               # performs Hungarian projection
│── sim_metadata.py              # enums to refer to different convex relaxations
│── requirements.txt.            # list of packages to be installed
│── sim_results/                 # output folder (auto-created)
└── README.md
```
