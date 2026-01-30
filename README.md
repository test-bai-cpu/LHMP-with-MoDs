<div align="center">

<h1>Long-Term Human Motion Prediction Using Spatio-Temporal Maps of Dynamics</h1>

[Yufei Zhu](https://test-bai-cpu.github.io/index.html) · [Andrey Rudenko](https://scholar.google.com/citations?user=BlSfMYwAAAAJ&hl=en) · [Tomasz P. Kucner](https://scholar.google.com/citations?user=ByjVNHoAAAAJ&hl=en) · [Achim J. Lilienthal](https://www.ce.cit.tum.de/pins/team/achim-j-lilienthal/) · [Martin Magnusson](https://scholar.google.com/citations?user=s9fPUg8AAAAJ&hl=en)

Örebro University, Technical University of Munich

📄 *IEEE Robotics and Automation Letters (RA-L), 2025*
</div>


Implementation of RA-L'25 paper: "Long-Term Human Motion Prediction Using Spatio-Temporal Maps of Dynamics"


## 📌 Abstract
Long-term human motion prediction (LHMP) is important for the safe and efficient operation of autonomous robots and vehicles in environments shared with humans. Accurate predictions are important for applications including motion planning, tracking, human-robot interaction, and safety monitoring. In this paper, we exploit Maps of Dynamics (MoDs), which encode spatial or spatio-temporal motion patterns as environment features, to achieve LHMP for horizons of up to 60 seconds. We propose an MoD-informed LHMP framework that supports various types of MoDs and includes a ranking method to output the most likely predicted trajectory, improving practical utility in robotics. Further, a time-conditioned MoD is introduced to capture motion patterns that vary across different times of day. We evaluate MoD-LHMP instantiated with three types of MoDs. Experiments on two real-world datasets show that MoD-informed method outperforms learning-based ones, with up to 50\% improvement in average displacement error, and the time-conditioned variant achieves the highest accuracy overall.

## 🧠 Method

We address long-term human motion prediction using **Maps of Dynamics (MoDs)**, which is environment-centric representations that encode spatial or spatio-temporal human motion patterns.

Our framework, **MoD-LHMP**, uses MoDs as structured priors to guide trajectory prediction over long horizons. The method is modular and supports different MoD formulations, enabling adaptation to diverse environments and temporal dynamics.

### MoD Variants Used in This Work

We instantiate MoD-LHMP with the following types of MoDs:

1. **CLiFF-map**  
   A spatial MoD that models human motion distributions conditioned on location. Using Semi-Wrapped Gaussian Mixture Model, for bivarate variable gaussin on speed and orientation.

2. **Time-Conditioned CLiFF-map**  
   An extension of CLiFF-map that conditions motion patterns on the time of day, allowing the model to capture temporal variations in human behavior.

3. **STeF-map**  
   A spatio-temporal MoD designed to represent periodic motion patterns in structured environments.

By incorporating spatio-temporal priors through MoDs and ranking generated *K* trajectories, the proposed approach enables accurate and reliable long-term human motion prediction in real-world settings.

## 🛠️ TODO
- [x] ATC Dataset
- [x] LHMP with CLiFF-map, Time-Conditioned-CLiFF-map
- [ ] LHMP with STeF-map
- [ ] Edinburgh Dataset
- [ ] Figure Generation

## 📬 Contact
For questions about the paper, code, datasets, or baselines, welcome to contact us:  
**Yufei Zhu** — yufei.zhu@oru.se

## 📎 Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@ARTICLE{zhu2025modlhmp,
  author={Zhu, Yufei and Rudenko, Andrey and Kucner, Tomasz P. and Lilienthal, Achim J. and Magnusson, Martin},
  journal={IEEE Robotics and Automation Letters}, 
  title={Long-Term Human Motion Prediction Using Spatio-Temporal Maps of Dynamics}, 
  year={2025},
  volume={10},
  number={11},
  pages={12229-12236},
  doi={10.1109/LRA.2025.3619831}}
```


## Run Experiments

### 🧰 Environment Setup
Python virtual environment (`venv`) with **Python 3.8+**.
To create and activate a virtual environment: 

```bash
python3 -m venv mod_lhmp_env
source mod_lhmp_env/bin/activate
pip install -r requirements.txt
chmod +x run-atc-hour.sh
./run-atc-hour.sh
```


### 📁 Folder Structure

- `dataset/`: contains `./atc` and `./edinburgh` trajectories (both downsampled to **1 Hz**)
- `MoDs/`: contains MoDs for both datasets:
  - CLiFF-map
  - Time-Conditioned CLiFF-map
  - STeF-map
- `results/`: evaluation outputs (saved under this directory)


### ▶️ Run

A shell script `run-atc-hour.sh` is provided as an example to run `main_atc.py` with the required command-line arguments.

After generating predictions over the dataset, per-trajectory prediction outputs are saved under `results/`.  
Use `analyse_results.ipynb` to aggregate results across trajectories and report mean/std **ADE** and **FDE**.

To generate Qualitative examples for prediction results, 