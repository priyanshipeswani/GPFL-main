# Enhancing Global and Personalized Federated Learning (GPFL)

This repository contains our work on reproducing, analyzing, and extending the **Global and Personalized Federated Learning (GPFL)** framework. Our contributions include rigorous reproduction of the original results, extensive hyperparameter tuning for stability and accuracy, and a **novel extension: Prototype-Diversity Client Selection** to further improve learning under heterogeneous (non-IID) data conditions.  

 For a detailed technical explanation, methodology, and results, please refer to the full [report](./MCA_REPORT.pdf).  

---

##  Overview

Federated Learning (FL) allows multiple clients to collaboratively train models without sharing raw data. However, **non-IID data distributions** across clients often degrade performance. GPFL addresses this by **decoupling global and personalized representations** via prototype-based learning.  

In this project, we:

-  **Reproduce** the GPFL framework and validate results against the original paper.  
-  **Introduce hyperparameter tuning strategies** (learning rate scheduling, EMA aggregation, etc.) to improve performance.  
-  **Propose a novel extension — Prototype-Diversity Client Selection**, which ensures diverse client participation and reduces prototype collapse.  
-  **Evaluate extensively** on CIFAR-100, Tiny ImageNet, and Fashion-MNIST under different non-IID conditions (pathological & practical skew).  

---

## Contributions

1. **Reproduction of GPFL**  
   - Implemented the full GPFL pipeline.  
   - Verified reproduced results closely match the paper under both pathological and practical label skew conditions.  

2. **Hyperparameter Tuning**  
   - Introduced **CosineAnnealingLR** learning rate scheduling for smoother convergence.  
   - Applied **Exponential Moving Average (EMA) aggregation** to stabilize global updates.  
   - Achieved up to **6% accuracy improvement** on CIFAR-100.  

3. **Novel Extension: Prototype-Diversity Client Selection**  
   - Designed a **greedy client selection algorithm** that maximizes diversity in prototype space.  
   - Clients with **unique class prototypes** are prioritized, mitigating redundancy and improving generalization.  
   - Outperformed baseline GPFL by **≈6% accuracy gain** under non-IID conditions. 

   ---

## Disclaimer

This work is a reproduction and extension of the Global and Personalized Federated Learning (GPFL) framework, carried out **strictly for educational and academic purposes**.  
I do not claim ownership of the original GPFL framework or its contributions, and no explicit permission has been obtained from the original authors.  
All rights remain with the respective authors of the GPFL paper.  
 

```bibtex
@report{gpfl-enhanced,
  title={Enhancing GPFL: Reproduction, Hyperparameter Tuning, and Novel Extensions for Non-IID Federated Learning},
  author={Priyanshi Peswani},
  year={2025},
  institution={Indian Institute of Technology}
}
```



