# Identity-Editing-of-Real-Radar-

Hello, congrats u find my repo. In this project, I compared the performance of cross-subject generalisation performance under a LOSO protocol, and for the downstream task, I'm planning to measure the performance and probability of being judged as the source or the target on the extra fixed subjects, they are from ambient datasets, the same dataset but never used in LOSO strategy, also synthetic identity. 

To train the model, simply call:  train_model (fold = 7, /path/to/your/model, ...), under sage_in_all.py,. then run sage_in_all.py by python sage_in_all.py

To evaluate, simply call python eval_all_method.py, 

To plot them, simply call python plot_all_method.py
