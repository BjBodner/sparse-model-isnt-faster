# Sources

References used by the article, with the claim each one supports.

- D. Blalock, J. J. Gonzalez Ortiz, J. Frankle and J. Guttag, [What is the State of Neural Network Pruning?](https://arxiv.org/abs/2003.03033) (2020), MLSys 2020  
  *Supports:* 81 papers; size reduction and theoretical (FLOP) speedup are by far the most commonly reported (App. A); 'speedup' is sometimes wall time, sometimes a FLOP ratio (Sec. 4); FLOPs are a loose proxy for latency (Sec. 2)
- M. Paganini, [Pruning Tutorial](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html) (2019), PyTorch Tutorials  
  *Supports:* weight_orig parameter + weight_mask buffer; weight recomputed in a forward pre-hook; prune.remove makes it permanent
- H. Li, A. Kadav, I. Durdanovic, H. Samet and H. P. Graf, [Pruning Filters for Efficient ConvNets](https://arxiv.org/abs/1608.08710) (2017), ICLR 2017  
  *Supports:* filter pruning does not need sparse convolution libraries
- P. Michel, O. Levy and G. Neubig, [Are Sixteen Heads Really Better than One?](https://arxiv.org/abs/1905.10650) (2019), NeurIPS 2019  
  *Supports:* a large percentage of heads can be removed at test time
- S. Han, J. Pool, J. Tran and W. J. Dally, [Learning both Weights and Connections for Efficient Neural Networks](https://arxiv.org/abs/1506.02626) (2015), NeurIPS 2015  
  *Supports:* train, prune weights below a threshold, retrain
- T. Gale, E. Elsen and S. Hooker, [The State of Sparsity in Deep Neural Networks](https://arxiv.org/abs/1902.09574) (2019), arXiv:1902.09574  
  *Supports:* simple magnitude pruning achieves comparable or better results
- A. Mishra, J. Albericio Latorre, J. Pool et al., [Accelerating Sparse Deep Neural Networks](https://arxiv.org/abs/2104.08378) (2021), arXiv:2104.08378  
  *Supports:* 2:4 leads to twice the math throughput of dense matrix units (Ampere)
- J. Cai, [(beta) Accelerating BERT with semi-structured (2:4) sparsity](https://docs.pytorch.org/tutorials/advanced/semi_structured_sparse.html) (n.d., accessed Nov 2026), PyTorch Tutorials  
  *Supports:* needs an NVIDIA GPU with compute capability 8.0+
- S. Williams, A. Waterman and D. Patterson, [Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://doi.org/10.1145/1498765.1498785) (2009), Communications of the ACM 52(4)  
  *Supports:* left of the ridge point (low operational intensity) a kernel is memory-bound; SpMV sits there
- W. Wen, C. Wu, Y. Wang, Y. Chen and H. Li, [Learning Structured Sparsity in Deep Neural Networks](https://arxiv.org/abs/1608.03665) (2016), NeurIPS 2016  
  *Supports:* non-structured sparsity: very limited or negative speedups even above 95% sparsity (GPU, cuSPARSE) due to poor data locality; structured gave about twice the speedup
- T. Hoefler, D. Alistarh, T. Ben-Nun, N. Dryden and A. Peste, [Sparsity in Deep Learning: Pruning and growth for efficient inference and training in neural networks](https://jmlr.org/papers/v22/21-0366.html) (2021), JMLR 22(241)  
  *Supports:* unstructured keeps better accuracy per element; structured gets much higher computational performance on modern devices (Sec. 8.4)
- Z. Liu, M. Sun, T. Zhou, G. Huang and T. Darrell, [Rethinking the Value of Network Pruning](https://arxiv.org/abs/1810.05270) (2019), ICLR 2019  
  *Supports:* for structured pruning, fine-tuning gives comparable or worse results than training the pruned architecture from scratch
- PyTorch, [torch.sparse documentation](https://docs.pytorch.org/docs/stable/sparse.html) (n.d., accessed Nov 2026), PyTorch docs  
  *Supports:* CSR indices are int64 (default) or int32; 'If you want to use MKL-enabled matrix operations, use torch.int32'
- G. M. Amdahl, [Validity of the single processor approach to achieving large scale computing capabilities](https://doi.org/10.1145/1465482.1465560) (1967), AFIPS Spring Joint Computer Conference  
  *Supports:* sequential overhead puts an upper limit on speedup; later formalized as Amdahl's law
- T. Gale, M. Zaharia, C. Young and E. Elsen, [Sparse GPU Kernels for Deep Learning](https://arxiv.org/abs/2006.10901) (2020), SC20  
  *Supports:* existing kernels can't beat dense at moderate sparsity; theirs beat dense from as low as 71% (one problem, V100)
- Z. Wang, [Speeding up deep learning inference via unstructured sparsity](https://towardsdatascience.com/speeding-up-deep-learning-inference-via-unstructured-sparsity-c87e3137cebc/) (2020), Towards Data Science  
  *Supports:* SparseRT compile-time code generation, 2-3x on GPUs at 90% sparsity (fp32)
- E. Elsen, M. Dukhan, T. Gale and K. Simonyan, [Fast Sparse ConvNets](https://arxiv.org/abs/1911.09723) (2020), CVPR 2020  
  *Supports:* 1.3-2.4x faster than dense models of equal top-1 accuracy, single big core of a Snapdragon 835
- E. Kurtic, D. Campos, T. Nguyen et al., [The Optimal BERT Surgeon: Scalable and Accurate Second-Order Pruning for Large Language Models](https://arxiv.org/abs/2203.07259) (2022), EMNLP 2022  
  *Supports:* unstructured BERT-base in DeepSparse: 3.38x at 80%, 4.44x at 90% throughput (Table 17)
- E. Frantar and D. Alistarh, [SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot](https://arxiv.org/abs/2301.00774) (2023), ICML 2023  
  *Supports:* 50-60% unstructured and 2:4 in one shot; App. E: 1.82x at 50% on CPU with DeepSparse (OPT-2.7B)
- X. Ma, G. Fang and X. Wang, [LLM-Pruner: On the Structural Pruning of Large Language Models](https://arxiv.org/abs/2305.11627) (2023), NeurIPS 2023  
  *Supports:* keeps 94.97% of performance with 20% of parameters removed; large degradation at 50%
- J. Stallkamp, M. Schlipsing, J. Salmen and C. Igel, [The German Traffic Sign Recognition Benchmark: A multi-class classification competition](https://doi.org/10.1109/IJCNN.2011.6033395) (2011), IJCNN 2011  
  *Supports:* GTSRB; the authors' page says 'The data is free to use' and asks users to cite this paper (benchmark.ini.rub.de/gtsrb_dataset.html, archived 2024-11-09; official archive on sid.erda.dk by C. Igel)
- K. He, X. Zhang, S. Ren and J. Sun, [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) (2016), CVPR 2016  
  *Supports:* ResNet-18 architecture
- M. Xia, T. Gao, Z. Zeng and D. Chen, [Sheared LLaMA: Accelerating Language Model Pre-training via Structured Pruning](https://arxiv.org/abs/2310.06694) (2024), ICLR 2024  
  *Supports:* prunes LLaMA2-7B to 2.7B/1.3B using 3% of the compute of training from scratch
