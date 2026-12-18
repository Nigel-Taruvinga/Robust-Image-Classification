# Project Development Prompts and Decisions

**Author:** Nigel Taruvinga  
**Project:** Enhancing the Robustness of Deep Neural Networks Against Image Corruptions  
**AI tool:** Claude (Anthropic), used as a technical and research assistant

## Purpose of this file

This document records the main development questions, technical directions, and decisions that shaped the project. The entries below are **representative summaries of the prompts and decisions**, not verbatim quotations of every interaction.

Author defined the project objective, selected the research direction, made the documented experimental-scope decisions, ran the experiments, reviewed the outputs, and used follow-up questions to refine the implementation and analysis. Claude provided guidance, technical explanations, implementation suggestions, and assistance with model and evaluation design. The final experiments and reported results are those produced by the project runs.

## Development prompts and decisions

| # | Development focus | Representative prompt / direction from the author | Resulting work and author decision |
|---|---|---|---|
| 1 | Research scope | Develop a controlled study of image-classification robustness under common image corruptions, building on my earlier work detecting corrupted CIFAR-10 images with a convolutional autoencoder. Focus this project on classifying corrupted images correctly rather than detecting corruption. | Established the research question and distinguished this classification study from the earlier anomaly-detection project. |
| 2 | Experimental design | Propose an experiment that can isolate the effects of model depth, ImageNet pretraining, and corruption-aware augmentation. Keep the data split and evaluation protocol consistent across models. | Adopted a four-model comparison: baseline CNN, ResNet-18 trained from scratch, ImageNet-pretrained ResNet-18, and an augmented pretrained ResNet-18. |
| 3 | Model selection | Compare a compact CNN with ResNet-18 for CIFAR-10. Explain the trade-offs in capacity, residual connections, transfer learning, compute requirements, and suitability for a controlled comparison. | Used the CNN as a baseline and ResNet-18 to examine the effects of depth and pretraining separately. Claude provided model-selection guidance; the author selected the four-model study design. |
| 4 | Dataset and leakage control | Design the data protocol using CIFAR-10 for training and validation and CIFAR-10-C strictly for final robustness evaluation. Specify a reproducible stratified validation split and prevent test-corruption leakage. | Used a fixed-seed 45,000/5,000 stratified training/validation split. CIFAR-10-C was reserved for final evaluation and was not used for training, early stopping, or hyperparameter selection. |
| 5 | Robustness methodology | Recommend corruption-aware augmentation methods for noise and blur, and explain how to evaluate transfer to corruption families not explicitly targeted during training. | Investigated AugMix, Gaussian-noise augmentation, and Gaussian blur. Defined noise and blur as targeted (“seen”) families and weather and digital corruptions as “unseen” families. |
| 6 | Evaluation protocol | Define metrics that distinguish clean predictive performance from robustness. Include mean accuracy across corruption types and severities, accuracy degradation from clean data, family-level results, class-level analysis, and statistical comparisons. | Used clean accuracy, mean corrupted accuracy (mCA), degradation, relative mCE, seen/unseen accuracy, macro F1, confusion matrices, and paired Wilcoxon signed-rank tests. |
| 7 | Training and implementation | Help structure a reproducible PyTorch training pipeline with consistent optimization settings, validation-based checkpoint selection, mixed precision, and efficient GPU execution. Explain the purpose and limitations of each implementation choice. | Developed the common training and evaluation workflow, with separate configurations for scratch and pretrained models. Training and validation results were retained for inspection. |
| 8 | Compute and execution planning | Adapt the workflow for Google Colab with an NVIDIA T4 GPU. Account for session interruptions, large dataset downloads, and the need to resume completed model/seed runs without repeating work. | Used cached datasets, per-run result files, resumable execution, and quick/synthetic modes for checking non-training parts of the workflow. |
| 9 | Debugging and error analysis | Inspect unexpected model behavior rather than relying only on aggregate accuracy. For any large class-level or corruption-specific failure, identify the affected classes and corruption severity and propose diagnostic plots. | Investigated the pretrained ResNet-18 collapse under severe Gaussian noise using a confusion matrix. The analysis showed excessive predictions of the “cat” class and motivated targeted corruption-aware training. |
| 10 | Ablation study | Design an ablation that separates the contribution of AugMix from Gaussian-noise and Gaussian-blur augmentation while keeping the pretrained architecture and training settings comparable. | Compared AugMix-only, noise/blur-only, and combined augmentation. The author included the ablation to assess component contributions and training-cost trade-offs. |
| 11 | Result interpretation | Compare all model results using the same metrics. Explain why higher clean accuracy does not necessarily imply greater corruption robustness, and distinguish gains on targeted and untargeted corruption families. | Interpreted the three-seed results, corruption-family breakdowns, severity trends, statistical tests, and ablation results. The final report emphasizes both performance gains and remaining weaknesses. |
| 12 | Reproducibility and communication | Organize the executed notebook, result files, figures, configuration, prompts, dependencies, and report so that another reader can inspect the evidence without having to reproduce every training run. | Prepared the repository structure and documentation, including execution outputs and a record of the project-development prompts and decisions. |

## Division of responsibilities

### Author contributions

The author established the project objective and research question; chose to focus on CIFAR-10/CIFAR-10-C image classification; set the intended controlled comparison; selected the project scope and deliverables; ran the training and evaluation workflow on Google Colab; reviewed model outputs and diagnostic plots; examined the noise-related failure; included and assessed the augmentation ablation; and interpreted the experimental findings for the report.

The author also directed the development process through iterative prompts and follow-up requests, checked whether suggested approaches addressed the research question, and used the observed results to guide further analysis.

### Claude's assistance

Claude (Anthropic) was used as a technical assistant. It provided guidance on model selection, evaluation techniques, and the design and implementation of the baseline CNN and pretrained ResNet-18. It also helped explain relevant methods, suggest implementation approaches, structure parts of the experimental workflow, and support debugging and presentation of results.

Claude's suggestions were reviewed in the context of the project requirements and experimental evidence. This description does not imply that every technical decision or every line of code was independently authored by the student; it distinguishes the student's research direction, experimental execution, review, and interpretation from the AI assistant's guidance and implementation support.
