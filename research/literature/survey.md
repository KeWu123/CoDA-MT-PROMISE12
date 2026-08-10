# Literature Survey

## Landscape Map

| Direction | Representative work | What it already covers | Consequence for this project |
|---|---|---|---|
| EMA teacher baseline | Mean Teacher, NeurIPS 2017 | Weight-averaged teacher and consistency under independent noise | The no-Copy-Paste baseline is Mean Teacher, not BCP |
| Cross-set mixing | BCP, CVPR 2023 | Bidirectional labeled/unlabeled Copy-Paste and distribution-gap argument | Do not propose another rectangular or mask-based paste as the core idea |
| Strong multi-view perturbation | UniMatch, CVPR 2023 | Two strong image streams plus feature perturbation | Must compare to a tuned weak-to-strong baseline |
| Augmentation-centric SSL | AugSeg, CVPR 2023 | Continuous-strength intensity transforms and confidence-adaptive labeled injection | Confidence-adaptive strength alone is not novel |
| Reliability-guided mixing | ABD, CVPR 2024 | Replace unreliable regions with reliable regions across views; inverse strategy on labels | Region confidence and patch exchange are crowded |
| Patch rearrangement | PSC, MICCAI 2024 | Labeled-unlabeled and unlabeled-unlabeled patch shuffling | Patch shuffling has artifact/novelty concerns |
| Shape/edge overlay | OMF, MICCAI 2024 | Overlay augmentation and differentiated teacher/student inputs | Edge-aware mixing is already occupied |
| Multi-domain augmentation | MiDSS, CVPR 2024 | Copy-Paste intermediate domains plus progressive Fourier amplitude style transfer | Multi-center style transfer must avoid merely reusing Fourier/mixing ideas |
| PROMISE12 fusion | SF-DA, ICASSP 2025 | Self-symmetric flipping plus cross-sample stitching on ACDC and PROMISE12 | Direct collision with flip+fusion proposals |
| Learning-progress adaptation | DPCL, 2025/2026 journal publication | Difficulty- and progress-aware image perturbation plus feature perturbation; reports PROMISE12 | Progress-based magnitude scheduling is not enough |
| Anatomy-preserving intensity | Anatomy-Preserving Consistency Training, IVC 2026 | Fixed nonlinear grayscale perturbation plus feature/output consistency | "Preserve anatomy with intensity transforms" alone is occupied |
| Frequency consistency | FRCNet, MICCAI 2024 and follow-ups | Frequency and region consistency | Fourier/wavelet novelty is crowded |
| Current generative medical SSL | SemiGDA, CVPR 2026 | Image/mask dual-distribution generative alignment | Current top-venue baseline; not augmentation-focused but important |
| Current uncertainty SSL | HESS, CVPR 2026 | Dirichlet evidential uncertainty for pseudo-label selection | Softmax confidence is no longer a sufficient reliability contribution |
| Dynamic uncertainty consistency | DyCON, CVPR 2025 | Reweights voxel consistency and contrastive learning by predictive uncertainty | Uncertainty weighting is occupied; target transformation must be distinguished from loss weighting |
| Coupled degradation and label entropy | Supervised Mollification, AISTATS 2025 | Couples input noise/blur severity with label smoothing for supervised classification | Direct conceptual support and closest collision; the new work must contribute dense, spatial, pseudo-label-specific coupling |
| Spatial label smoothing | GeoLS, MIDL 2024 | Image-gradient/geodesic soft labels for supervised medical segmentation | Spatial or image-aware smoothing alone is occupied |
| Soft pseudo-labels | Enhanced Soft Label, ICCV 2023 | Dynamic dominant-class soft targets for semi-supervised segmentation | Soft pseudo-labels alone are occupied; augmentation-channel conditioning is the differentiator |
| Pre/post augmentation regional supervision | SGRS-Net, MICCAI 2025 | Synergy-guided region partition after mix augmentation | Transformation-response selection is close to ViSA; avoid making it the headline |
| Generative augmentation | MatchMask, CVPR 2026 | Mask-centric diffusion augmentation and semi-supervised extension | A diffusion generator would require a substantially distinct medical contribution |
| Risk-controlled augmentation | Conformal Data Augmentation, ICLR 2026 desk-rejected submission | Conformal filtering of synthetic data in classification/table tasks | Useful adjacent concept, but not yet semi-supervised dense view selection |

## Unoccupied or Weakly Occupied Gap

The survey did not identify a clear top-venue method that, within one Mean Teacher step, evaluates multiple candidate views using two separate model responses:

- teacher self-consistency as transformation validity;
- student-teacher discrepancy as learning utility;
- constrained selection of the hardest valid view.

This gap must still be checked again before submission, especially against papers released after August 2026.

The second outer-loop search found a stronger candidate gap. Weak-to-strong segmentation methods transform the image while normally retaining a hard or equally sharp pseudo-target. The search found supervised classification work coupling global input degradation and label smoothing, and medical SSL work weighting losses with predictive uncertainty, but did not find a top-venue method that **spatially transforms dense pseudo-label entropy according to the local evidence removed by the augmentation**. This is narrower and more defensible than claiming that label smoothing or uncertainty-aware consistency is new.

## Most Relevant Primary Sources

- [BCP, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Bai_Bidirectional_Copy-Paste_for_Semi-Supervised_Medical_Image_Segmentation_CVPR_2023_paper.html)
- [UniMatch, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Yang_Revisiting_Weak-to-Strong_Consistency_in_Semi-Supervised_Semantic_Segmentation_CVPR_2023_paper.html)
- [AugSeg, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Zhao_Augmentation_Matters_A_Simple-Yet-Effective_Approach_to_Semi-Supervised_Semantic_Segmentation_CVPR_2023_paper.html)
- [ABD, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Chi_Adaptive_Bidirectional_Displacement_for_Semi-Supervised_Medical_Image_Segmentation_CVPR_2024_paper.html)
- [MiDSS, CVPR 2024](https://arxiv.org/abs/2404.08951)
- [OMF, MICCAI 2024](https://papers.miccai.org/miccai-2024/585-Paper0481.html)
- [PSC, MICCAI 2024](https://papers.miccai.org/miccai-2024/586-Paper0942.html)
- [FRCNet, MICCAI 2024](https://papers.miccai.org/miccai-2024/340-Paper0245.html)
- [SF-DA, ICASSP 2025](https://doi.org/10.1109/ICASSP49660.2025.10889068)
- [SemiGDA, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Huang_SemiGDA_Generative_Dual-distribution_Alignment_for_Semi-Supervised_Medical_Image_Segmentation_CVPR_2026_paper.html)
- [HESS, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Mai_From_Softmax_to_Dirichlet_Evidential_Learning_for_Semi-supervised_Semantic_Segmentation_CVPR_2026_paper.html)
- [DyCON, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Assefa_DyCON_Dynamic_Uncertainty-aware_Consistency_and_Contrastive_Learning_for_Semi-supervised_Medical_CVPR_2025_paper.html)
- [Supervised Mollification, AISTATS 2025](https://proceedings.mlr.press/v258/heinonen25a.html)
- [GeoLS, MIDL 2024](https://proceedings.mlr.press/v227/vasudeva24a.html)
- [Enhanced Soft Label, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Ma_Enhanced_Soft_Label_for_Semi-Supervised_Semantic_Segmentation_ICCV_2023_paper.html)
- [SGRS-Net, MICCAI 2025](https://papers.miccai.org/miccai-2025/0890-Paper1721.html)
- [MatchMask, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Lin_MatchMask_Mask-Centric_Generative_Data_Augmentation_for_Label-Scarce_Semantic_Segmentation_CVPR_2026_paper.html)
- [PROMISE12 challenge paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4137968/)

## Search Caveat

This is a targeted bootstrap survey, not a completed systematic review. Search emphasized primary conference pages, papers, and official repositories. Journal/preprint collisions were included when they directly threatened the proposed novelty.
