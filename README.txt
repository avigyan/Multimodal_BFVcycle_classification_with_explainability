Author: Avigyan Sinha

This project takes a multimodal deep learning approach to classify ocular Blood Flow Velocity (BFV) wave cycles (corresponding to each cardiac cycle) into "Acceptable" (i.e., suitable for further analysis in diagnostics) or "Noisy" (i.e., to be discarded) by using a combination of corresponding 2D retinal Laser speckle contrast image (LSCI) sequences and 1D blood flow velocity wave cycles as inputs. The prediction output of the multimodal deep learning model can be explained (to ensure its trustworthiness) with respect to each input modality, using Gradient-weighted Class Activation Mapping (Grad-CAM), which creates a heatmap to show which parts of each input are most important for the deep learning model's decision.

The project has been tested with Python 3.10.19, and other Python library requirements are summarized in "requirements.txt".

Commands used:
1) To train: python multimodal_BFVcycle_classification_train.py 
(trained model saved as "multiModel.h5")

2) To test: python multimodal_BFVcycle_classification_test.py
(loads model "multiModel.h5", uses Grad-CAM for trustworthiness and explainability)


Sample test results (Grad-CAM heatmap plots for each input modality) are included in the "Results" folder. Corresponding heatmap pairs of both input modalities for a particular test example are indicated by the numbered suffix in the .png image filenames in this folder. 