# BUDS-Net
High-resolution remote sensing image segmentation
is often affected by intra-class spectral variability and high
frequency information attenuation. The former causes frag
mented predictions within homogeneous regions, while the lat
ter weakens fine-grained boundary representation and leads
to the adhesion of adjacent objects. Existing methods usually
address these issues separately through feature enhancement
or boundary supervision, lacking a unified modeling of the
relationship between regional inconsistency and boundary degra
dation. To this end, this paper proposes a  Boundary and Uncertainty Driven Dynamic Segmentation Network , which incorporates pixel level uncertainty as an explicit guidance signal in feature fusion,

structural enhancement, and dynamic prediction. Specifically,
the Frequency-Selective Deformable Coupling (FSDC) module
performs frequency-selective modeling on the deepest feature
to compensate for high-frequency structural details lost during
downsampling. The Uncertainty-Guided Fusion (UGF) module
progressively evolves structural ambiguity maps to adaptively
coordinate shallow spatial details and deep semantic features.
The Uncertainty-driven Dynamic Head (UDH) further uses
prediction entropy to modulate feature responses and spatial
sampling locations, enabling region-adaptive receptive field mod
eling. In addition, a joint uncertainty-boundary constraint loss
is designed to align uncertainty distributions with geometric
structures extracted from ground-truth labels. Experiments on
the ISPRS Vaihingen, ISPRS Potsdam, and LoveDA datasets
show that BUDD-Net effectively alleviates regional fragmentation
and boundary adhesion. Compared with the baseline, BUDD-Net
improves mIoU by 3.75, 1.79 percentage points on Vaihingen,
Potsdam respectively. 
<img width="2719" height="1484" alt="fig2" src="https://github.com/user-attachments/assets/76363c7d-11c7-4af8-977a-f50afce98932" />
