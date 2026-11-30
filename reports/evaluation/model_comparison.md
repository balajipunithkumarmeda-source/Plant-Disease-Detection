# Model comparison (validation split, 6,540 images)

| Metric | Custom CNN | EfficientNet-B0 |
|---|---:|---:|
| Validation accuracy | 99.01% | 99.40% |
| Macro precision | 0.9862 | 0.9897 |
| Macro recall | 0.9872 | 0.9922 |
| Macro F1 | 0.9865 | 0.9909 |
| Weighted F1 | 0.9901 | 0.9941 |
| Validation loss | 0.0275 | 0.0196 |
| Misclassified images | 65 | 39 |
| Best epoch / epochs trained | 15 / 15 | 6 / 6 |
| Parameters | 2,363,654 | 4,056,226 |
| Inference throughput (img/s) | 112.1 | 113.9 |

**Lowest per-class F1, Custom CNN:** Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot (0.891), Corn_(maize)___Northern_Leaf_Blight (0.933), Tomato___Early_blight (0.951), Tomato___Late_blight (0.966), Potato___Late_blight (0.971)

**Lowest per-class F1, EfficientNet-B0:** Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot (0.929), Potato___healthy (0.944), Tomato___Early_blight (0.957), Corn_(maize)___Northern_Leaf_Blight (0.965), Tomato___Tomato_mosaic_virus (0.979)

## Recommendation

**EfficientNet-B0** has the higher validation macro F1 (0.9909) and accuracy (99.40%). Macro F1 is the primary criterion because it weights all 38 classes equally despite class imbalance.

Selection used the validation split only. The official test set has not been evaluated and should be used once, for the selected model.
