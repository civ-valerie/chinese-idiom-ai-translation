# Context-Dependent Chinese Chengyu Disambiguation Benchmark

- **Acceleration Device:** `mps`
- **Split Scheme:** `Stratified Random`
- **Train Samples:** 420
- **Validation Samples:** 60
- **Test Samples:** 120

## Model Performance Comparison

| Model Architecture                           |   Accuracy |   Macro F1 |   Macro Prec |   Macro Rec |   Idiomatic F1 |   ROC-AUC |
|----------------------------------------------|------------|------------|--------------|-------------|----------------|-----------|
| TF-IDF + Logistic Regression                 |     0.9    |     0.8993 |       0.9114 |      0.9    |         0.8909 |    0.9525 |
| TF-IDF + SVC (RBF)                           |     0.8833 |     0.8822 |       0.8993 |      0.8833 |         0.8704 |    0.9542 |
| BERT Sequence Classifier (bert-base-chinese) |     0.9917 |     0.9917 |       0.9918 |      0.9917 |         0.9916 |    0.9989 |
| LLM Zero-Shot (deepseek: deepseek-chat)      |     0.775  |     0.7484 |       0.8548 |      0.75   |         0.8302 |    0.8939 |

## Confusion Breakdown

### TF-IDF + Logistic Regression
- True Negatives (Literal): 59
- False Positives (Predicted Idiomatic, Actually Literal): 1
- False Negatives (Predicted Literal, Actually Idiomatic): 11
- True Positives (Idiomatic): 49

### TF-IDF + SVC (RBF)
- True Negatives (Literal): 59
- False Positives (Predicted Idiomatic, Actually Literal): 1
- False Negatives (Predicted Literal, Actually Idiomatic): 13
- True Positives (Idiomatic): 47

### BERT Sequence Classifier (bert-base-chinese)
- True Negatives (Literal): 60
- False Positives (Predicted Idiomatic, Actually Literal): 0
- False Negatives (Predicted Literal, Actually Idiomatic): 1
- True Positives (Idiomatic): 59

### LLM Zero-Shot (deepseek: deepseek-chat)
- True Negatives (Literal): 9
- False Positives (Predicted Idiomatic, Actually Literal): 9
- False Negatives (Predicted Literal, Actually Idiomatic): 0
- True Positives (Idiomatic): 22

