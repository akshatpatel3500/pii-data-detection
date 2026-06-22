# PII Data Detection

Detecting **personally identifiable information (PII)** in student writing using transformer-based token classification (NER), built for Kaggle's *PII Data Detection* competition (The Learning Agency Lab).

## Problem

Educational datasets often contain student PII — names, emails, phone numbers, usernames, addresses, and IDs — that must be found and removed before the data can be shared. This project automatically locates PII spans in free-text documents so they can be redacted.

## Approach

- **Token classification (NER):** fine-tuned transformer models (Hugging Face) label each token with its PII type
- **Model ensembling:** predictions from multiple models are averaged (softmax) for more robust results
- **ONNX quantization:** models are converted to ONNX with mixed-precision quantization for fast inference
- **Regex post-processing:** emails, phone numbers, and URLs are caught with targeted regular expressions to complement the model
- **Span reconstruction:** token-level predictions are mapped back to character spans for the final output

## Tech Stack

Python · PyTorch · Hugging Face Transformers · spaCy · ONNX Runtime · NumPy · pandas

## Notes

This is a **Kaggle inference notebook** — it references Kaggle dataset paths (`/kaggle/input/...`) and pre-trained model weights hosted on Kaggle, so it is best viewed/run within the Kaggle environment. The notebook is included here to showcase the modeling approach: transformer-based NER, ensembling, ONNX optimization, and rule-based post-processing.

## Files

- `pii-data-detection.ipynb` — the full inference pipeline (config → preprocessing → inference & quantization → final predictions)
