# Nepali News Headline Classification

Predicting the topic of a Nepali news article from its headline alone.

> **Can a lightweight model classify headlines nearly as well as a large Transformer at a fraction of the computing cost?**

**Status:** Milestone 1 (project design). The experiments described below are planned, and no results are available yet.

## Overview

This is a single-label, multi-class classification task with eight categories. It is challenging because headlines are short (7.4 words on average), Nepali words take many suffixes, and some topics overlap, such as Politics and World.

A classical model and a compact Transformer will be compared against a larger Transformer benchmark, on both predictive quality and efficiency.

| Role | Model |
|---|---|
| Classical | Linear SVM with calibrated probabilities |
| Compact Transformer | DistilBERT multilingual |
| Benchmark | XLM-RoBERTa base |

## Dataset

[np20ng](https://huggingface.co/datasets/Suyogyart/np20ng) (Apache-2.0) contains 231,216 articles in 20 categories, collected from 10 Nepali news portals.

Eight categories are used, with 3,000 headlines sampled from each (24,000 in total):

| Category | Articles in full dataset |
|---|---:|
| Politics | 31,021 |
| Sports | 24,392 |
| Economy | 23,653 |
| Entertainment | 22,664 |
| World | 17,431 |
| Health | 9,469 |
| Technology | 6,427 |
| Education | 3,709 |

## Pipeline

```mermaid
flowchart TD
    A[(np20ng dataset)] --> B[Cleaning: remove empty and repeated headings, Unicode NFC]
    B --> C[Sampling: 8 categories x 3,000 headlines]
    C --> D[Stratified split: 80 / 10 / 10]
    D --> E[Remove punctuation and stop words]
    D --> F[Subword tokenisation]
    E --> G[Bag of Words / word TF-IDF / char TF-IDF]
    G --> H[Linear SVM, calibrated]
    F --> I[Fine-tune DistilBERT and XLM-RoBERTa]
    H --> J[Evaluation on test set]
    I --> J
    J --> K[LIME explanations]
    K --> L[Model comparison]
```

## Method

**Preprocessing**
- Empty headings and every copy of any repeated heading are removed, then text is normalised to Unicode NFC.
- For the SVM, punctuation (including `।`), extra spaces and common Nepali stop words are removed. Transformer input stays close to the original text.
- Stemming and lemmatisation are not applied. Character n-grams capture shared word stems instead.

**Features**
- Bag of Words, word TF-IDF (single words and pairs) and character TF-IDF (2 to 5 characters, within word boundaries) are compared on the validation set. The one with the highest macro F1 is used in the final SVM.
- Vectorisers are fitted on the training set only, to avoid data leakage.
- Transformers learn contextual embeddings from subword tokens.

**Evaluation**
- Accuracy, macro precision, macro recall, macro F1 and confusion matrices.
- Training time, prediction time and model size.

**Explainability**
- LIME estimates each word's influence on a prediction. Explanations are local and can vary between runs, so a fixed random seed is used.

## Limitations

- Labels come from each portal's category section and were not individually checked by annotators.
- Balanced sampling does not reflect how often each topic appears in real news.
- Portals contribute unevenly, so a model may learn a portal's writing style as well as the topic.

## Tools

Python on Google Colab (GPU), pandas, NumPy, Hugging Face `datasets` and `transformers`, PyTorch, scikit-learn, LIME, Matplotlib, Seaborn and WordCloud.

## References

- Bucher and Martini (2024), [Fine-tuned small LLMs vs zero-shot generative models](https://arxiv.org/abs/2406.08660)
- Conneau et al. (2019), [Unsupervised cross-lingual representation learning at scale](https://arxiv.org/abs/1911.02116)
- Devlin et al. (2018), [BERT](https://arxiv.org/abs/1810.04805)
- Gonzalez (2026), [Cost-aware model selection for text classification](https://arxiv.org/abs/2602.06370)
- Nemkul (2024), BERT and RoBERTa for Nepali news classification, *Tribhuvan University Journal*, 39(1), pp. 124–137, [doi:10.3126/tuj.v39i1.66679](https://doi.org/10.3126/tuj.v39i1.66679)
- Pedregosa et al. (2012), [Scikit-learn: machine learning in Python](https://arxiv.org/abs/1201.0490)
- Ribeiro, Singh and Guestrin (2016), [“Why should I trust you?”](https://arxiv.org/abs/1602.04938)
- Sanh et al. (2019), [DistilBERT](https://arxiv.org/abs/1910.01108)
- Sitoula et al. (2025), [NepEMO](https://arxiv.org/abs/2512.22823v1)
- Thapa et al. (2024), [Pre-trained Transformer models for Nepali](https://arxiv.org/abs/2411.15734)

## Author

Yuden Gurung. Individual coursework for CC6057NI Applied Machine Learning, Autumn Semester 2026.
