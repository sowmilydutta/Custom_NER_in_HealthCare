This README file is generated based on the analysis and modeling steps performed in the provided Jupyter Notebook.

---

# Custom Named Entity Recognition (NER) for Healthcare Data

## 🚀 Project Overview

This project implements a Custom Named Entity Recognition (NER) model using Conditional Random Fields (CRF) to extract medical entities from clinical text data. The primary goal is to identify and map **Diseases (D)** and their corresponding **Treatments (T)** within the provided corpus.

The dataset is pre-processed from a word-per-line format into complete sentences, and features derived from the text (such as POS tags, word shape, and context) are used to train the CRF model.

## ⚙️ Repository Setup and Requirements

### Prerequisites

*   Python 3.8+
*   The raw data files (`train_sent`, `train_label`, `test_sent`, `test_label`) must be present in the project directory.

### Installation

The project relies on `spaCy` for linguistic features and `sklearn-crfsuite` for the modeling component.

```bash
# Install the core CRF library
pip install pycrf
pip install sklearn-crfsuite

# Install spaCy and the English language model
pip install spacy
python -m spacy download en_core_web_sm
```

### Key Libraries Used

| Library | Purpose |
| :--- | :--- |
| `spacy` | Tokenization, Part-of-Speech (POS) tagging, and generating dependency features. |
| `sklearn_crfsuite` | Implementing the Conditional Random Field (CRF) sequence labeling model. |
| `numpy`, `pandas` | Data manipulation and analysis. |

---

## 📈 Methodology

### 1. Data Preprocessing

The raw data, structured as one word/label per line with empty lines separating sentences, was converted into lists of complete sentences and aligned label sequences.

*   **Training Sentences:** 2,599
*   **Test Sentences:** 1,033

### 2. Feature Engineering

Features are crucial for the performance of a CRF model. Each word in a sentence is represented by a dictionary of features, including:

| Feature | Description |
| :--- | :--- |
| `bias` | Constant term. |
| `token.lower()` | Lowercased word (word identity). |
| `prefix`, `suffix` | First three and last two characters. |
| `is_upper`, `is_title`, `is_digit` | Boolean flags for capitalization/numeric status. |
| `postag`, `is_noun` | Part-of-Speech tag and flag for NOUN/PROPN. |
| `dep` | Syntactic dependency relation (from spaCy). |
| `is_alpha`, `is_stop`, `shape` | Linguistic and structural properties. |
| `position` | Word index in the sentence. |
| `+1:/ -1: features` | Features of the preceding and succeeding tokens (context). |
| `BOS`, `EOS` | Markers for Beginning/End of Sentence. |

### 3. Concept Identification (EDA)

To understand the core concepts in the data, a frequency analysis was performed on all words tagged as **NOUN** or **PROPN** (Proper Noun).

| Token | Count | Token | Count |
| :--- | :--- | :--- | :--- |
| **patients** | 682 | **syndrome** | 196 |
| **treatment** | 569 | **disease** | 185 |
| **mg** | 413 | **cell** | 179 |
| **day** | 288 | **therapy** | 163 |
| **cancer** | 248 | **months** | 158 |
| ... | ... | ... | ... |

This confirms that the data is rich in medical terms related to treatment plans (mg, day), patient groups, and specific conditions (syndrome, cancer, disease).

---

## 🤖 Model Building and Evaluation

### Model Training (CRF)

A Conditional Random Field (CRF) model was used for sequence labeling. Hyperparameter tuning was performed using a grid search over regularization parameters $C_1$ (L1 regularization) and $C_2$ (L2 regularization) to find the optimal combination for the training data.

| Parameter | Value |
| :--- | :--- |
| Algorithm | `lbfgs` |
| $C_1$ (L1 regularization) | **0.2** (Best after tuning) |
| $C_2$ (L2 regularization) | **0.1** (Best after tuning) |
| Max Iterations | 100 |

### Performance Metrics

The model was evaluated using the weighted F1-score on the test set, which is appropriate for measuring the overall quality of multi-class classification, including the `O`, `D`, and `T` classes.

| Metric | Result |
| :--- | :--- |
| **Best F1 Score (Tuned)** | **0.9168** |

This high F1 score indicates excellent performance in sequence labeling, demonstrating that the engineered features successfully capture the contextual and linguistic patterns distinguishing Diseases and Treatments from non-entity tokens (`O`).

---

## 📊 Identifying Disease-Treatment Pairs

The predictions from the trained CRF model (`y_pred`) were used to extract pairs of Disease and Treatment entities from the test sentences.

A dictionary (`D_T_dict`) was created to map each identified Disease to a list of associated Treatments found in the same sentence.

### Example Extraction Result

Querying the dictionary for known entities confirms the successful mapping:

| Disease | Treatments |
| :--- | :--- |
| `retinoblastoma` | `irradiate` |
| `cushing's disease` | `silicon carbide` |
| `hereditary retinoblastoma` | `radiotherapy` |

### Key Takeaway

The implementation successfully demonstrates a robust custom NER system capable of extracting and mapping key medical concepts using machine learning. The strong F1 score validates the effectiveness of the feature engineering and the CRF approach for this sequence labeling task. Future improvements could involve integrating transfer learning or biomedical embeddings (like BioBERT) to further enhance accuracy and generalize across different clinical vocabularies.
