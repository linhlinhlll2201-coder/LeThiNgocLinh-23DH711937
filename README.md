# Fake News Detection Analysis using Linear SVM

# Project Overview
This project focuses on the automated classification of Real and Fake news based on linguistic features and stylistic patterns. By implementing a Linear Support Vector Machine Linear SVC combined with TF-IDF Vectorizatio, the model achieves an experimental accuracy of 84.43%.

This research sits at the intersection of Applied Linguistics and Natural Language Processing , specifically designed for the Final Project at HUFLIT University.

# Key Features
- Feature Integration: Combines headlines (Title) and body text (Text) to capture contextual cues and clickbait patterns.
- N-gram Modeling: Utilizes both Unigrams and Bigrams to detect fixed collocations and deceptive phrasing.
- Linguistic Evaluation: Detailed analysis of model performance through Precision, Recall, and F1-Score.
- Visual Analytics: Comprehensive charts for label distribution and Confusion Matrix using Seaborn and Matplotlib.

# Installation & Setup

# Prerequisites
- Python 3.8 or higher.
- A virtual environment is recommended (optional).

# Dependencies
Install the required Python libraries via pip:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
