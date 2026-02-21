# 🤖 AI vs Human Writing Style Analyzer

A research-style Streamlit app that compares AI-generated and human-written essays across three linguistic dimensions:

- **Vocabulary Richness** — Type-Token Ratio (TTR), unique word count, average word length
- **N-gram Patterns** — Most frequent bigrams and trigrams in each class
- **Readability Scores** — Flesch Reading Ease, Flesch-Kincaid Grade Level, sentence length

Includes an interactive **Text Analyzer** tab where you can paste any text and get a prediction of whether it reads more like AI or human writing.

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

Download `Training_Essay_Data.csv` from Kaggle:
[LLM — Detect AI Generated Text](https://www.kaggle.com/competitions/llm-detect-ai-generated-text/data)

Place the file in the project root directory.

### 3. Run the app

```bash
streamlit run app.py
```

## Project Structure

```
├── app.py              # Streamlit UI (5 tabs)
├── analyzer.py         # Core analysis functions
├── requirements.txt    # Python dependencies
└── .streamlit/
    └── config.toml     # Dark theme config
```

## Key Findings (300 samples per class)

| Metric | Human | AI |
|--------|-------|----|
| TTR (vocabulary richness) | ~0.45 | ~0.56 |
| Flesch Reading Ease | ~62 (standard) | ~40 (difficult) |
| FK Grade Level | ~10 (high school) | ~13 (college) |
| Avg Words per Essay | ~390 | ~310 |
