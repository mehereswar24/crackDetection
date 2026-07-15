# 🔬 StructuralEye — Crack Detection & Monitor

**StructuralEye** is a professional-grade AI-powered structural crack detection and monitoring system. Upload images of surfaces and get instant, quantified crack analysis including severity classification, growth tracking over time, and a full metrics report — all through a beautifully designed Streamlit dashboard.

---

## ✨ Features

- **🔬 AI Crack Detection**: Automatically detects and segments cracks in uploaded surface images using a custom computer vision pipeline.
- **📊 Quantified Metrics**: Generates detailed crack metrics including area, length, width, and density.
- **⚠️ Severity Classification**: ML-powered severity classification ranging from `HAIRLINE` to `CRITICAL`.
- **📈 Temporal Analysis**: Compare two images over time to compute crack growth rate and progression.
- **🎨 Premium Dark UI**: A fully custom-styled Streamlit interface with a sleek dark theme, custom fonts, and professional-grade charts.
- **🗂️ Multi-Module Architecture**: Clean separation of detection, analysis, severity, and temporal logic.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **UI** | Streamlit |
| **Computer Vision** | OpenCV, NumPy, SciPy |
| **Visualization** | Matplotlib |
| **Image Processing** | Pillow (PIL) |
| **Data** | Pandas |
| **ML** | Scikit-learn (severity classification) |

---

## 🚀 Quickstart

```bash
# Clone the repository
git clone https://github.com/mehereswar24/Crack-Detection.git
cd Crack-Detection

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch the Streamlit app
streamlit run app/app.py
```

Open your browser at `http://localhost:8501`.

---

## 📂 Project Structure

```text
Crack-Detection/
├── app/
│   └── app.py              # Main Streamlit application & UI
├── core/
│   └── pipeline.py         # Core crack detection pipeline
├── modules/
│   ├── analysis/           # Metrics computation (area, length, density)
│   ├── ml/                 # Severity classification model
│   └── temporal/           # Temporal comparison & growth tracking
├── data/                   # Sample test images
└── requirements.txt        # Python dependencies
```

---

**Built for engineers and inspectors who need reliable, fast, visual crack analysis. 🔩**
