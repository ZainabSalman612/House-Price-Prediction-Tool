# 🏠 House Price Prediction Tool

A machine learning web application that predicts house prices based on various property features using Linear Regression. Built with Python, scikit-learn, and Streamlit.

## 📋 Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Model Information](#model-information)
- [Technologies Used](#technologies-used)
- [License](#license)
- [Author](#author)

## ✨ Features

- **Interactive Web Interface**: User-friendly Streamlit app for easy price predictions
- **Machine Learning Model**: Trained Linear Regression model with 70% R² score
- **Comprehensive Feature Input**: Supports 20 different house features including:
  - Property details (bedrooms, bathrooms, square footage)
  - Location data (latitude, longitude, zipcode)
  - Property characteristics (floors, waterfront, view, condition, grade)
  - Historical data (year built, year renovated)
  - Neighborhood data (sqft_living15, sqft_lot15)
- **Data Preprocessing**: Automatic handling of missing values and categorical encoding
- **Model Persistence**: Saved model and encoders for easy deployment

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/ZainabSalman612/House-Price-Prediction-Tool.git
   cd House-Price-Prediction-Tool
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 📖 Usage

### Training the Model

Before using the web app, you need to train the model:

```bash
python src/train_model.py
```

This will:
- Load and preprocess the house data
- Handle missing values
- Encode categorical variables
- Train a Linear Regression model
- Save the model and encoders to the `model/` directory
- Display model performance metrics (MAE and R² score)

### Running the Web Application

Start the Streamlit app:

```bash
streamlit run src/app.py
```

The app will open in your default web browser at `http://localhost:8501`

### Using the App

1. Fill in the house details in the form:
   - Basic information (bedrooms, bathrooms, square footage)
   - Location details (latitude, longitude, zipcode)
   - Property features (floors, waterfront, view, condition, grade)
   - Historical information (year built, year renovated)
   - Neighborhood data (sqft_living15, sqft_lot15)
   - Date and House ID

2. Click the **"Predict Price"** button

3. View the predicted house price displayed at the bottom

## 📁 Project Structure

```
House-Price-Prediction-Tool/
│
├── data/
│   └── house_data.csv          # Training dataset
│
├── model/
│   ├── model.pkl               # Trained model
│   └── encoders.pkl            # Label encoders for categorical variables
│
├── src/
│   ├── train_model.py          # Model training script
│   └── app.py                  # Streamlit web application
│
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License
└── README.md                   # This file
```

## 🤖 Model Information

### Model Type
- **Algorithm**: Linear Regression
- **Library**: scikit-learn

### Performance Metrics
- **Mean Absolute Error (MAE)**: ~$127,168
- **R² Score**: ~0.70 (70% variance explained)

### Features Used
The model uses 20 features to predict house prices:
- `id`: House ID
- `date`: Sale date
- `bedrooms`: Number of bedrooms
- `bathrooms`: Number of bathrooms
- `sqft_living`: Square footage of living area
- `sqft_lot`: Square footage of lot
- `floors`: Number of floors
- `waterfront`: Waterfront property (0 or 1)
- `view`: View rating (0-5)
- `condition`: Condition rating (1-5)
- `grade`: Overall grade (1-15)
- `sqft_above`: Square footage above ground
- `sqft_basement`: Square footage of basement
- `yr_built`: Year built
- `yr_renovated`: Year renovated (0 if never renovated)
- `zipcode`: Zipcode
- `lat`: Latitude
- `long`: Longitude
- `sqft_living15`: Average sqft of living area for 15 nearest neighbors
- `sqft_lot15`: Average sqft of lot for 15 nearest neighbors

### Data Preprocessing
- Missing values in numeric columns are filled with median values
- Missing values in categorical columns are filled with mode values
- Categorical variables are encoded using Label Encoding

## 🛠️ Technologies Used

- **Python 3.8+**: Programming language
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning library
  - LinearRegression: Model algorithm
  - LabelEncoder: Categorical encoding
  - train_test_split: Data splitting
  - mean_absolute_error, r2_score: Model evaluation
- **Streamlit**: Web application framework
- **pickle**: Model serialization

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Zainab Salman**

- GitHub: [@ZainabSalman612](https://github.com/ZainabSalman612)

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/ZainabSalman612/House-Price-Prediction-Tool/issues).

## 🙏 Acknowledgments

- Dataset used for training the model
- scikit-learn community for the excellent ML library
- Streamlit team for the amazing web framework

---

⭐ If you find this project helpful, please consider giving it a star!
