# NutriVision AI

**AI-Powered Food Recognition with Nutrition Insights**

NutriVision AI is a Python and Streamlit-based food analysis
application. It accepts a food image, detects a food item using a hybrid
detection pipeline, creates a visual segmentation mask, and estimates
nutrition using a user-selected portion weight and reference nutrition
values.

> **Important:** Nutrition values are estimates. The application does
> not directly measure the real-world weight, volume, or exact calorie
> content of food.

## Key Features

-   Upload a food image through the Streamlit interface.
-   Hybrid food detection using a local YOLO11 model and configured
    Roboflow inference APIs.
-   SAM2 segmentation to create a mask for the visible food region.
-   Duplicate and overlap checks to reduce repeated detections.
-   Adjustable portion weight in grams.
-   Estimated calories, protein, carbohydrates, and fat based on
    per-100-gram reference values.
-   Visual detection and segmentation results.

## How It Works

1.  Upload a food image.
2.  The hybrid pipeline runs YOLO11 and configured Roboflow inference.
3.  The application selects a primary detection using its configured
    confidence rules.
4.  Duplicate and overlapping predictions are reviewed.
5.  SAM2 generates a segmentation mask for the selected food region.
6.  Select or adjust the portion weight.
7.  The application estimates nutrition using its reference values.

## Technology Stack

  Component               Technology
  ----------------------- --------------------------------------
  Language                Python
  Interface               Streamlit
  Food detection          YOLO11
  Additional inference    Roboflow APIs
  Segmentation            Meta Segment Anything Model 2 (SAM2)
  Image processing        Pillow, NumPy
  Secrets/configuration   Environment variables (`.env`)

## Project Structure

The exact filenames and folders may vary in your local project.

``` text
NutriVisionAI/
├── app.py                         # Streamlit interface and nutrition calculations
├── hybrid_pipeline.py             # YOLO11 + Roboflow detection pipeline
├── food_instance_selector.py      # Detection selection and overlap checks
├── food_segmenter.py              # SAM2 segmentation
├── models/
│   └── best.pt                     # Trained YOLO11 weights
├── .env                            # API credentials; keep private
├── requirements.txt                # Python dependencies
├── uploads/                        # Uploaded images, if saved
├── segmentation_results/            # Segmentation outputs, if saved
└── README.md
```

## Installation

### 1. Get the project

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd NutriVisionAI
```

Or download and extract the project ZIP, then open the folder in VS
Code.

### 2. Create and activate a virtual environment

**Windows:**

``` bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**

``` bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

If `requirements.txt` is available:

``` bash
pip install -r requirements.txt
```

Otherwise, install the dependencies required by your code, including
compatible versions of Streamlit, PyTorch, SAM2, Ultralytics, Roboflow,
NumPy, and Pillow. PyTorch and SAM2 installation instructions depend on
your operating system and hardware.

### 4. Configure API credentials

Create a `.env` file in the project root. Add the Roboflow credentials
using the exact variable names expected by `hybrid_pipeline.py`.

Example placeholders:

``` env
ROBOFLOW_API_KEY_1=your_first_api_key
ROBOFLOW_API_KEY_2=your_second_api_key
```

Never publish API keys or commit `.env` to GitHub. Add `.env` to
`.gitignore`.

### 5. Check model checkpoints

Ensure the YOLO11 weights and SAM2 checkpoint exist at the paths
configured in your code. Example paths:

-   `models/best.pt`
-   `sam2.1_b.pt`

Update the paths in your source files if your checkpoints are stored
elsewhere.

## Run the Application

Activate the virtual environment and run:

``` bash
streamlit run app.py
```

Open the local URL printed in the terminal (usually
`http://localhost:8501`).

## Nutrition Calculation

The application scales reference nutrition values per 100 g to the
portion weight selected by the user.

**Formula:**

`Estimated nutrient = (Reference nutrient per 100 g × Selected portion in g) / 100`

Example: if a food contains 130 kcal per 100 g and the selected portion
is 150 g:

`(130 × 150) / 100 = 195 kcal`

This is an illustrative calculation. Actual output depends on the
reference values configured in the application.

## Current Limitations

-   Detection depends on model training, supported food classes, image
    quality, and inference responses.
-   The current selection logic may prioritize one primary food rather
    than detect every item in a mixed meal.
-   SAM2 creates a visual mask; it does not identify nutrients or
    measure mass and volume.
-   Portion weight is selected or adjusted by the user; it is not
    measured from the image.
-   Nutrition estimates depend on reference data and may differ from
    actual recipes and preparation methods.
-   Experimental 3D portion estimation is not part of the current
    reliable application workflow.

## Future Improvements

-   Improve detection of multiple foods in mixed meals.
-   Evaluate the system with a labeled test dataset.
-   Expand and validate nutrition reference data for regional foods and
    recipes.
-   Explore calibrated depth or 3D measurement as a separate research
    improvement.

## Responsible Use

NutriVision AI is an educational prototype. Its output is for
informational purposes and should not be treated as a medical diagnosis,
prescribed diet, or exact nutritional measurement. Consult a qualified
healthcare or nutrition professional for medical nutrition decisions.

## Author

**C. Anil Kumar**\
**S. Vaishnavi**\
**Sreshta Reddy**\
B.Tech -- Computer Science and Engineering (Data Science)\
SVKM's NMIMS, Hyderabad

------------------------------------------------------------------------

This project demonstrates an AI-assisted workflow combining food
detection, image segmentation, and reference-based nutrition estimation.
NutriVisionAI
