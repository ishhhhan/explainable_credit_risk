# Learn the project from scratch

## 1. Start with the question

Suppose a fictional borrower asks for a loan. Can we use application details available at that moment to estimate the chance of default, show the main reasons behind the estimate, and demonstrate how a lender might use it? In this demo, default is a simulated failure to repay. A real dataset would need an explicit default definition and observation window.

This is **supervised binary classification**. Supervised means the training examples have answers. Binary means the answer has two possible values. One row is one application. The columns used to predict are **features**. The column we predict, `default`, is the **label**. In the Kaggle CSV the label is called `loan_status`. A label of 1 means default and 0 means no default.

## 2. Load the Kaggle data in `train.py`

The bundled [Credit Risk Dataset by Lao Tse](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) has 32,581 rows and 12 columns. The author describes it as simulating credit bureau data and lists its license as CC0. We use its existing `loan_status` labels. There is no label generator in this version.

Pandas reads the CSV into a table. We drop 165 exact duplicate rows before splitting to avoid evaluating a row that also appears unchanged in training. For employment length, we keep blank entries as missing and mark lengths outside 0–70 years as missing under a simple cleaning rule. XGBoost learns which branch to follow for a missing value at each tree split. Zero years of employment is a separate, known value.

We use four features to keep the demo manageable. Credit score, missed-payment counts, and existing monthly debt are absent from this CSV. We leave out loan grade and interest rate because they can reflect a prior lender assessment or pricing decision. We also leave out the recorded loan-to-income field because we can calculate the ratio from the form.

## 3. Prepare features in `risk.py`

The default form has annual income of 60,000, a loan request of 15,000, an unknown employment length, six years of credit history, and no prior default on file.

| Feature used by XGBoost | Example | Source or calculation |
| --- | --- | --- |
| Loan-to-income | 0.25 | `loan_amnt ÷ person_income`, or 15,000 ÷ 60,000 |
| Employment length | Unknown | `person_emp_length`, in years |
| Credit history length | 6 | `cb_person_cred_hist_length`, in years |
| Prior default | 0 | `cb_person_default_on_file`, where Y becomes 1 and N becomes 0 |

Credit history length measures how long the borrower has had a credit record. Prior default describes an earlier credit event, while `loan_status` describes the outcome the model is trying to predict. Both the training code and the API call `make_features()` to use the same formulas and feature order.

## 4. Split and fit in `train.py`

Scikit-learn's `train_test_split` sends 80% of the rows to training (25,932) and 20% to testing (6,484). Stratifying by the label keeps the default rate similar in the two parts. The model practices on training rows and gets graded on different rows. Showing it the test labels while choosing settings would make the final grade less trustworthy.

A decision tree makes a sequence of yes/no comparisons, such as whether a credit score is below a learned value. XGBoost builds many small trees. Each new tree improves the current combined model by reducing prediction error. This is called **boosting**. In this project the model tries 120 trees, limits their depth to 3, and scales each tree's update by a learning rate of 0.06. These are simple hand-picked settings. The `binary:logistic` objective yields a probability estimate for the binary label. `predict_proba(...)[..., 1]` takes the column for class 1, default.

`model.fit()` does the learning. `save_model()` saves the fitted trees as JSON. Prediction requests use that saved model. They do not trigger training.

## 5. Pick the band in `risk.py`

Suppose the model estimates a default probability `p`. In this exercise an approval followed by a default costs 10, so the average expected cost of approving is `10 × p`. Declining a borrower who would repay costs 1.5, so declining costs `1.5 × (1 − p)` on average. Review costs 1. The exercise accounts for review with a single cost and leaves the eventual reviewer decision outside the simulation.

- Approve meets review at `10 × p = 1`, or 10%.
- Decline meets review at `1.5 × (1 − p) = 1`, or one third.
- At 5%, approval costs 0.50, review costs 1, and decline costs 1.425. Low has the lowest cost.
- At 20%, the costs are 2, 1, and 1.20. Medium has the lowest cost.
- At 40%, the costs are 4, 1, and 0.90. High has the lowest cost.

The code uses the unrounded probability for the comparison. The dashboard rounds it for display. These cutoffs come from the assumed costs and are fixed before testing. The test also applies a 50% policy to the same probabilities, with no review band, for comparison. Costs are illustrative units and the arithmetic is most informative when estimated probabilities are reasonably calibrated.

## 6. Read `artifacts/metrics.json`

- **Test default rate** is the fraction of held-out labels with value 1. It gives context for the class balance and average precision.
- **ROC-AUC** measures how well the scores rank defaulters above non-defaulters across possible cutoffs. Higher is better. A score of 0.5 represents chance ranking.
- **Average precision** summarizes the precision–recall tradeoff. Precision is the fraction of flagged applicants who default. Recall is the fraction of all defaulters the policy flags. Higher average precision is better.
- **Brier score** averages the squared difference between the estimated probability and the observed label. Lower is better. A prediction of 0.20 with an observed label of 1 contributes `(0.20 − 1)² = 0.64`. Brier measures overall probability error.
- **Policy cost** uses the held-out labels to count approved defaults and declined non-defaults, adds one unit per review, then applies the same costs to the two policies. It measures the simulated tradeoff under these assumptions. A lower value here is evidence about this simulation.

## 7. Explain one prediction with SHAP in `api.py`

The trees can jointly depend on several features. SHAP allocates the difference between a baseline and one prediction across those features. `TreeExplainer` computes those contributions for the fitted trees. For this setup the additive scale is **log-odds**, the model's raw score before the sigmoid. Base log-odds plus the sum of the four contributions reconstructs the raw score. Applying sigmoid to that sum gives the model's probability.

For example, a contribution of +0.4 moves the raw score toward higher risk. A contribution of −0.4 moves it toward lower risk. The same raw change can produce different probability changes depending on where the prediction starts. Read the SHAP chart as signed movements on the model's score. The API lists features by absolute contribution, so both large increases and large decreases can appear among the top drivers. These are explanations of what the fitted model used for this row. They do not establish that changing a feature would cause a real borrower to repay or default.

In the verified example, the baseline is about −1.282 log-odds. Unknown employment contributes +0.531, no prior default contributes −0.219, loan-to-income contributes −0.081, and credit history length contributes −0.020. Adding them gives about −1.070. The sigmoid maps that to about 25.5%, which lands in Medium. Try filling in the employment field to see how a known value affects the model.

## 8. Follow a request from Streamlit to the model

1. You submit the form in `dashboard.py`. Streamlit sends an HTTP POST request with the five values as JSON.
2. Uvicorn runs the FastAPI app. FastAPI routes the request to `POST /predict` in `api.py`.
3. Pydantic checks that the values match the schema. For example, income must be positive and within the demo range, which helps avoid invalid input and division by zero. A malformed application gets a 422 response.
4. The API creates a one-row pandas table and transforms it using `make_features()`. The API already loaded the model and explainer when it started.
5. The model estimates the probability, the shared policy gives it a band, and SHAP explains the score. FastAPI returns those together as JSON.
6. Streamlit displays the probability, band, cutoffs, and signed feature contributions. The interface calls the API, so the model logic lives in one place.

## 9. What Docker changes

A Docker image is a packaged environment. The `Dockerfile` starts from Python 3.14, installs packages and the Linux OpenMP runtime, copies the code, and the bundled dataset, and trains the model. A container is a running instance of that image. Compose starts two containers from the same project build with different commands. One runs the API and one runs Streamlit. Inside Compose, the dashboard reaches the API at `http://api:8000` by the service name. From your browser, use the localhost addresses published by Compose.

## 10. Put it on GitHub

1. Sign in to GitHub and [create a repository](https://github.com/new) named `explainable-credit-risk`. Choose Public if you want recruiters to see it. Leave the README, license and gitignore options unchecked so the new repository starts empty.
2. Open Terminal in this project folder (the one containing `train.py`). Run the commands below. Replace `YOUR_USERNAME` with your own GitHub username.
3. Sign in when prompted using your GitHub authentication setup. Refresh the repository page and check that the README shows up and that the virtual environment and generated artifacts are absent.

```bash
git init -b main
git add .
git status
git commit -m "Build explainable credit risk demo"
git remote add origin https://github.com/YOUR_USERNAME/explainable-credit-risk.git
git push -u origin main
```

`git init` starts local history. `git add` stages files for the next snapshot. `git status` lets you check that snapshot. `git commit` saves it locally. `git remote add` tells Git where your GitHub copy lives. `git push` uploads your commit. For later updates, stage, commit, and push again. If you get stuck at authentication, see [GitHub's guide to adding local code](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github).

## Practice explaining it

Start with the question, walk through the example in section 3, and explain why 20% goes to review. Then explain why a SHAP contribution has a sign and why the train/test split matters. In an interview, describe the Kaggle dataset’s simulated labels and the assumed costs directly. The strongest thing you can demonstrate here is how the whole workflow fits together and how you checked each step.
