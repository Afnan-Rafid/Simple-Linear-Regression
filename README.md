# Simple Linear Regression from Scratch

Simple (one-feature) linear regression implemented with NumPy and batch gradient descent, with visualizations of how the line and cost change.

## Dataset

A small synthetic dataset where every point lies on `y = 10x + 5`:

| x | 1 | 3 | 4 | 6 | 7 |
|---|---|---|---|---|---|
| y | 15 | 35 | 45 | 65 | 75 |

## Model

Prediction:

```math
\hat{y} = wx + b
```

Cost function (mean squared error, halved):

```math
J(w, b) = \frac{1}{2m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)})^2
```

Gradients:

```math
\frac{\partial J}{\partial w} = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)}) x^{(i)}, \qquad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)})
```

Update rule:

```math
w := w - \alpha \frac{\partial J}{\partial w}, \qquad b := b - \alpha \frac{\partial J}{\partial b}
```

## What the Notebook Covers

1. Scatter plot of the data
2. `make_prediction`: fitted lines for different values of `w` and `b`
3. `compute_cost`: the cost function
4. Plot of cost against `w` (with `b = 0`)
5. `calculate_gradient`: partial derivatives for `w` and `b`
6. `gradient_descent`: training loop with cost history
7. Final fitted line, a new prediction and the learning curve

## Results

Training with `α = 0.01` for 10,000 iterations, starting from `w = 0` and `b = 0`:

| Parameter | Learned | True |
|---|---|---|
| w | 10.0000 | 10 |
| b | 5.0000 | 5 |

The final cost is about `5.3e-18`, and the prediction for `x = 2` is about **25.00**.

## Getting Started

```bash
git clone https://github.com/Afnan-Rafid/Simple-Linear-Regression.git
cd Simple-Linear-Regression
pip install numpy pandas matplotlib seaborn notebook
jupyter notebook Simple_Linear_Regression.ipynb
```

## Possible Improvements

- Vectorize the prediction, cost and gradient functions
- Compare with scikit-learn's `LinearRegression`
- Try a noisy, larger dataset with a train/test split
