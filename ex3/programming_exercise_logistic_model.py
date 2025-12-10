#!/usr/bin/env python3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Tuple, List

np.random.seed(42)

##################################################################################
# Lab Class ML:III
# Starter code for exercise 6: Logistic Model for Generative Authorship Detection
##################################################################################

GROUP = "35"  


def load_feature_vectors(filename: str) -> np.array:
    """
    Load the feature vectors from the dataset in the given file and return
    them as a numpy array with shape (number-of-examples, number-of-features + 1).
    """
    df = pd.read_csv(filename, sep='\t', header=0)
    df = df.drop('id', axis=1)  
    features = df.to_numpy()
    X = np.insert(features, 0, 1, axis=1)  
    return X

def load_class_values(filename: str) -> np.array:
    """
    Load the class values for is_human (class 0 for False and class 1
    for True) from the dataset in the given file and return
    them as a one-dimensional numpy array.
    """
    df = pd.read_csv(filename, sep='\t', header=0)
    return df['is_human'].map({'True': 1, 'False': 0, True: 1, False: 0}).to_numpy()


def misclassification_rate(cs: np.array, ys: np.array) -> float:
    """
    This function takes two vectors with gold and predicted labels and
    returns the percentage of positions where truth and prediction disagree
    """
    if len(cs) == 0:
        return float('nan')
    else:
        return np.mean(cs != ys)


def logistic_function(w: np.array, x: np.array) -> float:
    """
    Return the output of a logistic function with parameter vector `w` on
    example `x`.
    Hint: use np.exp(np.clip(..., -30, 30)) instead of np.exp(...) to avoid
    divisions by zero
    """
    score = np.dot(w, x)
    score_clipped = np.clip(score, -30, 30)
    return 1 / (1 + np.exp(-score_clipped))

def logistic_prediction(w: np.array, x: np.array) -> float:
    """
    Making predictions based on the output of the logistic function.
    """
    probability = logistic_function(w, x)
    return 1.0 if probability >= 0.5 else 0.0



def initialize_random_weights(p: int) -> np.array:
    """
    Generate a pseudorandom weight vector of dimension p.
    """
    return np.random.randn(p) 

def logistic_loss(w: np.array, x: np.array, c: int) -> float:
    """
    Calculate the logistic loss function
    """
    # l_σ(c, y(x)) = -c·log(y(x)) - (1-c)·log(1-y(x)) from our slides
    y = logistic_function(w, x)
    return -c * np.log(y) - (1 - c) * np.log(1 - y)


def train_logistic_regression_with_bgd(xs: np.array, cs: np.array, eta: float=1e-8, iterations: int=2000, validation_fraction: float=0) -> Tuple[np.array, float, float]:
    """
    Fit a logistic regression model using the Batch Gradient Descent algorithm and
    return the learned weights as a numpy array.

    Arguments:
    - `xs`: feature vectors in the training dataset as a two-dimensional numpy array with shape (n, p+1)
    - `cs`: class values c(x) for every element in `xs` as a one-dimensional numpy array with length n
    - `eta`: the learning rate as a float value
    - `iterations': the number of iterations to run the algorithm for
    - 'validation_fraction': fraction of xs and cs used for validation (not for training)

    Returns:
    - the learned weights as a column vector, i.e. a two-dimensional numpy array with shape (1, p)
    - logistic loss value
    - misclassification rate of predictions on training part of xs/cs
    - misclassification rate of predictions on validation part of xs/cs
    """
    # Split into train/validation
    split_index = int(len(xs) * (1 - validation_fraction))
    xs_train, cs_train = xs[:split_index], cs[:split_index]
    xs_val, cs_val = xs[split_index:], cs[split_index:]

    # Initialize w and our lists
    w = np.random.normal(scale=0.01, size=xs.shape[1])

    loss_list = []
    train_misc_list = []
    val_misc_list = []

    # REPEAT
    for t in range(iterations):
        
        # Delta_w = 0
        delta_w = np.zeros_like(w)

        for i in range(len(xs_train)):
            x = xs_train[i]
            c = cs_train[i]

            # y(x) = sigma(w^T x)  
            y_x = logistic_function(w, x)

            # delta = c - y(x)
            delta = c - y_x

            # Delta_w = Delta_w + eta * delta * x
            delta_w = delta_w + (eta * delta * x)
        
        # w = w + Delta_w
        w = w + delta_w
        
        
        # Training Misclassification
        train_preds = np.array([logistic_prediction(w, x) for x in xs_train])
        train_misc = misclassification_rate(cs_train, train_preds) 
        train_misc_list.append(train_misc)

        # Calculate Validation Misclassification
        if len(xs_val) > 0:
            val_preds = np.array([logistic_prediction(w, x) for x in xs_val])
            val_misc = misclassification_rate(cs_val, val_preds) 
            val_misc_list.append(val_misc)
        else:
            val_misc_list.append(0.0)

        # Calculate Loss 
        train_probs = np.array([logistic_function(w, x) for x in xs_train])
        train_probs_safe = np.clip(train_probs, 1e-15, 1 - 1e-15)
        loss = -np.sum(cs_train * np.log(train_probs_safe) + (1 - cs_train) * np.log(1 - train_probs_safe))
        loss_list.append(loss)

    return w, loss_list, train_misc_list, val_misc_list


def plot_loss_and_misclassification_rates(loss: List[float],
                                          train_misclassification_rates: List[float],
                                          validation_misclassification_rates: List[float]):
    """
    Plots the normalized loss (divided by max(loss)) and both misclassification rates
    for each iteration.
    """
    # Normalize loss
    normalized_loss = np.array(loss) / np.max(loss)
    
    # x-axis (iteration numbers)
    iterations = range(len(loss))
    
    # plot lines
    plt.figure(figsize=(10, 6))
    plt.plot(iterations, normalized_loss, label='Normalized Loss')
    plt.plot(iterations, train_misclassification_rates, label='Train Misclassification')
    plt.plot(iterations, validation_misclassification_rates, label='Validation Misclassification')
    
    # Labels and legend
    plt.xlabel('Iteration')
    plt.ylabel('Rate')
    plt.legend()
    plt.title('Training Progress')
    plt.grid(True)
    plt.show()
########################################################################
# Tests
import os
from pytest import approx


def test_logistic_function():
    x = np.array([1, 1, 2])
    assert logistic_function(np.array([0, 0, 0]), x) == approx(0.5)
    assert logistic_function(np.array([1e2, 1e2, 1e2]), x) == approx(1)
    assert logistic_function(np.array([-1e2, -1e2, -1e2]), x) == approx(0)
    assert logistic_function(np.array([1e2, -1e2, 0]), x) == approx(0.5)


def test_bgd():
    xs = np.array([
        [1, -1],
        [1, 2],
        [1, -2],
    ])
    cs = np.array([0, 1, 0])

    w, _, _, _ = train_logistic_regression_with_bgd(xs, cs, 0.1, 100)
    assert w @ [1, -1] < 0 and w @ [1, 2] > 0
    w, _, _, _ = train_logistic_regression_with_bgd(-xs, cs, 0.1, 100)
    assert w @ [1, -1] > 0 and w @ [1, 2] < 0



########################################################################
# Main program for running against the training dataset

if __name__ == "__main__":
    import pandas as pd
    import pytest
    import sys

    train_features_file_name = sys.argv[1]
    train_classes_file_name = sys.argv[2]
    test_features_file_name = sys.argv[3]
    test_predictions_file_name = sys.argv[4]

    print("(a)")
    xs = load_feature_vectors(train_features_file_name)
    xs_test = load_feature_vectors(test_features_file_name)
    cs = load_class_values(train_classes_file_name)
    print(f"Class 0 (AI): {np.sum(cs == 0)} examples")
    print(f"Class 1 (Human): {np.sum(cs == 1)} examples")

    print("(b)")
    random_predictions = np.random.randint(0, 2, size=len(cs))
    random_misc_rate = misclassification_rate(cs, random_predictions)
    print(f"Random classifier misclassification rate: {random_misc_rate:.4f}")
    
    print("(c)")
    test_c_result = pytest.main(['-k', 'test_logistic_function', '--tb=short', __file__])
    if test_c_result != 0:
        sys.exit(test_c_result)
    print("Test logistic function successful")

    print("(d)")
    test_d_result = pytest.main(['-k', 'test_bgd', '--tb=short', __file__])
    if test_d_result != 0:
        sys.exit(test_d_result)
    print("Test bgd successful")
    w, loss, train_misclassification_rates, validation_misclassification_rates = train_logistic_regression_with_bgd(xs, cs,eta=0.01, validation_fraction = 0.2)

    print("(e)")
    plot_loss_and_misclassification_rates(loss, train_misclassification_rates, validation_misclassification_rates)

    print("(f)")
    test_predictions = np.array([logistic_prediction(w, x) for x in xs_test])
    test_predictions = test_predictions.astype(int)
    
    predictions_df = pd.DataFrame(test_predictions)
    predictions_df.to_csv(test_predictions_file_name, sep='\t', header=False, index=False)
    print("saved predictions")
