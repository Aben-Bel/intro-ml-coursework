import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def plot_question_a():
    features_train = pd.read_csv('dataset/features-train.tsv', sep='\t')
    labels_train = pd.read_csv('dataset/labels-train.tsv', sep='\t')
    print(features_train.head())
    print(labels_train.head())

    data = features_train.merge(labels_train, on='id')
    human_data = data[data['is_human'] == True]
    not_human_data = data[data['is_human'] == False]

    fig, ax = plt.subplots()

    ax.scatter(human_data['num_words'], human_data['num_characters'], 
               color='blue', label='Human', alpha=0.5)
    ax.scatter(not_human_data['num_words'], not_human_data['num_characters'], 
               color='red', label='AI', alpha=0.5)

    ax.legend()
    ax.set_xlabel('Number of Words')
    ax.set_ylabel('Number of Characters')
    ax.grid(True)

    plt.show()

def plot_question_a():
    features_train = pd.read_csv('dataset/features-train.tsv', sep='\t')
    labels_train = pd.read_csv('dataset/labels-train.tsv', sep='\t')
    print(features_train.head())
    print(labels_train.head())

    data = features_train.merge(labels_train, on='id')
    human_data = data[data['is_human'] == True]
    not_human_data = data[data['is_human'] == False]

    fig, ax = plt.subplots()

    ax.scatter(human_data['num_words'], human_data['num_characters'], 
               color='blue', label='Human', alpha=0.5)
    ax.scatter(not_human_data['num_words'], not_human_data['num_characters'], 
               color='red', label='AI', alpha=0.5)

    ax.legend()
    ax.set_xlabel('Number of Words')
    ax.set_ylabel('Number of Characters')
    ax.grid(True)

    plt.show()
def plot_line_on_scatter(w):
    features_train = pd.read_csv('dataset/features-train.tsv', sep='\t')
    labels_train = pd.read_csv('dataset/labels-train.tsv', sep='\t')
    data = features_train.merge(labels_train, on='id')
    human_data = data[data['is_human'] == True]
    not_human_data = data[data['is_human'] == False]
    
    fig, ax = plt.subplots()
    ax.scatter(human_data['num_words'], human_data['num_characters'], 
               color='blue', label='Human', alpha=0.5)
    ax.scatter(not_human_data['num_words'], not_human_data['num_characters'], 
               color='red', label='AI', alpha=0.5)
    
    x_min = data['num_words'].min()
    x_max = data['num_words'].max()
    
    y_min = (0.5 - w[0] - w[1] * x_min) / w[2]
    y_max = (0.5 - w[0] - w[1] * x_max) / w[2]
    
    ax.plot([x_min, x_max], [y_min, y_max], color='green', linewidth=2, label='Best fit')
    
    ax.legend()
    ax.set_xlabel('Number of Words')
    ax.set_ylabel('Number of Characters')
    ax.grid(True)
    plt.show()

def lms():
    # Load and prepare data
    features_train = pd.read_csv('dataset/features-train.tsv', sep='\t')
    labels_train = pd.read_csv('dataset/labels-train.tsv', sep='\t')
    data = features_train.merge(labels_train, on='id')
    
    # Select features: num_words and num_characters
    X = data[['num_words', 'num_characters']].values
    y = data['is_human'].astype(int).values

    x_min_val = X[:, 0].min()
    x_max_val = X[:, 0].max()
    y_min_val = X[:, 1].min()
    y_max_val = X[:, 1].max()
    
    X_norm = np.zeros_like(X, dtype=float)
    X_norm[:, 0] = (X[:, 0] - x_min_val) / (x_max_val - x_min_val)
    X_norm[:, 1] = (X[:, 1] - y_min_val) / (y_max_val - y_min_val)
    
    X = X_norm
    n_samples, n_features = X.shape

    # 1. initialize_random_weights((w0, w1, . . . , wp)), t = 0
    w = np.random.randn(n_features + 1) * 0.01
    convergence_limit = 0.001
    prev_rss = float('inf')
    t = 0
    learning_rate = 0.1
    max_iteration = 10000000
    # 2. REPEAT
    while True:
        # 3. t = t + 1
        t += 1
        # 4. (x, c) = random_select(D)
        i = np.random.randint(0, n_samples)
        x_i = X[i]
        c_i = y[i]
        # 5. y(x) = w0 + w1 · x1 + . . . + wp · xp (⋆) = wTx
        x_i_with_1 = np.concatenate([[1], x_i])
        predict = np.dot(w, x_i_with_1) 
        error = c_i - predict
        # 7. ∆w(⋆) = η · δ · x // −δ · x is the derivative of loss l2(c, y(x)) wrt. w.
        delta_weight = learning_rate * error * x_i_with_1 
        # 8. w = w + ∆w
        w = w + delta_weight

        #9.  UNTIL(convergence(D, y(), t))
        if t % 5000 == 0: 
            predictions = np.array([np.dot(w, np.concatenate([[1], X[j]])) 
                                   for j in range(n_samples)])
            current_rss = np.sum((y - predictions) ** 2)
            rss_change = abs(prev_rss - current_rss)
            
            prev_rss = current_rss
            
            if rss_change < convergence_limit:
                print(f"breaking because of convergence")
                break
        
        if max_iteration < t:
            print("breaking because of max iteration")
            break

    plot_line_on_scatter(w)
    return w

def calculate_rss(w):
    features_train = pd.read_csv('dataset/features-train.tsv', sep='\t')
    labels_train = pd.read_csv('dataset/labels-train.tsv', sep='\t')
    data = features_train.merge(labels_train, on='id')
    
    X = data[['num_words', 'num_characters']].values
    y = data['is_human'].astype(int).values
    
    # Normalize
    x_min_val = X[:, 0].min()
    x_max_val = X[:, 0].max()
    y_min_val = X[:, 1].min()
    y_max_val = X[:, 1].max()
    
    X_norm = np.zeros_like(X, dtype=float)
    X_norm[:, 0] = (X[:, 0] - x_min_val) / (x_max_val - x_min_val)
    X_norm[:, 1] = (X[:, 1] - y_min_val) / (y_max_val - y_min_val)

    predictions = np.array([np.dot(w, np.concatenate([[1], X_norm[j]])) 
                           for j in range(len(X_norm))])
    
    rss = np.sum((y - predictions) ** 2)
    
    print(f"RSS: {rss:.4f}")
    return rss


def predict_test(w):
    features_test = pd.read_csv('dataset/features-test.tsv', sep='\t')
    
    X_test = features_test[['num_words', 'num_characters']].values

    # for normalizaing puprpose other wise we use the test
    features_train = pd.read_csv('dataset/features-train.tsv', sep='\t')
    labels_train = pd.read_csv('dataset/labels-train.tsv', sep='\t')
    data = features_train.merge(labels_train, on='id')
    
    # Select features: num_words and num_characters
    X = data[['num_words', 'num_characters']].values
    y = data['is_human'].astype(int).values

    x_min_val = X[:, 0].min()
    x_max_val = X[:, 0].max()
    y_min_val = X[:, 1].min()
    y_max_val = X[:, 1].max()

    
    X_norm = np.zeros_like(X_test, dtype=float)
    X_norm[:, 0] = (X_test[:, 0] - x_min_val) / (x_max_val - x_min_val)
    X_norm[:, 1] = (X_test[:, 1] - y_min_val) / (y_max_val - y_min_val)
    
    predictions = []
    for i in range(len(X_norm)):
        x_i_with_1 = np.concatenate([[1], X_norm[i]])
        prediction = np.dot(w, x_i_with_1)
        
        # >= 0.5 is Human (True), < 0.5 is AI (False)
        is_human = prediction >= 0.5
        predictions.append(is_human)
    
    output = pd.DataFrame({
        'id': features_test['id'],
        'is_human': predictions
    })
    output.to_csv('predictions-test.tsv', sep='\t', index=False)
    
if __name__ == "__main__":
    w = lms()
    predict_test(w)
    calculate_rss(w)

