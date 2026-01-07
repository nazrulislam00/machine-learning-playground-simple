def predict(x, w, b):
    return w * x + b

def train(x_values, y_values, lr=0.01, epochs=1000):
    w, b = 0, 0
    n = len(x_values)

    for _ in range(epochs):
        for i in range(n):
            y_pred = predict(x_values[i], w, b)
            w -= lr * (y_pred - y_values[i]) * x_values[i]
            b -= lr * (y_pred - y_values[i])
    return w, b

if __name__ == "__main__":
    x = [1, 2, 3, 4]
    y = [2, 4, 6, 8]

    w, b = train(x, y)
    print("Weight:", w)
    print("Bias:", b)
