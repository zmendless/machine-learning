#include <stdio.h>
#include <math.h>

float data[][3] = {
    {0,0,1},
    {1,0,0},
    {0,1,1},
    {1,1,0},
};

float sigmoid(float x) {
    return 1.0 / (1.0 + expf(-x));
}

float predict(float x1, float x2, float w1, float w2, float b) {
    float z = x1 * w1 + x2 * w2 + b;
    return sigmoid(z);
}

float cost(float w1, float w2, float b) {
    float sum = 0.0f;
    for (int i = 0; i < 4; i++) {
        float x1 = data[i][0];
        float x2 = data[i][1];
        float y  = data[i][2];

        float yhat = predict(x1, x2, w1, w2, b);

        sum += -(y * logf(yhat + 1e-7f) + (1.0f - y) * logf(1.0f - yhat + 1e-7f));
    }
    return sum / 4.0f;
}

int main() {
    float w1 = 0.0f;
    float w2 = 0.0f;
    float b  = 0.0f;

    float lr = 0.1f;
    float eps = 1e-4f;

    for (int i = 0; i < 2000000; i++) {
        float c = cost(w1, w2, b);

        float dw1 = (cost(w1 + eps, w2, b) - c) / eps;
        float dw2 = (cost(w1, w2 + eps, b) - c) / eps;
        float db  = (cost(w1, w2, b + eps) - c) / eps;

        w1 -= lr * dw1;
        w2 -= lr * dw2;
        b  -= lr * db;
    }

    printf("w1 = %f\n", w1);
    printf("w2 = %f\n", w2);
    printf("b  = %f\n", b);

    for (int i = 0; i < 4; i++) {
        float x1 = data[i][0];
        float x2 = data[i][1];

        float yhat = predict(x1, x2, w1, w2, b);
        printf("%f OR %f -> %f\n", x1, x2, yhat);
    }

    printf("final cost: %f\n", cost(w1, w2, b));

    return 0;
}