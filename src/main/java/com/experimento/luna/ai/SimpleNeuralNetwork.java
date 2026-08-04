package com.experimento.luna.ai;

import java.util.Random;

/**
 * Red neuronal simple (MLP) implementada en Java puro, sin dependencias externas.
 *
 * Estructura: entrada (4 características) -> capa oculta (sigmoide) -> salida
 * (softmax sobre las 6 clases de movimiento Ken Burns).
 *
 * Se entrena en memoria al arrancar con un pequeño dataset heurístico que asocia
 * las características de una foto (brillo, contraste, color, nitidez) con el
 * movimiento que más le favorece al generar el video.
 */
public class SimpleNeuralNetwork {

    /** Número de características de entrada. */
    public static final int INPUT_SIZE = 4;

    /** Tamaño de la capa oculta. */
    private static final int HIDDEN_SIZE = 12;

    /** Número de clases de movimiento de salida. */
    public static final int OUTPUT_SIZE = 6;

    private final double[][] w1;
    private final double[] b1;
    private final double[][] w2;
    private final double[] b2;

    private final Random random;

    public SimpleNeuralNetwork(long seed) {
        this.random = new Random(seed);
        double scale = Math.sqrt(2.0 / INPUT_SIZE);
        w1 = new double[INPUT_SIZE][HIDDEN_SIZE];
        for (int i = 0; i < INPUT_SIZE; i++) {
            for (int h = 0; h < HIDDEN_SIZE; h++) {
                w1[i][h] = (random.nextDouble() * 2 - 1) * scale;
            }
        }
        b1 = new double[HIDDEN_SIZE];

        scale = Math.sqrt(2.0 / HIDDEN_SIZE);
        w2 = new double[HIDDEN_SIZE][OUTPUT_SIZE];
        for (int h = 0; h < HIDDEN_SIZE; h++) {
            for (int o = 0; o < OUTPUT_SIZE; o++) {
                w2[h][o] = (random.nextDouble() * 2 - 1) * scale;
            }
        }
        b2 = new double[OUTPUT_SIZE];
    }

    /**
     * Realiza la propagación hacia adelante y devuelve las probabilidades softmax.
     */
    public double[] predict(double[] input) {
        return forward(input);
    }

    /**
     * Entrena la red con un dataset (features + etiqueta) usando retropropagación
     * y gradiente descendente estocástico con costo de entropía cruzada.
     */
    public void train(double[][] samples, int[] labels, int epochs, double learningRate) {
        for (int epoch = 0; epoch < epochs; epoch++) {
            for (int s = 0; s < samples.length; s++) {
                trainOne(samples[s], labels[s], learningRate);
            }
        }
    }

    private void trainOne(double[] x, int label, double lr) {
        // Forward
        double[] hPre = new double[HIDDEN_SIZE];
        double[] hOut = new double[HIDDEN_SIZE];
        for (int h = 0; h < HIDDEN_SIZE; h++) {
            double sum = b1[h];
            for (int i = 0; i < INPUT_SIZE; i++) {
                sum += w1[i][h] * x[i];
            }
            hPre[h] = sum;
            hOut[h] = sigmoid(sum);
        }
        double[] logits = new double[OUTPUT_SIZE];
        for (int o = 0; o < OUTPUT_SIZE; o++) {
            double sum = b2[o];
            for (int h = 0; h < HIDDEN_SIZE; h++) {
                sum += w2[h][o] * hOut[h];
            }
            logits[o] = sum;
        }
        double[] probs = softmax(logits);

        // Error de salida: probs[i] - (i == label ? 1 : 0)
        double[] dLogits = new double[OUTPUT_SIZE];
        for (int o = 0; o < OUTPUT_SIZE; o++) {
            dLogits[o] = probs[o] - (o == label ? 1.0 : 0.0);
        }

        // Gradientes capa de salida -> oculta
        double[] dHidden = new double[HIDDEN_SIZE];
        for (int h = 0; h < HIDDEN_SIZE; h++) {
            double sum = 0;
            for (int o = 0; o < OUTPUT_SIZE; o++) {
                sum += dLogits[o] * w2[h][o];
            }
            // Derivada de la sigmoide: out * (1 - out)
            dHidden[h] = sum * hOut[h] * (1.0 - hOut[h]);
        }

        // Actualizar pesos
        for (int o = 0; o < OUTPUT_SIZE; o++) {
            b2[o] -= lr * dLogits[o];
            for (int h = 0; h < HIDDEN_SIZE; h++) {
                w2[h][o] -= lr * dLogits[o] * hOut[h];
            }
        }
        for (int h = 0; h < HIDDEN_SIZE; h++) {
            b1[h] -= lr * dHidden[h];
            for (int i = 0; i < INPUT_SIZE; i++) {
                w1[i][h] -= lr * dHidden[h] * x[i];
            }
        }
    }

    private double[] forward(double[] x) {
        double[] hOut = new double[HIDDEN_SIZE];
        for (int h = 0; h < HIDDEN_SIZE; h++) {
            double sum = b1[h];
            for (int i = 0; i < INPUT_SIZE; i++) {
                sum += w1[i][h] * x[i];
            }
            hOut[h] = sigmoid(sum);
        }
        double[] logits = new double[OUTPUT_SIZE];
        for (int o = 0; o < OUTPUT_SIZE; o++) {
            double sum = b2[o];
            for (int h = 0; h < HIDDEN_SIZE; h++) {
                sum += w2[h][o] * hOut[h];
            }
            logits[o] = sum;
        }
        return softmax(logits);
    }

    private static double sigmoid(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    private static double[] softmax(double[] logits) {
        double max = logits[0];
        for (double v : logits) {
            if (v > max) {
                max = v;
            }
        }
        double[] out = new double[logits.length];
        double sum = 0;
        for (int i = 0; i < logits.length; i++) {
            out[i] = Math.exp(logits[i] - max);
            sum += out[i];
        }
        for (int i = 0; i < out.length; i++) {
            out[i] /= sum;
        }
        return out;
    }
}