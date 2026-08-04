package com.experimento.luna.ai;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.MatVector;
import org.bytedeco.opencv.opencv_core.Size;

import static org.bytedeco.opencv.global.opencv_imgproc.COLOR_BGR2GRAY;
import static org.bytedeco.opencv.global.opencv_imgproc.COLOR_BGR2Lab;
import static org.bytedeco.opencv.global.opencv_imgproc.INTER_LINEAR;
import static org.bytedeco.opencv.global.opencv_imgproc.cvtColor;
import static org.bytedeco.opencv.global.opencv_imgproc.resize;
import static org.bytedeco.opencv.global.opencv_core.split;

/**
 * Extrae características numéricas de una imagen (0..1) que sirven de entrada a
 * la red neuronal: brillo, contraste, color y nitidez.
 *
 * Trabaja sobre una versión reducida de la imagen para ser rápido y estable.
 */
public class PhotoFeatureExtractor {

    private static final int SAMPLE_W = 64;
    private static final int SAMPLE_H = 48;

    /**
     * Devuelve las 4 características normalizadas de la imagen.
     * Orden: {brillo, contraste, color, nitidez}
     */
    public double[] extract(Mat bgr) {
        double[] features = new double[SimpleNeuralNetwork.INPUT_SIZE];

        Mat smallBgr = new Mat();
        resize(bgr, smallBgr, new Size(SAMPLE_W, SAMPLE_H), 0, 0, INTER_LINEAR);

        Mat smallGray = new Mat();
        cvtColor(smallBgr, smallGray, COLOR_BGR2GRAY);

        double[] grayStats = stats(smallGray);      // {mean, std}
        features[0] = clamp01(grayStats[0] / 255.0);
        features[1] = clamp01(grayStats[1] / 128.0);

        double[] colorStats = colorStats(smallBgr);
        features[2] = clamp01(colorStats[1] / 128.0);

        features[3] = clamp01(1.0 - Math.exp(-grayStats[2] / 60.0));

        smallGray.release();
        smallBgr.release();
        return features;
    }

    /** Calcula {media, desv estándar, nitidez} de una imagen de un canal (uchar). */
    private double[] stats(Mat gray) {
        int cols = gray.cols();
        int rows = gray.rows();
        long count = (long) cols * rows;

        double sum = 0;
        double sumSq = 0;

        // Nitidez: suma de diferencias absolutas horizontales entre píxeles vecinos
        long diffSum = 0;
        long diffCount = 0;
        double[] result = new double[3];

        for (int y = 0; y < rows; y++) {
            BytePointer row = gray.ptr(y);
            int prev = row.get(0) & 0xFF;
            for (int x = 0; x < cols; x++) {
                int v = row.get(x) & 0xFF;
                sum += v;
                sumSq += (double) v * v;
                if (x > 0) {
                    diffSum += Math.abs(v - prev);
                    diffCount++;
                }
                prev = v;
            }
        }

        double mean = sum / count;
        double variance = (sumSq / count) - (mean * mean);
        if (variance < 0) {
            variance = 0;
        }

        result[0] = mean;
        result[1] = Math.sqrt(variance);
        result[2] = diffCount > 0 ? (double) diffSum / diffCount : 0.0;
        return result;
    }

    /** Calcula {media, desv estándar} del canal "a" del espacio Lab (color). */
    private double[] colorStats(Mat smallBgr) {
        Mat lab = new Mat();
        cvtColor(smallBgr, lab, COLOR_BGR2Lab);
        MatVector channels = new MatVector();
        split(lab, channels);
        Mat aChannel = channels.get(1);

        int cols = aChannel.cols();
        int rows = aChannel.rows();
        long count = (long) cols * rows;

        double sum = 0;
        double sumSq = 0;
        for (int y = 0; y < rows; y++) {
            BytePointer row = aChannel.ptr(y);
            for (int x = 0; x < cols; x++) {
                double v = row.get(x) & 0xFF;
                sum += v;
                sumSq += v * v;
            }
        }

        double mean = sum / count;
        double variance = (sumSq / count) - (mean * mean);
        if (variance < 0) {
            variance = 0;
        }

        for (long i = 0; i < channels.size(); i++) {
            channels.get(i).release();
        }
        lab.release();

        return new double[]{mean, Math.sqrt(variance)};
    }

    private static double clamp01(double value) {
        return Math.max(0.0, Math.min(1.0, value));
    }
}