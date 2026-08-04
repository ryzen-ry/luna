package com.experimento.luna.ai;

import com.experimento.luna.model.MovementType;
import org.bytedeco.opencv.opencv_core.Mat;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Asesor de movimiento con una red neuronal simple.
 *
 * La red se entrena en memoria al arrancar con un dataset heurístico que relaciona
 * las características de una foto con el movimiento Ken Burns que mejor le queda.
 * Cuando el usuario elige movimiento "Aleatorio", la red decide el movimiento para
 * cada foto en lugar de un sorteo ciego.
 */
@Service
public class AIMovementAdvisor {

    private static final Logger log = LoggerFactory.getLogger(AIMovementAdvisor.class);

    /** Índice de clase -> movimiento Ken Burns. */
    private static final MovementType[] MOVEMENTS = {
            MovementType.ZOOM_IN,
            MovementType.ZOOM_OUT,
            MovementType.PAN_LEFT,
            MovementType.PAN_RIGHT,
            MovementType.PAN_UP,
            MovementType.PAN_DOWN
    };

    private final PhotoFeatureExtractor featureExtractor;
    private final SimpleNeuralNetwork network;

    public AIMovementAdvisor() {
        this.featureExtractor = new PhotoFeatureExtractor();
        this.network = new SimpleNeuralNetwork(42L);

        double[][] samples = buildDataset();
        int[] labels = buildLabels();
        network.train(samples, labels, 2500, 0.35);

        log.info("Red neuronal entrenada: {} muestras, precisión entrenamiento={}",
                samples.length, String.format("%.2f%%", evaluate(samples, labels) * 100));
    }

    /**
     * Recomienda el movimiento para la imagen dada usando la red neuronal.
     */
    public MovementType advise(Mat photo) {
        double[] features = featureExtractor.extract(photo);
        double[] probs = network.predict(features);
        int best = 0;
        for (int i = 1; i < probs.length; i++) {
            if (probs[i] > probs[best]) {
                best = i;
            }
        }
        return MOVEMENTS[best];
    }

    private double evaluate(double[][] samples, int[] labels) {
        int correct = 0;
        for (int i = 0; i < samples.length; i++) {
            double[] probs = network.predict(samples[i]);
            int best = 0;
            for (int j = 1; j < probs.length; j++) {
                if (probs[j] > probs[best]) {
                    best = j;
                }
            }
            if (best == labels[i]) {
                correct++;
            }
        }
        return (double) correct / samples.length;
    }

    /**
     * Genera un dataset sintético siguiendo reglas heurísticas estéticas.
     * Orden de características: {brillo, contraste, color, nitidez}.
     */
    private double[][] buildDataset() {
        Random rnd = new Random(7L);
        List<double[]> samples = new ArrayList<>();

        for (int i = 0; i < 12; i++) {
            // Fotos brillantes, coloridas y nítidas -> ZOOM_IN (resaltar el sujeto)
            samples.add(new double[]{
                    0.65 + rnd.nextDouble() * 0.3,
                    0.35 + rnd.nextDouble() * 0.4,
                    0.55 + rnd.nextDouble() * 0.4,
                    0.6 + rnd.nextDouble() * 0.35
            });
        }
        for (int i = 0; i < 10; i++) {
            // Fotos planas de bajo contraste -> ZOOM_OUT (mostrar el contexto)
            samples.add(new double[]{
                    0.3 + rnd.nextDouble() * 0.4,
                    0.05 + rnd.nextDouble() * 0.12,
                    0.2 + rnd.nextDouble() * 0.3,
                    0.05 + rnd.nextDouble() * 0.25
            });
        }
        for (int i = 0; i < 10; i++) {
            // Fotos oscuras -> PAN (revelar la escena poco a poco)
            samples.add(new double[]{
                    0.05 + rnd.nextDouble() * 0.25,
                    0.2 + rnd.nextDouble() * 0.35,
                    0.15 + rnd.nextDouble() * 0.35,
                    0.15 + rnd.nextDouble() * 0.35
            });
        }
        for (int i = 0; i < 8; i++) {
            // Brillo medio, alta nitidez -> PAN_UP
            samples.add(new double[]{
                    0.35 + rnd.nextDouble() * 0.35,
                    0.25 + rnd.nextDouble() * 0.4,
                    0.2 + rnd.nextDouble() * 0.4,
                    0.55 + rnd.nextDouble() * 0.4
            });
        }
        for (int i = 0; i < 8; i++) {
            // Brillo medio, color intenso -> PAN_RIGHT
            samples.add(new double[]{
                    0.35 + rnd.nextDouble() * 0.35,
                    0.3 + rnd.nextDouble() * 0.4,
                    0.5 + rnd.nextDouble() * 0.4,
                    0.2 + rnd.nextDouble() * 0.35
            });
        }
        for (int i = 0; i < 6; i++) {
            // Color suave, contraste bajo-medio -> PAN_LEFT
            samples.add(new double[]{
                    0.4 + rnd.nextDouble() * 0.35,
                    0.15 + rnd.nextDouble() * 0.3,
                    0.1 + rnd.nextDouble() * 0.25,
                    0.2 + rnd.nextDouble() * 0.3
            });
        }
        for (int i = 0; i < 6; i++) {
            // Brillo medio-alto, contraste alto, color bajo -> PAN_DOWN
            samples.add(new double[]{
                    0.45 + rnd.nextDouble() * 0.35,
                    0.55 + rnd.nextDouble() * 0.35,
                    0.1 + rnd.nextDouble() * 0.25,
                    0.25 + rnd.nextDouble() * 0.35
            });
        }
        return samples.toArray(new double[0][]);
    }

    private int[] buildLabels() {
        Random rnd = new Random(7L);
        List<Integer> labels = new ArrayList<>();
        for (int i = 0; i < 12; i++) labels.add(0);  // ZOOM_IN
        for (int i = 0; i < 10; i++) labels.add(1);  // ZOOM_OUT
        for (int i = 0; i < 10; i++) labels.add(3 + rnd.nextInt(2)); // PAN_RIGHT o PAN_UP
        for (int i = 0; i < 8; i++) labels.add(4);   // PAN_UP
        for (int i = 0; i < 8; i++) labels.add(3);   // PAN_RIGHT
        for (int i = 0; i < 6; i++) labels.add(2);   // PAN_LEFT
        for (int i = 0; i < 6; i++) labels.add(5);   // PAN_DOWN
        return labels.stream().mapToInt(Integer::intValue).toArray();
    }
}