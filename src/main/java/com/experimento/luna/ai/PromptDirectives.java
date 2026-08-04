package com.experimento.luna.ai;

import com.experimento.luna.model.MovementType;
import com.experimento.luna.model.TransitionType;

import java.util.HashMap;
import java.util.Map;

/**
 * Directivas interpretadas del texto del usuario para personalizar el video:
 * duración por foto, movimiento por foto, fusiones entre imágenes y transiciones.
 *
 * Los índices de foto están en base 0 (interno). El usuario escribe en base 1.
 */
public class PromptDirectives {

    /** Ajuste por foto (duración/movimiento). */
    public static class PhotoDirective {
        public double duration = -1;      // -1 = sin cambio (segundos)
        public boolean hasDuration = false;
        public MovementType movement;     // null = sin cambio
        public boolean hasMovement = false;
    }

    /** Transición entre un par de fotos consecutivas. */
    public static class TransitionDirective {
        public TransitionType type;
    }

    /** Fusión: combinar la imagen [a] con la imagen [b]. */
    public static class MergeDirective {
        public int a;
        public int b;
        public double opacity = 0.5;
    }

    public final Map<Integer, PhotoDirective> photos = new HashMap<>();
    public final Map<Integer, TransitionDirective> transitions = new HashMap<>();
    public final java.util.List<MergeDirective> merges = new java.util.ArrayList<>();

    /** Transición global aplicada entre todas las fotos (null = usar config). */
    public TransitionType globalTransition;

    /** Movimiento global aplicado a todas las fotos (null = usar config). */
    public MovementType globalMovement;

    public boolean isEmpty() {
        return photos.isEmpty() && transitions.isEmpty() && merges.isEmpty()
                && globalTransition == null && globalMovement == null;
    }
}