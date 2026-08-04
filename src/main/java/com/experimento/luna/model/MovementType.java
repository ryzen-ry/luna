package com.experimento.luna.model;

import java.util.Arrays;
import java.util.List;
import java.util.Random;

public enum MovementType {
    ZOOM_IN,
    ZOOM_OUT,
    PAN_LEFT,
    PAN_RIGHT,
    PAN_UP,
    PAN_DOWN,
    RANDOM;

    private static final Random RANDOM_GENERATOR = new Random();
    private static final List<MovementType> CONCRETE_TYPES = Arrays.asList(
        ZOOM_IN, ZOOM_OUT, PAN_LEFT, PAN_RIGHT, PAN_UP, PAN_DOWN
    );

    public static MovementType fromString(String value) {
        if (value == null || value.isBlank()) {
            return ZOOM_IN;
        }
        try {
            return MovementType.valueOf(value.trim().toUpperCase());
        } catch (IllegalArgumentException e) {
            return ZOOM_IN;
        }
    }

    public MovementType resolveRandom() {
        if (this == RANDOM) {
            return CONCRETE_TYPES.get(RANDOM_GENERATOR.nextInt(CONCRETE_TYPES.size()));
        }
        return this;
    }
}